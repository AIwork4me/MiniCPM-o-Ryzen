// Fixed-rate O5 FC replay. The clock stops at this process, before any sound device.
import fs from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {readWork,root} from './board.mjs';
import {scenes} from './scenes.mjs';
import {assertCreated} from './probe.mjs';

// Numeric stage fields copied from response.unit.metrics (null when the engine did not report
// them). The metrics-v2 engine (M02.2) adds prefill_ms, spoken_ms, non_spoken_ms, n_tokens,
// vpm_ms, apm_ms, enc_wall_ms and queue_depth; t2w_complete / t2w_release pass through as
// they are (a boolean and a word: how the unit's vocoder total was released).
const fields=['wall_clock_ms','queue_wait_ms','prefill_submit_ms','generate_ms','cost_llm_ms',
  'cost_tts_prep_ms','cost_tts_ms','cost_token2wav_ms','vision_tokens','kv_cache_length','non_spoken_steps',
  'prefill_ms','spoken_ms','non_spoken_ms','n_tokens','vpm_ms','apm_ms','enc_wall_ms','queue_depth','t2w_events'];
const passthrough=['t2w_complete','t2w_release'];
const ms=x=>Math.round(x*1000)/1000;

// Quantile definitions. "linear" (numpy default, R type 7) is the formal one on every platform and
// the one the Mac reference uses; "nearest_rank" is what every client summary before 2027-01-02 used.
export function quantile(xs,q,method='linear') {
  const values=xs.filter(Number.isFinite).sort((a,b)=>a-b);
  if(!values.length)return null;
  if(method==='nearest_rank')return values[Math.max(0,Math.ceil(q*values.length)-1)];  // the client's historical definition (ceil(q*n)-1)
  const h=(values.length-1)*q,lo=Math.floor(h),hi=Math.min(lo+1,values.length-1);
  return values[lo]+(values[hi]-values[lo])*(h-lo);
}
export function dist(xs) {
  const values=xs.filter(Number.isFinite);
  return {n:values.length,p50:quantile(xs,.5,'nearest_rank'),p95:quantile(xs,.95,'nearest_rank'),
    p50_linear:quantile(xs,.5),p95_linear:quantile(xs,.95),quantile:'nearest_rank'};
}

export function startTrace(work,manifest) {
  const rows=new Map(), units=new Map(), calls=new Map();
  // A manifest names one tool; a parity scene passes `tools` (OpenAI-style function definitions),
  // each handled by the scene registry entry of the same name.
  const allowed=new Set((manifest.tools||[]).map(t=>t.function?.name??t.name).filter(Boolean));
  if(manifest.name)allowed.add(manifest.name);
  const issues=[], audio=[];
  let state, firstSend;
  function sent(input,now,scheduled) {
    if(rows.has(input.input_id)) throw Error('duplicate input');
    firstSend??=now;
    rows.set(input.input_id,{input:input.input_id,send_ms:now,send_late_ms:ms(now-scheduled)});
  }
  function handle(e,now) {
    const idx=e.unit_index;
    if(e.type==='response.unit.started') {
      const row=rows.get(e.input_id);
      if(!row || row.unit!==undefined || !Number.isInteger(idx) || units.has(idx)) throw Error('bad unit mapping');
      row.unit=idx;
      row.start_ms=ms(now-row.send_ms);
      units.set(idx,row);
      for(const ack of e.tool_events??[]) {
        const c=calls.get(ack.tool_call_id);
        if(c && c.ack_ms==null)c.ack_ms=ms(now-c.received_ms);
      }
    } else if(e.type==='response.unit.committed') {
      const row=units.get(idx);
      if(!row || row.commit_ms!=null)throw Error('missing or duplicate unit');
      row.commit_ms=ms(now-row.send_ms);
    } else if(e.type==='response.unit.metrics') {
      // Metrics are tied to the input_id the handler set. The stock server (de250a94) reports
      // fc_unit_index one behind the committed unit, so the index mismatch is recorded, not fatal.
      const row=rows.get(e.input_id);
      if(!row)throw Error('bad metrics mapping');
      if(row.unit!==undefined && row.unit!==idx)issues.push('metrics_unit_index_mismatch');
      row.metrics={...Object.fromEntries(fields.map(k=>[k, Number.isFinite(e[k]) && e[k]>=0? e[k]:null])),
        ...Object.fromEntries(passthrough.filter(k=>k in e).map(k=>[k,e[k]]))};
    } else if(['response.spoken.delta','response.spoken.delta.audio'].includes(e.type) && e.audio) {
      const row=units.get(idx);
      const pcm=Buffer.from(e.audio,'base64');
      if(!row || !pcm.length || pcm.length%4 || !Number.isFinite(e.sample_rate) || e.sample_rate<=0)
        throw Error('bad PCM or unit association');
      let energy=0;
      for(let i=0;i<pcm.length;i+=4)energy+=pcm.readFloatLE(i)**2;
      if(!Number.isFinite(energy))throw Error('invalid PCM');
      const rms=Math.sqrt(energy/(pcm.length/4));
      row.pcm_ms??=ms(now-row.send_ms);
      if(rms>0.001)row.signal_ms??=ms(now-row.send_ms);
      audio.push({unit:idx,arrival_ms:ms(now-firstSend),duration_ms:ms(250*pcm.length/e.sample_rate),
                  signal:rms>0.001});
    } else if(e.type==='response.tool_call.done') {
      const id=e.tool_call_id;
      if(!id || calls.has(id))throw Error('bad tool id');
      const c={unit:idx,name:e.call.name,received_ms:now,ok:false,ack_ms:null};
      calls.set(id,c);
      let content='Invalid tool or arguments';
      try {
        if(e.error || !allowed.has(e.call?.name) || !e.call.arguments)throw Error();
        const args=typeof e.call.arguments==='string'?JSON.parse(e.call.arguments):e.call.arguments;
        const handler=scenes[e.call.name]??scenes[work.tool];
        if(!handler)throw Error('no scene for '+e.call.name);
        const result=handler(state,args);
        state=result.state;
        c.ok=true;
        c.args=args;
        content=result.reply;
      } catch {issues.push('tool_rejected');}
      return {type:'tool_result',tool_call_id:id,content};
    } else if(e.type==='response.warning') {
      issues.push('warning');
    } else if(e.type==='error')throw Error('FC backend error');
  }
  function report(expected) {
    const samples=[...rows.values()];
    const commits=samples.filter(x=>x.commit_ms!=null).length;
    const tools=[...calls.values()];
    const valid=tools.filter(c=>c.ok && c.ack_ms!=null).length;
    const summary={expected,sent:rows.size,committed:commits,metrics:samples.filter(x=>x.metrics).length,
      audio_chunks:audio.length,signal_chunks:audio.filter(x=>x.signal).length,
      tool_calls:tools.length,valid_acked:valid,tool_ack_ms:dist(tools.map(c=>c.ack_ms)),
      issues:issues.length,over_1s:samples.filter(x=>x.commit_ms>=1000).length};
    for(const k of ['send_late_ms','start_ms','commit_ms','pcm_ms','signal_ms',...fields])
      summary[k]=dist(samples.map(x=>x[k]??x.metrics?.[k]));
    return {summary,units:samples,audio,tools,issues};
  }
  return {sent,handle,report,committed:()=>[...rows.values()].filter(x=>x.commit_ms!=null).length};
}

export async function replay({work,manifest,inputs,reference,trace,Socket=WebSocket,interval=1000,drain=5000,
    port=Number(process.env.FC_BENCH_PORT)||19095}) {
  const origin=performance.now();
  const clock=()=>performance.now()-origin;
  const socket=new Socket('ws://127.0.0.1:'+port+'/backend');
  const voice={source:'base64',format:'wav',data:reference};
  const init={type:'session.init',payload:{mode:'full_duplex',fc_duplex:true,input_mode:'omni',
    generate_audio:true,use_tts:true,tts_prompt_audio:voice,config:{max_spoken_tokens:64,decode_mode:'argmax'},
    system:{segments:[{kind:'text',text:work.prompt},{kind:'text',text:'请模仿以下音色回答：'},{kind:'audio',audio:voice}],
      tools:[{type:'function',function:{name:manifest.name,description:manifest.description,
        parameters:manifest.paramsSchema}}]}}};
  const frames=inputs.map(input=>JSON.stringify({type:'input.append',input}));
  return new Promise((ok,fail)=>{
    let created=false, ended=false, closing=false, timer, tick, tail, initMs;
    const finish=err=>{
      if(ended)return;
      ended=true;
      for(const t of [timer,tick,tail])clearTimeout(t);
      socket.close();
      if(err)fail(err);
      else ok(ms(initMs));
    };
    timer=setTimeout(()=>finish(Error('FC init timeout')),300000);
    const drainIfComplete=()=>{
      if(closing || trace.committed()!==inputs.length)return;
      clearTimeout(tail);
      tail=setTimeout(()=>{
        closing=true;
        try {socket.send(JSON.stringify({type:'session.close'}));}catch(e){finish(e);}
      },drain);
    };
    socket.onopen=()=>{try{socket.send(JSON.stringify(init));}catch(e){finish(e);}};
    socket.onerror=()=>finish(Error('FC socket error'));
    socket.onclose=()=>finish(Error('connection closed without session.closed'));
    socket.onmessage=({data})=>{
      if(ended)return;
      try{
        const now=clock(), e=JSON.parse(data);
        if(e.type==='session.closed'){
          if(!closing || !['client_closed','client_disconnected','normal','normal_close'].includes(e.reason))
            return finish(Error('Unexpected session close: '+String(e.reason).slice(0,80)));
          return finish();
        }
        if(!created) {
          assertCreated(e);
          created=true;
          initMs=now;
          clearTimeout(timer);
          timer=setTimeout(()=>finish(Error('FC replay timeout')),Math.max(120000,inputs.length*interval*6+30000));
          const send=i=>{
            if(ended)return;
            try {
              trace.sent(inputs[i],clock(),initMs+i*interval);
              socket.send(frames[i]);
              if(i+1<inputs.length)tick=setTimeout(()=>send(i+1),Math.max(0,initMs+(i+1)*interval-clock()));
            } catch(err){finish(err);}
          };
          send(0);
        } else {
          const reply=trace.handle(e,now);
          if(reply)socket.send(JSON.stringify(reply));
          drainIfComplete();
        }
      } catch(err){finish(err);}
    };
  });
}

async function main(){
  const [folder,id,warm,reps]=process.argv.slice(2);
  const {work,manifest}=readWork(id);
  const reference=fs.readFileSync(join(root,'.local/engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav'));
  if(reference.toString('ascii',0,4)!=='RIFF')throw Error('Reference audio required');
  const inputs=JSON.parse(fs.readFileSync(join(folder,'inputs.json'),'utf8'));
  const all=[];
  for(let i=0;i<Number(warm)+Number(reps);i++){
    const trace=startTrace(work,manifest);
    const result={index:i,warmup:i<Number(warm),completed:false};
    try {
      result.init_ms=await replay({work,manifest,inputs,reference:reference.toString('base64'),trace});
      result.completed=true;
    } catch(err) {
      result.failure=err.message;
      process.exitCode=1;
    } finally {
      const stats=trace.report(inputs.length);
      fs.writeFileSync(join(folder,'session-'+i+'.json'),JSON.stringify({...result,...stats},null,2));
      all.push({...result,...stats.summary});
      fs.writeFileSync(join(folder,'summary.json'),JSON.stringify(all,null,2));
      console.log(i,result.warmup?'warmup':'measured',result.failure??'transport completed',stats.summary);
    }
    if(!result.completed)break;
    await delay(1000);
  }
}
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
