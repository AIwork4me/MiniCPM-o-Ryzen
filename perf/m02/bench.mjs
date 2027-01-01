// M02 unit replay against the engine's /backend socket with the session.init the Desktop path sends.
// Agent mode (fc=true) reuses the E000 unit trace (started/committed/metrics, tool receipts).
// Chat mode (fc=false) is plain duplex: the engine echoes input_id/unit_index on audio deltas and
// ends each turn with response.done; there are no commit events, so the session drains on quiet.
// Open loop: inputs leave on a fixed real-time cadence whatever the engine is doing.
import fs from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {readWork,root} from '../../scripts/board.mjs';
import {startTrace,dist} from '../../scripts/fc-bench.mjs';
import {assertCreated} from '../../scripts/probe.mjs';

export const MODES={chat:false,agent:true};

// WAV (PCM16/24/32 or float32) -> float32 base64, the form the plain-mode voice shim carries.
export function wavToFloat32(wav){
  const b=Buffer.from(wav,'base64');
  if(b.toString('ascii',0,4)!=='RIFF'||b.toString('ascii',8,12)!=='WAVE')throw Error('RIFF/WAVE required');
  let off=12,fmt,data;
  while(off+8<=b.length){
    const id=b.toString('ascii',off,off+4),size=b.readUInt32LE(off+4);
    if(id==='fmt ')fmt={format:b.readUInt16LE(off+8),channels:b.readUInt16LE(off+10),rate:b.readUInt32LE(off+12),bits:b.readUInt16LE(off+22)};
    if(id==='data')data=b.subarray(off+8,off+8+size);
    off+=8+size+(size&1);
  }
  if(!fmt||!data)throw Error('Bad WAV');
  const bytes=fmt.bits/8,n=Math.floor(data.length/(bytes*fmt.channels)),out=Buffer.alloc(n*4);
  for(let i=0;i<n;i++){
    let v=0;
    for(let c=0;c<fmt.channels;c++){
      const p=(i*fmt.channels+c)*bytes;
      let s;
      if(fmt.format===3&&fmt.bits===32)s=data.readFloatLE(p);
      else if(fmt.bits===16)s=data.readInt16LE(p)/32768;
      else if(fmt.bits===24)s=data.readIntLE(p,3)/8388608;
      else if(fmt.bits===32)s=data.readInt32LE(p)/2147483648;
      else throw Error('Unsupported WAV');
      v+=s/fmt.channels;
    }
    out.writeFloatLE(Math.max(-1,Math.min(1,v)),i*4);
  }
  return out.toString('base64');
}

// What the Desktop path puts on the wire: o5-adapter buildInit, the gateway's prepareInit
// (reference-voice segments for FC) and the plain-mode shim (system_prompt + voice) for chat.
// slices: the Desktop client sends no max_slice_nums (the engine then uses 1 = the 448x448 thumbnail,
// 64 vision tokens). The Mac reference sends 2 (203 vision tokens); M02_BENCH_SLICES reproduces it.
// parity: a MAC_PARITY scene ({segments, tools, max_slice_nums}) reproduces the Anionex benchmark's
// session.init (no protocol_version, no decoding policy, no reference voice) instead of the Desktop's.
export function desktopInit(fc,{work,manifest,wav,slices,parity}){
  if(parity){
    const voice={source:'base64',format:'wav',data:wav};
    if(fc)return {type:'session.init',payload:{fc_duplex:true,generate_audio:true,max_slice_nums:parity.max_slice_nums,
      system:{segments:parity.segments,tools:parity.tools}}};
    return {type:'session.init',payload:{system_prompt:parity.plainSystemPrompt,fc_duplex:false,use_tts:true,max_slice_nums:parity.max_slice_nums}};
  }
  const voice={source:'base64',format:'wav',data:wav};
  const base={protocol_version:'5',input_mode:'omni',mode:'full_duplex',fc_duplex:fc,generate_audio:true,tts_prompt_audio:voice};
  if(slices)base.max_slice_nums=slices;
  if(fc)return {type:'session.init',payload:{...base,
    system:{segments:[{kind:'text',text:work.prompt},{kind:'text',text:'请模仿以下音色回答：'},{kind:'audio',audio:voice}],
      tools:[{type:'function',function:{name:manifest.name,description:manifest.description,parameters:manifest.paramsSchema}}]},
    config:{non_spoken_scheduling:'quality',decoding_policy:'constrained_decoding'}}};
  const f32=wavToFloat32(wav);
  return {type:'session.init',payload:{...base,system:{segments:[{kind:'text',text:work.prompt}],tools:[]},
    config:{decoding_policy:'constrained_decoding'},system_prompt:work.prompt,
    voice:{ref_audio_base64:f32,tts_ref_audio_base64:f32}}};
}

const rms=b64=>{
  const pcm=Buffer.from(b64,'base64');
  let e=0;
  for(let i=0;i+4<=pcm.length;i+=4)e+=pcm.readFloatLE(i)**2;
  return pcm.length%4?NaN:Math.sqrt(e/(pcm.length/4));
};

export async function replaySession({work,manifest,inputs,reference,fc,Socket=WebSocket,interval=1000,drain=5000,
  quiet=10000,port=Number(process.env.M02_BENCH_PORT)||19295,maxEvents=20000,slices=0,parity=null}){
  const origin=performance.now(),clock=()=>performance.now()-origin;
  const socket=new Socket('ws://127.0.0.1:'+port+'/backend');
  const trace=startTrace(work,manifest);
  const events=[],done=[],byId=new Map(inputs.map(u=>[u.input_id,{input:u.input_id,pcm_ms:null,signal_ms:null,audio_chunks:0,audio_ms:0}]));
  const counts={};
  let bytes=0;
  const mark=(now,e,extra)=>{counts[e.type]=(counts[e.type]??0)+1;bytes+=JSON.stringify(e).length;
    if(events.length<maxEvents)events.push([Math.round(now),e.type,e.unit_index??null,e.input_id??null,...(extra?[extra]:[])]);};
  return new Promise((ok,fail)=>{
    let created=false,ended=false,closing=false,timer,tick,tail,initMs,lastEvent=0,sent=0,sessionConfig=null;
    const finish=err=>{
      if(ended)return;
      ended=true;
      for(const t of [timer,tick,tail])clearTimeout(t);
      socket.close();
      if(err){fail(err);return;}
      const plain=[...byId.values()].filter(x=>x.audio_chunks);
      ok({init_ms:Math.round(initMs),session_config:sessionConfig,events,counts,bytes,done_events:done,plain_units:[...byId.values()],
        plain_audio:{units_with_audio:plain.length,first_pcm_ms:dist(plain.map(x=>x.pcm_ms)),first_signal_ms:dist(plain.map(x=>x.signal_ms)),
          audio_ms:plain.reduce((a,x)=>a+x.audio_ms,0)},
        ...trace.report(inputs.length)});
    };
    const armQuiet=()=>{
      if(fc||closing||sent<inputs.length)return;
      clearTimeout(tail);
      tail=setTimeout(()=>{closing=true;try{socket.send(JSON.stringify({type:'session.close'}));}catch(e){finish(e);}},quiet);
    };
    const armDrain=()=>{
      if(!fc||closing||trace.committed()!==inputs.length)return;
      clearTimeout(tail);
      tail=setTimeout(()=>{closing=true;try{socket.send(JSON.stringify({type:'session.close'}));}catch(e){finish(e);}},drain);
    };
    timer=setTimeout(()=>finish(Error('init timeout')),300000);
    const frames=inputs.map(u=>JSON.stringify({type:'input.append',input:u}));
    socket.onopen=()=>{try{socket.send(JSON.stringify(desktopInit(fc,{work,manifest,wav:reference,slices,parity})));}catch(e){finish(e);}};
    socket.onerror=()=>finish(Error('bench socket error'));
    socket.onclose=()=>finish(Error('connection closed without session.closed'));
    socket.onmessage=({data})=>{
      if(ended)return;
      let e;
      try{
        const now=clock();e=JSON.parse(data);lastEvent=now;
        if(e.type==='session.closed'){
          mark(now,e);
          if(!closing||!['client_closed','client_disconnected','normal','normal_close'].includes(e.reason))
            return finish(Error('Unexpected session close: '+String(e.reason).slice(0,80)));
          return finish();
        }
        if(!created){
          // FC sessions echo session_config/model_family; plain sessions send a bare session.created.
          if(e.type!=='session.created'||e.mode!=='full_duplex'||(fc&&(e.model_family!=='o5'||e.session_config?.input_mode!=='omni'||e.session_config?.generate_audio!==true)))
            return finish(Error('Unexpected session.created for '+(fc?'agent':'chat')+' mode'));
          // session.created carries no fc flag; the mode is proven by behaviour (commits vs echoed audio).
          created=true;initMs=now;sessionConfig=e.session_config??null;
          clearTimeout(timer);
          timer=setTimeout(()=>finish(Error('replay timeout')),Math.max(120000,inputs.length*interval*6+30000));
          const send=i=>{
            if(ended)return;
            try{
              trace.sent(inputs[i],clock(),initMs+i*interval);byId.get(inputs[i].input_id).send_ms=clock();sent++;
              socket.send(frames[i]);
              if(i+1<inputs.length)tick=setTimeout(()=>send(i+1),Math.max(0,initMs+(i+1)*interval-clock()));
            }catch(err){finish(err);}
          };
          send(0);
          return;
        }
        mark(now,e,typeof e.audio==='string'?Buffer.from(e.audio,'base64').length:undefined);
        if(e.type==='error')throw Error('engine error event');
        if(e.type==='response.done'){
          done.push({t:Math.round(now),unit:e.unit_index??null,input:e.input_id??null,text_chars:(e.full_text??e.text??'').length,
            audio_bytes:e.audio?Buffer.from(e.audio,'base64').length:0,reason:e.reason??null});
        }else if(!fc&&typeof e.audio==='string'){
          const row=byId.get(e.input_id);
          if(!row)throw Error('plain audio without echoed input_id');
          // Plain deltas carry float32 PCM without sample_rate; O5 Token2Wav emits 24 kHz.
          const rate=Number.isFinite(e.sample_rate)&&e.sample_rate>0?e.sample_rate:24000;
          const level=rms(e.audio),dur=250*Buffer.from(e.audio,'base64').length/rate,rel=Math.round(now-row.send_ms);
          row.audio_chunks++;row.audio_ms+=dur;row.sample_rate??=rate;
          row.pcm_ms??=rel;row.signal_ms??=level>0.001?rel:null;
        }
        if(fc){
          const reply=trace.handle(e,now);
          if(reply)socket.send(JSON.stringify(reply));
          armDrain();
        }else armQuiet();
      }catch(err){finish(err);}
    };
  });
}

// --work mac:<scene> loads a MAC_PARITY scene from perf/m02/parity/<scene>.json; anything else is a work id.
export function readScene(id){
  const parity=id.startsWith('mac:')?JSON.parse(fs.readFileSync(join(root,'perf/m02/parity',id.slice(4)+'.json'),'utf8')):null;
  if(parity)return {work:{prompt:'',tool:null,parity:true},manifest:{tools:parity.tools},parity};
  const {work,manifest}=readWork(id);
  return {work,manifest,parity:null};
}

async function main(){
  const [folder,id,mode,warm,reps,interval]=process.argv.slice(2);
  if(!(mode in MODES))throw Error('mode must be chat or agent');
  const {work,manifest,parity}=readScene(id);
  const reference=fs.readFileSync(join(root,'.local/engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav'));
  if(reference.toString('ascii',0,4)!=='RIFF')throw Error('Reference audio required');
  const inputs=JSON.parse(fs.readFileSync(join(folder,'inputs.json'),'utf8'));
  const all=[];
  for(let i=0;i<Number(warm)+Number(reps);i++){
    let result;
    try{
      const slices=Number(process.env.M02_BENCH_SLICES)||0;
      result={index:i,warmup:i<Number(warm),mode,completed:true,slices,parity:parity?parity.title:null,...await replaySession({work,manifest,inputs,reference:reference.toString('base64'),
        fc:MODES[mode],interval:Number(interval)||1000,slices,parity})};
    }catch(err){result={index:i,warmup:i<Number(warm),mode,completed:false,failure:String(err.message).slice(0,160)};process.exitCode=1;}
    fs.writeFileSync(join(folder,`session-${mode}-${i}.json`),JSON.stringify(result,null,1));
    const {events,units,audio,tools,...brief}=result;
    all.push(brief);
    fs.writeFileSync(join(folder,`summary-${mode}.json`),JSON.stringify(all,null,2));
    console.log(mode,i,result.warmup?'warmup':'measured',result.failure??'transport completed',
      JSON.stringify({init_ms:result.init_ms,sent:result.summary?.sent,committed:result.summary?.committed,
        commit_p50:result.summary?.commit_ms?.p50,commit_p95:result.summary?.commit_ms?.p95,start_p50:result.summary?.start_ms?.p50,
        generate_p50:result.summary?.generate_ms?.p50,signal_p50:result.summary?.signal_ms?.p50,tts_p50:result.summary?.cost_tts_ms?.p50,
        tools:result.summary?.tool_calls,valid:result.summary?.valid_acked,plain:result.plain_audio?.first_signal_ms,done:result.done_events?.length,
        counts:result.counts}));
    if(!result.completed)break;
    await delay(1000);
  }
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
