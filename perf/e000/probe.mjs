// One cold engine process per invocation. Diagnostic transport only. No desktop actions.
import {readFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {readWork,root} from '../../scripts/board.mjs';

export function makeProbe(stage, work, manifest, reference, first) {
  if (!['init-text','init','audio','omni'].includes(stage)) throw Error('Bad E000 stage');
  const voice = {source:'base64',format:'wav',data:reference};
  const segments = [{kind:'text',text:work.prompt},{kind:'text',text:'请模仿以下音色回答：'}];
  // Retain tts_prompt_audio. Only remove the system audio segment for this control.
  if (stage !== 'init-text') segments.push({kind:'audio',audio:voice});
  const init = {type:'session.init',payload:{
    mode:'full_duplex',fc_duplex:true,input_mode:stage==='audio'?'audio':'omni',
    generate_audio:true,use_tts:true,tts_prompt_audio:voice,
    config:{max_spoken_tokens:64,decode_mode:'argmax'},
    system:{segments,tools:[{type:'function',function:{name:manifest.name,
      description:manifest.description,parameters:manifest.paramsSchema}}]}
  }};
  if (stage.startsWith('init')) return {init};
  if (typeof first?.input_id!=='string' || !first.input_id ||
      typeof first.audio!=='string' || Buffer.from(first.audio,'base64').length!==64000 ||
      !Array.isArray(first.video_frames) || first.video_frames.length!==1 ||
      typeof first.video_frames[0]!=='string' ||
      Buffer.from(first.video_frames[0],'base64').readUInt16BE(0)!==0xffd8)
    throw Error('Use an existing prevalidated input from perf_ryzen');
  const input = stage==='audio' ? {...first,video_frames:[]} : first;
  return {init, frame:{type:'input.append',input}};
}

export function probe({init,frame}, {port=19095, Socket=WebSocket, hold=5000,
                                     timeout=300000, log=console.log}={}) {
  if (!Number.isInteger(port) || port<1 || port>65535) throw Error('Invalid loopback port');
  const start = performance.now();
  const mark = event => log(JSON.stringify({ms:Math.round(performance.now()-start),event}));
  const ws = new Socket('ws://127.0.0.1:'+port+'/backend');
  return new Promise((ok,fail)=>{
    let state='connecting', done=false, timer, tail, unit;
    function finish(err) {
      if (done) return;
      done=true;
      clearTimeout(timer);
      clearTimeout(tail);
      ws.close();
      if (err) fail(Error(err+' at '+state));
      else ok();
    }
    function send(msg,next) {
      state=next;
      try {ws.send(JSON.stringify(msg)); mark('sent.'+msg.type);}
      catch {finish('Send failed');}
    }
    function closeAfterHold() {
      state='holding';
      tail=setTimeout(()=>send({type:'session.close'},'closing'),hold);
    }
    timer=setTimeout(()=>finish('Timeout'),timeout);
    ws.onopen=()=>{if (!done) send(init,'initializing');};
    ws.onerror=()=>finish('Socket failure');
    ws.onclose=()=>finish('Connection closed without session.closed');
    ws.onmessage=({data})=>{
      if (done) return;
      let e;
      try {e=JSON.parse(data);} catch {return finish('Malformed response');}
      if (typeof e?.type!=='string') return finish('Missing event type');
      if (e.type==='error') return finish('Server error');
      if (e.type==='session.closed') {
        mark('received.session.closed');
        if (state!=='closing' || !['client_closed','normal','normal_close'].includes(e.reason))
          return finish('Unexpected session close');
        return finish();
      }
      if (e.type==='session.created') {
        if (state!=='initializing' || e.mode!=='full_duplex' || e.model_family!=='o5' ||
            e.session_config?.input_mode!==init.payload.input_mode ||
            e.session_config?.generate_audio!==true) return finish('Wrong session');
        mark('received.session.created');
        if (frame) send(frame,'waiting_for_unit');
        else closeAfterHold();
      } else if (e.type==='response.unit.started') {
        if (state!=='waiting_for_unit' || !Number.isInteger(e.unit_index) ||
            e.input_id!==frame.input.input_id) return finish('Unexpected unit');
        unit=e.unit_index;
        state='decoding';
        mark('received.response.unit.started');
      } else if (e.type==='response.unit.committed') {
        if (state!=='decoding' || e.unit_index!==unit) return finish('Unmatched commit');
        mark('received.response.unit.committed');
        closeAfterHold();
      }
    };
  });
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const [stage,id,port,file]=process.argv.slice(2);
  try {
    const {work,manifest}=readWork(id);
    const ref=readFileSync(join(root,'.local/engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav'));
    if (ref.toString('ascii',0,4)!=='RIFF') throw Error('Invalid default WAV');
    const first=file?JSON.parse(readFileSync(file,'utf8'))[0]:undefined;
    const packet=makeProbe(stage,work,manifest,ref.toString('base64'),first);
    await probe(packet,{port:Number(port)});
    console.log(JSON.stringify({stage,transport:'completed'}));
  } catch (e) {
    // Don't echo paths, model text or raw peer data to the evidence stream.
    console.error(JSON.stringify({error:/^[A-Za-z ._]+ at [a-z_]+$/.test(e.message)
      ? e.message : 'Check stage, work ID, port, reference WAV and inputs.json'}));
    process.exitCode=1;
  }
}
