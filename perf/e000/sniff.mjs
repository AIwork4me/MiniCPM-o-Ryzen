// Raw event recorder for one O5 FC session: same init and packet as scripts/fc-bench.mjs,
// but it logs every server event (type, unit_index, input_id, status) instead of asserting on
// them. One cold engine per run. Diagnostic only; no desktop actions.
//   node perf/e000/sniff.mjs <runDir> <inputs.json> <workId> <port> [units]
import fs from 'node:fs';
import {join} from 'node:path';
import {readWork,root} from '../../scripts/board.mjs';

const [folder,file,id,port,limit]=process.argv.slice(2);
if(!folder||!file||!id||!Number(port)) throw Error('Usage: sniff.mjs <runDir> <inputs.json> <workId> <port> [units]');
const {work,manifest}=readWork(id);
// SNIFF_PROMPT_FILE swaps only the work prompt text, to compare prompt wording without editing the brief.
if(process.env.SNIFF_PROMPT_FILE) work.prompt=fs.readFileSync(process.env.SNIFF_PROMPT_FILE,'utf8');
const reference=fs.readFileSync(join(root,'.local/engine/tools/omni/assets/default_ref_audio/default_ref_audio.wav'));
if(reference.toString('ascii',0,4)!=='RIFF') throw Error('Reference audio required');
const inputs=JSON.parse(fs.readFileSync(file,'utf8')).slice(0,Number(limit)||Infinity);
const voice={source:'base64',format:'wav',data:reference.toString('base64')};
const init={type:'session.init',payload:{mode:'full_duplex',fc_duplex:true,input_mode:'omni',
  generate_audio:true,use_tts:true,tts_prompt_audio:voice,config:{max_spoken_tokens:64,decode_mode:'argmax'},
  system:{segments:[{kind:'text',text:work.prompt},{kind:'text',text:'请模仿以下音色回答：'},{kind:'audio',audio:voice}],
    tools:[{type:'function',function:{name:manifest.name,description:manifest.description,
      parameters:manifest.paramsSchema}}]}}};
const origin=performance.now(), out=fs.createWriteStream(join(folder,'events.ndjson'));
const log=object=>out.write(JSON.stringify(object)+'\n');
const socket=new WebSocket('ws://127.0.0.1:'+port+'/backend');
let sent=0, committed=0, created=false, closing=false, timer, tick, tail;
const pcm=new Map();  // unit -> {rate, chunks[]} for the optional local WAV dump (SNIFF_WAV=1)
function writeWav(unit){
  const a=pcm.get(unit); if(!a) return;
  const data=Buffer.concat(a.chunks), n=data.length/4, bytes=44+data.length;
  const h=Buffer.alloc(44); h.write('RIFF',0); h.writeUInt32LE(bytes-8,4); h.write('WAVEfmt ',8);
  h.writeUInt32LE(16,16); h.writeUInt16LE(3,20); h.writeUInt16LE(1,22); h.writeUInt32LE(a.rate,24);
  h.writeUInt32LE(a.rate*4,28); h.writeUInt16LE(4,32); h.writeUInt16LE(32,34); h.write('data',36); h.writeUInt32LE(data.length,40);
  let energy=0; for(let i=0;i<data.length;i+=4)energy+=data.readFloatLE(i)**2;
  fs.writeFileSync(join(folder,`tts-unit${unit}.wav`),Buffer.concat([h,data]));
  log({event:'client.wav',unit,sample_rate:a.rate,seconds:Math.round(n/a.rate*1000)/1000,rms:Math.sqrt(energy/n)});
}
const finish=why=>{
  clearTimeout(timer); clearTimeout(tick); clearTimeout(tail);
  log({ms:Math.round(performance.now()-origin),event:'client.'+why,sent,committed});
  if(process.env.SNIFF_WAV) for(const unit of pcm.keys()) writeWav(unit);
  out.end(()=>{try{socket.close();}catch{} setTimeout(()=>process.exit(why==='drained'?0:1),200);});
};
const send=object=>{try{socket.send(JSON.stringify(object));}catch{finish('send-failed');}};
timer=setTimeout(()=>finish('timeout'),600000);
socket.onopen=()=>{log({ms:Math.round(performance.now()-origin),event:'client.open'}); send(init);};
socket.onerror=()=>finish('socket-error');
socket.onclose=()=>finish('closed');
socket.onmessage=({data})=>{
  let e; try{e=JSON.parse(data);}catch{return finish('malformed');}
  const row={ms:Math.round(performance.now()-origin),type:e.type,unit_index:e.unit_index,input_id:e.input_id};
  for(const k of ['status','reason','schema','n_tokens','n_tts_tokens','vision_tokens','slices','effective','response_id','tool_call_id','state']) if(e[k]!==undefined) row[k]=e[k];
  if(e.type==='response.unit.metrics') Object.assign(row,Object.fromEntries(Object.entries(e).filter(([k,v])=>typeof v==='number'||v===null)));
  if(e.type.startsWith('response.tool_call.')||e.type==='response.text.delta'||e.type==='response.output_text.delta')
    Object.assign(row,Object.fromEntries(Object.entries(e).filter(([k])=>!['audio','session_id','trace_id','schema'].includes(k))));
  if(e.type==='error') row.error={code:e.code,message:String(e.message??'').slice(0,300),detail:String(JSON.stringify(e.detail??'')).slice(0,300)};
  if(e.audio) {
    const buf=Buffer.from(e.audio,'base64'); row.audio_bytes=buf.length;
    if(process.env.SNIFF_WAV && Number.isFinite(e.sample_rate)) { const a=pcm.get(e.unit_index)??{rate:e.sample_rate,chunks:[]}; a.chunks.push(buf); pcm.set(e.unit_index,a); }
  }
  log(row);
  if(e.type==='session.created') {
    created=true;
    tick=setInterval(()=>{
      if(sent>=inputs.length) {clearInterval(tick); return;}
      const input=inputs[sent++];
      log({ms:Math.round(performance.now()-origin),event:'client.send',input_id:input.input_id});
      send({type:'input.append',input});
    },1000);
  } else if(e.type==='response.unit.committed') {
    committed++;
    if(committed===inputs.length) tail=setTimeout(()=>{closing=true; send({type:'session.close'});},5000);
  } else if(e.type==='session.closed') return finish(closing?'drained':created?'closed-by-server':'closed');
  else if(e.type==='error') { clearTimeout(tick); tail=setTimeout(()=>{closing=true; send({type:'session.close'});},2000); }
};
