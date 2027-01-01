// Load the upstream Desktop server and gateway in one supervised Node process.
import fs from 'node:fs';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {randomBytes,createHash} from 'node:crypto';
import {once} from 'node:events';
import {isDeepStrictEqual as equal} from 'node:util';
import {setTimeout as delay} from 'node:timers/promises';
import {board,readWork,root} from './board.mjs';

const id='002-speed', tool='check_speed';
const adminURL='http://127.0.0.1:46300';
const {work,manifest}=readWork(id);
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const write=(file,value)=>fs.writeFileSync(file,JSON.stringify(value,null,2)+'\n');
const check=(condition,message)=>{if(!condition)throw Error(message);};

export function localConfig(){
  return {
    'o5-adapter':{backendWsUrl:'ws://127.0.0.1:8066/v1/realtime',dialect:'semantic-v5',
      generateAudio:true,queueGate:true,mediaMode:'audio',contextEstimateEnabled:false},
    // "full" is Desktop's default profile name. Its mode controls access to the task model.
    interaction:{sessionOpenerEnabled:false,profiles:[
      {name:'full',mode:'frontend-only',frontendTools:[tool],taskPrompt:work.prompt}]},
    'tool-registry':{autoApprove:false},
    // frontend-only keeps a dynamic tool only if profile.frontendTools resolves it through the brain
    // tool table, and that gate answers "disabled" while the background layer is off. The backend
    // itself stays hard-disabled by the profile, so this switch only admits the name.
    tools:{switchOverrides:{[tool]:{frontend:true,background:true,skill:false}}}
  };
}

async function api(path,method='GET'){
  const r=await fetch(adminURL+'/api/v1'+path,{method,signal:AbortSignal.timeout(6000),redirect:'error'});
  check(r.ok,'Admin HTTP '+r.status+' '+path);
  const body=await r.json();
  check(body.code===0,'Admin error '+path);
  return body.data;
}

export async function verifyAdmin(request=api){
  for(const [namespace,keys] of Object.entries(localConfig())){
    const {fields}=await request('/config/'+namespace);
    for(const [key,value] of Object.entries(keys)){
      check(equal(fields.find(f=>f.key===key)?.value,value),'Unexpected effective config '+namespace+'.'+key);
    }
  }
  const registered=async()=>{
    const tools=await request('/tools/dynamic');
    const t=tools[0];
    check(tools.length===1 && t.name===tool && t.kind==='node' && t.risk==='low' &&
      t.entry==='entry.mjs' && t.description===manifest.description,'Unexpected dynamic tool list');
    return t.status;
  };
  if(await registered()==='pending')await request('/tools/dynamic/'+tool+'/approve','POST');
  check(await registered()==='active','check_speed inactive');
}

// Source packets are the local E000 float32 fixtures. The browser sends 16 kHz PCM16.
export function frames(unit,index){
  const audio=Buffer.from(unit.audio,'base64'), jpeg=unit.video_frames?.[0];
  check(audio.length===64000 && unit.video_frames?.length===1 && jpeg,'Bad 1 s fixture');
  const pcm=Buffer.alloc(32000);
  for(let i=0;i<16000;i++){
    const f=audio.readFloatLE(i*4);
    check(Number.isFinite(f) && Math.abs(f)<=1,'Bad input PCM');
    pcm.writeInt16LE(Math.min(32767,Math.round(f*32768)),2*i);
  }
  return [{type:'video.frame',source:'screen',jpeg},
    {type:'audio.chunk',pcm16:pcm.toString('base64'),seq:index}];
}

export function signal(pcm){
  const bytes=Buffer.from(pcm,'base64');
  check(bytes.length>0 && bytes.length%2===0,'Invalid Desktop audio.out');
  let power=0;
  for(let i=0;i<bytes.length;i+=2)power+=(bytes.readInt16LE(i)/32768)**2;
  return Math.sqrt(power/(bytes.length/2))>0.001;
}

export function verdict(stats,events){
  return stats.ready && stats.sent===19 && stats.ticks>=19 && stats.nonSilent>0 &&
    !stats.failedTools && stats.completedTools===work.demo.length &&
    equal(events.map(e=>e.event),work.demo);
}

// Desktop-surface sessions never receive foreground.tool (that frame is coding-only). The
// completion receipt is the bridge's own tool_call_ms metric; unit_dropped is the adapter
// dropping queued audio whenever the engine commits slower than the 1 s browser cadence.
export async function receipts(request,name){
  const tools=await request('/metrics/events?kind=tool_call_ms&limit=500');
  const mine=tools.filter(e=>e.payload?.name===name);
  return {completedTools:new Set(mine.filter(e=>e.payload.status==='ok').map(e=>e.refId)).size,
    failedTools:mine.filter(e=>e.payload.status==='error').length,
    dropped:(await request('/metrics/events?kind=unit_dropped&limit=500')).length};
}

export async function smoke(packet,events,stats){
  check(packet.length===19,'Expected 002-speed-main');
  const ws=new WebSocket('ws://127.0.0.1:46300/ws/interaction');
  const ticks=new Set();
  const send=e=>ws.send(JSON.stringify(e));
  let error,ending=false,active=false;
  ws.onerror=()=>{error=Error('Desktop interaction socket failed');};
  ws.onclose=()=>{if(!ending)error??=Error('Desktop closed before session.end');};
  ws.onopen=()=>send({type:'session.start',options:{surface:'desktop',muteOnConnect:false,
    video:true,fc:true,locale:'zh-CN',shareFullTextWithBackground:false}});
  ws.onmessage=({data})=>{
    try{
      const e=JSON.parse(data);
      if(e.type==='session.state'){
        check(!e.error,'Session failure: '+(e.errorKind??'unknown'));
        if(active && !e.active){
          check(ending,'Desktop session ended early');
        }
        active ||= e.active;
        if(e.active && e.backendPhase==='ready' && !e.audioInputPaused && !e.muted)stats.ready=true;
      }
      if(e.type==='unit.tick' && Number.isInteger(e.unitIndex))stats.ticks=ticks.add(e.unitIndex).size;
      if(e.type==='audio.out' && stats.sent>0 && signal(e.pcm))stats.nonSilent++;
    }catch(err){error=err;}
  };
  async function until(predicate,seconds,label){
    const limit=performance.now()+seconds*1000;
    while(!predicate() && !error && performance.now()<limit)await delay(100);
    if(error)throw error;
    check(predicate(),'Timeout: '+label);
  }
  try{
    await until(()=>stats.ready,300,'Desktop model ready');
    check((await api('/interaction/live')).active===true,'Session not owned by Desktop');
    const start=performance.now();
    for(const [i,unit] of packet.entries()){
      await delay(Math.max(0,start+i*1000-performance.now()));
      if(error)throw error;
      for(const frame of frames(unit,i))send(frame);
      stats.sent++;
    }
    // Late tool results keep arriving after the last input; poll the Desktop's own receipts.
    const limit=performance.now()+120*1000;
    while(!error && performance.now()<limit){
      Object.assign(stats,await receipts(api,tool));
      if(verdict(stats,events))break;
      await delay(2000);
    }
    if(error)throw error;
    Object.assign(stats,await receipts(api,tool));
    const passed=verdict(stats,events);
    if(!passed)stats.shortfall=`${stats.completedTools} completed check_speed receipts, ${stats.dropped} units dropped; need three correct calls`;
    // Keep consuming late events; reject extra calls even during shutdown.
    await delay(2000);
    ending=true;
    send({type:'session.end',keepBackground:false});
    // session-bridge clears live ownership on end; it sends no final session.state.
    for(let i=0;i<50;i++){
      if((await api('/interaction/live')).active===false){stats.released=true;break;}
      await delay(200);
    }
    if(error)throw error;
    check(stats.released,'Desktop did not release the session');
    check(verdict(stats,events)===passed,'Final results changed');
    check(passed,stats.shortfall);
  }finally{ws.close();}
}

function prepare(run){
  const dir=join(run,'tools','speed');
  fs.mkdirSync(join(run,'tools'));
  fs.mkdirSync(dir);
  const entry=fs.readFileSync(join(root,'scripts','entry.mjs'),'utf8').replaceAll('\r\n','\n');
  check(createHash('sha256').update(entry).digest('hex')===
    'edee4e208a50d2889d0657677342889e25ca8d189896cb97220fb8fb3714052e','Review changed tool before approval');
  check(manifest.kind==='node' && manifest.name===tool && manifest.entry==='entry.mjs' &&
    manifest.risk==='low','Unexpected check_speed manifest');
  fs.writeFileSync(join(dir,'entry.mjs'),entry,{flag:'wx'});
  write(join(dir,'manifest.json'),manifest);
  write(join(run,'config.json'),localConfig());
  // Each run gets a fresh data directory, so the recording plugin's ASR auto-download would
  // fetch ~330 MB of sherpa-onnx models from a public CDN on every launch. Upstream's own
  // process switch turns it off; the voice loop never depends on that transcription.
  Object.assign(process.env,{CPM_CONFIG_FILE:join(run,'config.json'),CPM_DATA_DIR:join(run,'data'),
    CPM_DYNAMIC_TOOLS_DIR:join(run,'tools'),RYZEN_STUDIO_TOKEN:randomBytes(32).toString('hex'),
    CPM_BIND_HOST:'127.0.0.1',CPM_ALLOWED_HOSTS:'127.0.0.1:46300,127.0.0.1:8066',CPM_ASR_AUTO_DOWNLOAD:'0'});
}

async function main(){
  const [run,voice,mode]=process.argv.slice(2);
  check(run && voice && ['smoke','live'].includes(mode),'Launch through desktop_first.py');
  prepare(run);
  const reference=fs.readFileSync(voice);
  check(reference.toString('ascii',0,4)==='RIFF','Missing reference WAV');
  const require=createRequire(import.meta.url);
  const dist=resolve('packages/admin-server/dist');
  const {gateway}=require(join(dist,'o55/gateway.js'));
  const {startServer}=require(join(dist,'index.js'));
  const events=[];
  const http=board(id,process.env.RYZEN_STUDIO_TOKEN,e=>{if(mode==='smoke')events.push(e);});
  let proxy,admin;
  const stopped=once(process.stdin,'end');
  process.stdin.resume();
  try{
    proxy=await gateway();
    proxy.ready(reference.toString('base64'));
    http.listen(8765,'127.0.0.1');
    await once(http,'listening');
    admin=await startServer({host:'127.0.0.1',port:46300,portFallback:false,guard:true,
      webDist:resolve('apps/admin-web/dist')});
    check(admin.port===46300,'Unexpected port');
    const home=await fetch(adminURL+'/',{redirect:'error',signal:AbortSignal.timeout(6000)});
    check(home.ok && home.headers.get('content-type')?.includes('text/html') &&
      (await home.text()).includes('<script'),'Missing Desktop UI');
    await verifyAdmin();
    write(join(run,'ready.json'),{mode,adminWeb:true,localConfig:true,toolActive:true,humanVerified:false});
    if(mode==='live')await stopped;
    else {
      const stats={ready:false,sent:0,ticks:0,nonSilent:0,completedTools:0,failedTools:0,dropped:0,passed:false};
      try{
        await Promise.race([smoke(read(join(run,'packet.json')),events,stats),
          stopped.then(()=>{throw Error('Launcher stopped');})]);
        stats.passed=true;
      }finally{
        write(join(run,'smoke.json'),{...stats,synthetic:true,humanVerified:false,
          calls:events.map(e=>e.event)});
      }
    }
  }finally{
    try{await admin?.close();}finally{proxy?.close();http.close();http.closeAllConnections();}
  }
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href){
  main().then(()=>process.exit(0),err=>{console.error(err);process.exit(1);});
}
