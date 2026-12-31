// Use the gateway compiled from OpenBMB's Desktop source, independent of the macOS installer.
import {join} from 'node:path';
import {randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import {root,board,readWork} from './board.mjs';
import {handshake} from './probe.mjs';

const [id,backend]=process.argv.slice(2);
const {work,manifest}=readWork(id);
const local=join(root,'.local'), desktop=join(local,'desktop');
const run=join(local,'runs',id,Date.now().toString());
const dir=join(run,'tools',work.tool);
fs.mkdirSync(dir,{recursive:true});
fs.copyFileSync(join(root,'scripts','entry.mjs'),join(dir,'entry.mjs'));
fs.writeFileSync(join(dir,'manifest.json'),JSON.stringify(manifest,null,2));
const voice=fs.readFileSync(join(local,'engine','tools/omni/assets/default_ref_audio/default_ref_audio.wav'));
if(voice.toString('ascii',0,4)!=='RIFF')throw Error('Missing reference WAV');
const token=randomBytes(32).toString('hex');
const guard='127.0.0.1:46300,localhost:46300,127.0.0.1:8066,localhost:8066';
process.env.CPM_ALLOWED_HOSTS=guard;
const {gateway}=createRequire(import.meta.url)(join(desktop,'packages/admin-server/dist/o55/gateway.js'));
const proxy=await gateway();
const http=board(id, token, e=>fs.appendFileSync(join(run,'events.jsonl'),JSON.stringify(e)+'\n'));
let admin;
function stop(){
  if (admin && admin.exitCode===null) admin.kill();
  http.close(); proxy.close();
}
process.once('SIGINT',()=>{stop();process.exit(130);});
process.once('SIGTERM',()=>{stop();process.exit(143);});
try {
  proxy.ready(voice.toString('base64'));
  const check=await handshake(work,manifest);
  fs.writeFileSync(join(run,'handshake.json'),JSON.stringify({id,requested_backend:backend,...check},null,2));
  console.log('Handshake only / no inference result:',check);
  http.listen(8765,'127.0.0.1');
  await once(http,'listening');
  const env={...process.env,RYZEN_STUDIO_TOKEN:token,CPM_BIND_HOST:'127.0.0.1',ADMIN_PORT:'46300',
    CPM_WEB_DIST:join(desktop,'apps/admin-web/dist'),CPM_DATA_DIR:join(local,'data',id),
    CPM_DYNAMIC_TOOLS_DIR:join(run,'tools')};
  for (const name of ['CPM_DB_FILE','CPMO_MODE','CPM_HARNESS_MODE','OPENAI_API_KEY','MCP_API_KEY',
                       'MODEL_BEST_API_KEY','MODELBEST_API_KEY','ANTHROPIC_API_KEY']) delete env[name];
  admin=spawn(process.execPath,[join(desktop,'packages/admin-server/dist/index.js')],{
    env,cwd:desktop,stdio:'inherit'
  });
  const done=once(admin,'exit');
  let ready=false;
  for(let i=0;i<120 && admin.exitCode===null;i++){
    try {
      const r=await fetch('http://127.0.0.1:46300/',{signal:AbortSignal.timeout(1500),redirect:'error'});
      if(r.ok && r.headers.get('content-type')?.includes('text/html')){ready=true;break;}
    } catch {}
    await new Promise(resolve=>setTimeout(resolve,500));
  }
  if(!ready)throw Error('Desktop admin-web did not start');
  console.log('Desktop http://127.0.0.1:46300  |  Board http://127.0.0.1:8765');
  console.log('Select semantic-v5 / ws://127.0.0.1:8066/v1/realtime and enable only',manifest.name);
  console.log('Work prompt:',work.prompt);
  const [code]=await done;
  process.exitCode=code??1;
} finally {stop();}
