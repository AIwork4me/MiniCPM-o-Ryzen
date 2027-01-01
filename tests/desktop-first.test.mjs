import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
import {localConfig,verifyAdmin,frames,signal,verdict,receipts} from '../scripts/desktop-first.mjs';
import {once} from 'node:events';
import {board,readWork} from '../scripts/board.mjs';

const {manifest,work}=readWork('002-speed');
function admin(config,tools=[{...manifest,status:'pending'}]){
  return async (url,method)=>{
    if(url.startsWith('/config/')){
      return {fields:Object.entries(config[url.split('/').at(-1)]).map(([key,value])=>({key,value}))};
    }
    if(url==='/tools/dynamic')return tools;
    assert.equal(url,'/tools/dynamic/check_speed/approve');
    assert.equal(method,'POST');
    tools[0].status='active';
  };
}

test('default Desktop profile uses local O5 and the reviewed dynamic tool',async()=>{
  const config=localConfig();
  assert.equal(config['o5-adapter'].backendWsUrl,'ws://127.0.0.1:8066/v1/realtime');
  assert.equal(config.interaction.profiles[0].mode,'frontend-only');
  assert.equal(config.interaction.profiles[0].taskPrompt,work.prompt);
  // frontend-only drops a dynamic tool unless the brain gate can resolve it: background must stay on.
  assert.deepEqual(config.tools.switchOverrides.check_speed,{frontend:true,background:true,skill:false});
  await verifyAdmin(admin(config));
});

test('reject config mismatch, unexpected tools and disabled approval',async()=>{
  const config=localConfig();
  config['o5-adapter'].backendWsUrl='ws://other.invalid';
  await assert.rejects(verifyAdmin(admin(config)),/backendWsUrl/);
  for(const tools of [[],[manifest,manifest],[{...manifest,kind:'shell'}],[{...manifest,status:'disabled'}]]){
    await assert.rejects(verifyAdmin(admin(localConfig(),tools)),/Unexpected dynamic|inactive/);
  }
});

test('one video frame precedes each second of 16 kHz PCM16',()=>{
  const data=Buffer.alloc(64000);
  data.writeFloatLE(-1);data.writeFloatLE(0.5,4);data.writeFloatLE(1,8);
  const unit=()=>({audio:data.toString('base64'),video_frames:['jpeg']});
  const [v,a]=frames(unit(),4);
  assert.deepEqual(v,{type:'video.frame',source:'screen',jpeg:'jpeg'});
  assert.equal(a.type,'audio.chunk');assert.equal(a.seq,4);
  const pcm=Buffer.from(a.pcm16,'base64');
  assert.equal(pcm.length,32000);
  assert.deepEqual([0,2,4].map(i=>pcm.readInt16LE(i)),[-32768,16384,32767]);
  data.writeFloatLE(NaN);
  assert.throws(()=>frames(unit(),0),/Bad input/);
});

test('audio energy, board and Desktop completion are independent gates',()=>{
  assert.equal(signal(Buffer.alloc(1024).toString('base64')),false);
  assert.equal(signal(Buffer.alloc(1024,24).toString('base64')),true);
  assert.throws(()=>signal('AQ=='),/Invalid/);
  const stats={ready:true,sent:19,ticks:19,nonSilent:1,completedTools:3,failedTools:0};
  const calls=work.demo.map(event=>({event}));
  assert.equal(verdict(stats,calls),true);
  for(const change of [{nonSilent:0},{sent:18},{ticks:18},{completedTools:2},{failedTools:1},{ready:false}]){
    assert.ok(!verdict({...stats,...change},calls));
  }
  assert.ok(!verdict(stats,calls.slice().reverse()));
  assert.ok(!verdict(stats,[...calls,calls[0]]));
});

test('desktop-surface tool receipts come from the bridge metric, not the coding-only frame',async()=>{
  const calls=[
    {refId:'a',payload:{name:'check_speed',status:'ok'}},
    {refId:'a',payload:{name:'check_speed',status:'ok'}}, // same call seen on a later poll
    {refId:'b',payload:{name:'check_speed',status:'error'}},
    {refId:'c',payload:{name:'calculate',status:'ok'}}, // another tool, not counted
  ];
  const request=async url=>{
    if(url.startsWith('/metrics/events?kind=tool_call_ms'))return calls;
    assert.equal(url,'/metrics/events?kind=unit_dropped&limit=500');
    return [{},{},{}];
  };
  assert.deepEqual(await receipts(request,'check_speed'),{completedTools:1,failedTools:1,dropped:3});
});

test('the screen-share card reveals only one after-time at once',()=>{
  const html=fs.readFileSync(new URL('../web/speed.html',import.meta.url),'utf8');
  const label={textContent:html.match(/id="seconds"[^>]*>(\d+)/)[1]},button={};
  vm.runInNewContext(html.match(/<script>([\s\S]+?)<\/script>/)[1],{
    document:{querySelector:s=>s==='#seconds'?label:button}});
  assert.equal(label.textContent,'30');
  button.onclick();assert.equal(label.textContent,'20');
  button.onclick();assert.equal(label.textContent,'30');
});

test('sharing the card does not change board state or include the answer',async t=>{
  const server=board('002-speed','local-test',()=>assert.fail('card attempted to call the tool'));
  server.listen(0,'127.0.0.1');await once(server,'listening');t.after(()=>server.close());
  const base='http://127.0.0.1:'+server.address().port;
  const card=await fetch(base+'/speed');
  assert.equal(card.status,200);
  assert.doesNotMatch(await card.text(),/check_speed|这句再来一遍|数字对上了/);
  assert.equal((await (await fetch(base+'/state')).json()).seq,0);
});
