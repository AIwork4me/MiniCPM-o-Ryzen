import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {once} from 'node:events';
import {packing,speed} from '../scripts/scenes.mjs';
import {board,root,readWork} from '../scripts/board.mjs';
import {assertCreated} from '../scripts/probe.mjs';

test('a badge never becomes a school card',()=>{
  let v=packing();
  for(const event of readWork('001-backpack').work.demo.slice(0,3))v=packing(v.state,event);
  assert.deepEqual(v.state,{umbrella:'seen',milk:'waive',card:'wait'});
  assert.match(v.reply,/工牌/);
  assert.equal(packing(v.state,{action:'seen',item:'unclear'}).state.card,'wait');
  assert.equal(packing(v.state,{action:'seen',item:'card'}).title,'清单已核对');
});
test('removal, repeat, waive and restore',()=>{
  let v=packing();
  const next=action=>v=packing(v.state,{action,item:'card'});
  next('seen');next('seen');next('remove');assert.equal(v.state.card,'wait');
  next('waive');next('seen');assert.equal(v.state.card,'waive');
  next('restore');assert.equal(v.state.card,'wait');
});
test('only approved categories and fields',()=>{
  for(const a of [{action:'seen',item:'__proto__'},{item:'milk',action:'seen',text:'free'},null,{}, {item:'badge',action:'waive'}])
    assert.throws(()=>packing(undefined,a));
  assert.throws(()=>readWork('../etc'));
});
test('speech correction and new numbers',()=>{
  const results=readWork('002-speed').work.demo.map(e=>speed(null,e).title);
  assert.deepEqual(results,['这句再来一遍','数字对上了','这句再来一遍']);
  assert.throws(()=>speed(null,{before:1,after:0,claim:1}));
  assert.throws(()=>speed(null,{before:1,after:'1',claim:1}));
});
test('session has to identify O5, camera, duplex and audio',()=>{
  const ev={type:'session.created',mode:'full_duplex',model_family:'o5',session_config:{input_mode:'omni',generate_audio:true}};
  assertCreated(ev);
  for (const bad of [{model_family:'o45'},{session_config:{input_mode:'audio',generate_audio:true}},{type:'session.queue_done'},{}]) {
    assert.throws(()=>assertCreated(Object.keys(bad).length?{...ev,...bad}:bad));
  }
});
test('rehearsal is visibly labelled and isolated',async t=>{
  const s=board('001-backpack',null);s.listen(0,'127.0.0.1');await once(s,'listening');t.after(()=>s.close());
  const url='http://127.0.0.1:'+s.address().port;
  const post={method:'POST',headers:{'content-type':'application/json'},body:'{}'};
  assert.equal((await fetch(url+'/call',post)).status,404);
  assert.equal((await fetch(url+'/next',{...post,headers:{...post.headers,origin:'https://example.com'}})).status,403);
  for(let i=0;i<4;i++)assert.equal((await fetch(url+'/next',post)).status,200);
  const a=await (await fetch(url+'/state')).json();assert.ok(a.rehearsal);assert.equal(a.seq,4);
  assert.equal(a.title,'清单已核对');
});
test('Desktop stdin adapter -> local HTTP -> tool reply, no model involved',async t=>{
  const events=[];
  const s=board('002-speed','local-test',e=>events.push(e));
  // The actual tool has a fixed loopback destination. Stop an existing board before running this test.
  s.listen(8765,'127.0.0.1');await once(s,'listening');t.after(()=>s.close());
  const post={method:'POST',headers:{'content-type':'application/json'},body:'{}'};
  assert.equal((await fetch('http://127.0.0.1:8765/next',post)).status,404);
  assert.equal((await fetch('http://127.0.0.1:8765/call',post)).status,403);
  const dir=fs.mkdtempSync(join(tmpdir(),'studio-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  fs.copyFileSync(join(root,'scripts','entry.mjs'),join(dir,'entry.mjs'));
  fs.copyFileSync(join(root,'tools','speed','manifest.json'),join(dir,'manifest.json'));
  const child=spawn(process.execPath,['entry.mjs'],{cwd:dir,env:{...process.env,RYZEN_STUDIO_TOKEN:'local-test'}});
  let text='';child.stdout.setEncoding('utf8');child.stdout.on('data',data=>text+=data);
  child.stdin.end(JSON.stringify({before:60,after:30,claim:3}));
  const [code]=await once(child,'close');assert.equal(code,0);assert.match(text,/2.00/);
  assert.equal(events.length,1);assert.equal(events[0].tool,'check_speed');
});
