import test from 'node:test';
import assert from 'node:assert/strict';
import {dist,startTrace,replay} from '../scripts/fc-bench.mjs';
import {readWork} from '../scripts/board.mjs';

const {work,manifest}=readWork('002-speed');
const input={input_id:'u0000'};
const started={type:'response.unit.started',unit_index:7,input_id:'u0000'};
const end={type:'response.unit.committed',unit_index:7};

test('nearest rank p95 excludes missing values without changing genuine zero',()=>{
  assert.deepEqual(dist([null,undefined]),{n:0,p50:null,p95:null});
  assert.deepEqual(dist([0,2,1,null,9,NaN]),{n:4,p50:1,p95:9});
});

test('delayed metrics and silent PCM are not speech evidence',()=>{
  const t=startTrace(work,manifest);
  t.sent(input,101,100); t.handle(started,200); t.handle(end,1150);
  t.handle({type:'response.unit.metrics',unit_index:7,input_id:input.input_id,
    queue_wait_ms:0,cost_tts_ms:null,prefill_submit_ms:4},1400);
  t.handle({type:'response.spoken.delta',unit_index:7,audio:Buffer.alloc(96000).toString('base64'),sample_rate:24000},1410);
  const a=t.report(1);
  assert.equal(a.summary.commit_ms.p50,1049);
  assert.equal(a.summary.over_1s,1);
  assert.equal(a.summary.queue_wait_ms.p95,0);
  assert.equal(a.summary.cost_tts_ms.n,0);
  assert.equal(a.summary.signal_ms.n,0);
  assert.equal(a.summary.pcm_ms.p50,1309);
  assert.equal(a.audio[0].duration_ms,1000);
  assert.throws(()=>t.handle(end,1500));
});

test('wrong tool and missing reply cannot look like successful tool calls',()=>{
  const t=startTrace(work,manifest);
  t.sent(input,0,0); t.handle(started,1);
  t.handle({type:'response.tool_call.done',tool_call_id:'bad',call:{name:'unknown'}},3);
  const answer=t.handle({type:'response.tool_call.done',tool_call_id:'real',
    call:{name:'check_speed',arguments:{before:60,after:30,claim:3}}},4);
  assert.match(answer.content,/2.00/);
  assert.equal(t.report(1).summary.valid_acked,0);
  t.sent({input_id:'u0001'},1000,1000);
  t.handle({...started,input_id:'u0001',unit_index:8,tool_events:[{tool_call_id:'real'}]},1040);
  assert.equal(t.report(2).summary.valid_acked,1);
  assert.equal(t.report(2).summary.issues,1);
});

test('open loop sends a second input before any commit, ignores text deltas for PCM timing',async()=>{
  const trace=startTrace(work,manifest);
  class TestSocket{
    constructor(){queueMicrotask(()=>this.onopen());this.seen=0;}
    emit(e){queueMicrotask(()=>this.onmessage({data:JSON.stringify(e)}));}
    close(){}
    send(s){
      const e=JSON.parse(s);
      if(e.type==='session.init'){
        assert.equal(e.payload.fc_duplex,true);
        this.emit({type:'session.created',model_family:'o5',mode:'full_duplex',
          session_config:{input_mode:'omni',generate_audio:true}});
      }else if(e.type==='input.append' && ++this.seen===2){
        this.emit(started);
        this.emit({type:'response.spoken.delta',unit_index:7,steps:[{text:'example'}]});
        this.emit(end);
        this.emit({...started,input_id:'u0001',unit_index:8});
        this.emit({...end,unit_index:8});
      }else if(e.type==='session.close')this.emit({type:'session.closed',reason:'client_closed'});
    }
  }
  await replay({work,manifest,inputs:[input,{input_id:'u0001'}],trace,reference:'test',Socket:TestSocket,interval:10,drain:1});
  assert.equal(trace.report(2).summary.committed,2);
  assert.equal(trace.report(2).summary.pcm_ms.n,0);
});

test('FC metrics are joined by both identifiers even when delivered early',()=>{
  const t=startTrace(work,manifest);
  t.sent(input,100,100);
  t.handle({type:'response.unit.metrics',unit_index:7,input_id:'u0000',generate_ms:12},112);
  t.handle(started,113); t.handle(end,115);
  const a=t.report(1);
  assert.equal(a.summary.generate_ms.p50,12);
  assert.equal(a.summary.metrics,1);
  assert.equal(a.units[0].metrics_unit,7);
  assert.equal(a.issues.length,0);
});

test('misjoined or duplicate measurements never enter a distribution',()=>{
  for(const kind of ['early','late','duplicate']) {
    const t=startTrace(work,manifest);
    const m={type:'response.unit.metrics',input_id:'u0000',unit_index:kind==='duplicate'?7:6,cost_tts_ms:888};
    t.sent(input,100,100);
    if(kind==='early') t.handle(m,105);
    t.handle(started,110); t.handle(end,120);
    if(kind!=='early') t.handle(m,130);
    if(kind==='duplicate') t.handle(m,140);
    const a=t.report(1);
    assert.deepEqual(t.report(1),a);
    assert.equal(a.summary.metrics,0);
    assert.equal(a.summary.cost_tts_ms.n,0);
    assert.equal(a.summary.commit_ms.p50,20);
    assert.equal(a.issues.length,1);
  }
});
