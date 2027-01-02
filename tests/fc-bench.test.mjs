import test from 'node:test';
import assert from 'node:assert/strict';
import {dist,quantile,startTrace,replay} from '../scripts/fc-bench.mjs';
import {scenes} from '../scripts/scenes.mjs';
import {desktopInit,readScene} from '../perf/m02/bench.mjs';
import {readWork} from '../scripts/board.mjs';

const {work,manifest}=readWork('002-speed');
const input={input_id:'u0000'};
const started={type:'response.unit.started',unit_index:7,input_id:'u0000'};
const end={type:'response.unit.committed',unit_index:7};

test('client summary keeps nearest rank (legacy) and adds the formal linear quantiles',()=>{
  assert.deepEqual(dist([null,undefined]),{n:0,p50:null,p95:null,p50_linear:null,p95_linear:null,quantile:'nearest_rank'});
  const d=dist([0,2,1,null,9,NaN]);
  assert.deepEqual([d.n,d.p50,d.p95,d.p50_linear,d.quantile],[4,1,9,1.5,'nearest_rank']);
  assert.ok(Math.abs(d.p95_linear-7.95)<1e-9);
  assert.equal(quantile([1,2,3,4,5],.95),4.8);              // numpy default, R type 7: same as the Mac reference
  assert.equal(quantile([1,2,3,4,5],.95,'nearest_rank'),5);  // ceil(q*n)-1
  assert.equal(quantile([0,1,2,9],.5,'nearest_rank'),1);          // differs from the Python legacy round(q*(n-1)) -> 2: why only linear is formal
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

test('MAC_PARITY tools: calculator evaluates arithmetic only, get_current_time formats local time',()=>{
  assert.equal(scenes.calculator(undefined,{expression:'17*23'}).reply,'计算结果：391。');
  assert.equal(scenes.calculator(undefined,{expression:'(12 + 5) * 3'}).reply,'计算结果：51。');
  assert.equal(scenes.calculator(undefined,{expression:'123+456'}).reply,'计算结果：579。');
  assert.equal(scenes.calculator(undefined,{expression:'10/4'}).reply,'计算结果：2.5。');
  for(const bad of ['process.exit(1)','1/0','2**3','a+1','','1+'])assert.throws(()=>scenes.calculator(undefined,{expression:bad}));
  assert.throws(()=>scenes.get_current_time(undefined,{zone:'x'}));
  assert.equal(scenes.get_current_time(undefined,{},new Date(2027,0,2,4,5)).reply,'现在是 2027年1月2日 星期六 04:05。');
});

test('MAC_PARITY scene: the Anionex session.init, two tools, max_slice_nums=2, exact card image',()=>{
  const {work,manifest,parity}=readScene('mac:mp-math');
  assert.equal(parity.max_slice_nums,2);
  assert.deepEqual(parity.frame_plan,Array(19).fill('card.jpg'));
  const init=desktopInit(true,{work,manifest,wav:'QUJD',parity}).payload;
  assert.equal(init.fc_duplex,true);assert.equal(init.generate_audio,true);assert.equal(init.max_slice_nums,2);
  assert.equal(init.protocol_version,undefined);assert.equal(init.config,undefined);assert.equal(init.tts_prompt_audio,undefined);
  assert.deepEqual(init.system.tools.map(t=>t.function.name),['get_current_time','calculator']);
  assert.ok(init.system.segments.every(s=>s.kind==='text'));
  const plain=desktopInit(false,{work,manifest,wav:'QUJD',parity}).payload;
  assert.deepEqual(plain,{system_prompt:'Streaming Omni Conversation.',fc_duplex:false,use_tts:true,max_slice_nums:2});
  const t=startTrace(work,manifest);t.sent({input_id:'u0000'},100,100);
  t.handle({type:'response.unit.started',unit_index:0,input_id:'u0000'},150);
  const reply=t.handle({type:'response.tool_call.done',unit_index:0,tool_call_id:'c1',call:{name:'calculator',arguments:'{"expression":"17*23"}'}},400);
  assert.deepEqual(reply,{type:'tool_result',tool_call_id:'c1',content:'计算结果：391。'});
  t.handle({type:'response.tool_call.done',unit_index:0,tool_call_id:'c2',call:{name:'get_current_time',arguments:{}}},500);
  // a tool outside the scene is answered with the invalid-content receipt and counted as a rejected call
  const rejected=t.handle({type:'response.tool_call.done',unit_index:0,tool_call_id:'c3',call:{name:'check_speed',arguments:{}}},600);
  assert.deepEqual(rejected,{type:'tool_result',tool_call_id:'c3',content:'Invalid tool or arguments'});
  const report=t.report(1);
  assert.deepEqual(report.tools.map(c=>c.name+':'+c.ok),['calculator:true','get_current_time:true','check_speed:false']);
  assert.deepEqual(report.issues,['tool_rejected']);
  assert.equal(report.summary.tool_calls,3);
  assert.equal(report.summary.valid_acked,0);   // receipts count once the next unit's started event acknowledges them
  t.sent({input_id:'u0001'},650,650);
  t.handle({type:'response.unit.started',unit_index:1,input_id:'u0001',tool_events:[{tool_call_id:'c1'},{tool_call_id:'c2'},{tool_call_id:'c3'}]},700);
  assert.equal(t.report(1).summary.valid_acked,2);
  // the Desktop default stays untouched when no parity scene is given
  const {work:w2,manifest:m2}=readScene('002-speed');
  assert.equal(desktopInit(true,{work:w2,manifest:m2,wav:'QUJD',slices:0}).payload.max_slice_nums,undefined);
});
