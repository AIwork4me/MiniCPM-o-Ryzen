import test from 'node:test';
import assert from 'node:assert/strict';
import {readWork} from '../../scripts/board.mjs';
import {replay,startTrace} from '../../scripts/fc-bench.mjs';
import {makeProbe,probe} from './probe.mjs';

const {work,manifest}=readWork('001-backpack');
const reference='UklGRg==';
const first={audio:Buffer.alloc(64000).toString('base64'),video_frames:['/9j/2Q=='],input_id:'u0000'};
const packet=stage=>makeProbe(stage,work,manifest,reference,first);

function fake(fault='') {
  const sent=[], logs=[];
  class Socket {
    constructor(url) {
      assert.equal(url,'ws://127.0.0.1:19095/backend');
      queueMicrotask(()=>this.onopen());
    }
    emit(e){queueMicrotask(()=>this.onmessage({data:JSON.stringify(e)}));}
    close(){}
    send(s) {
      const m=JSON.parse(s);
      sent.push(m);
      if (m.type==='session.init') {
        if (fault==='drop') return queueMicrotask(()=>this.onclose());
        if (fault==='timeout') return;
        this.emit({type:'session.created',model_family:fault==='family'?'o45':'o5',mode:'full_duplex',
          session_config:{input_mode:m.payload.input_mode,generate_audio:true}});
      } else if (m.type==='input.append') {
        if (fault==='early') return this.emit({type:'session.closed',reason:'client_closed'});
        this.emit({type:'response.unit.started',unit_index:4,input_id:fault==='id'?'u1234':'u0000'});
        this.emit({type:'response.unit.committed',unit_index:fault==='index'?5:4});
      } else if (m.type==='session.close') {
        this.emit({type:'session.closed',reason:'client_closed'});
      }
    }
  }
  return {sent,logs,options:{Socket,log:s=>logs.push(s),hold:1,timeout:1000}};
}

test('omni input and FC config exactly match the benchmark wire format',async()=>{
  const a=fake(), b=fake();
  await replay({work,manifest,inputs:[first],reference,trace:startTrace(work,manifest),
    Socket:a.options.Socket,drain:1});
  await probe(packet('omni'),b.options);
  assert.deepEqual(b.sent,a.sent);
  assert.ok(b.logs.some(x=>x.includes('received.response.unit.committed')));
  assert.ok(!b.logs.join('').includes(reference));
});
test('init probes send no input and differ only by one system segment',async()=>{
  const a=fake(), b=fake();
  await probe(packet('init'),a.options);
  await probe(packet('init-text'),b.options);
  assert.deepEqual(a.sent.map(x=>x.type),['session.init','session.close']);
  assert.equal(a.sent[0].payload.system.segments.pop().kind,'audio');
  assert.deepEqual(a.sent,b.sent);
});
test('audio control keeps the exact audio bytes, no frame, correct mode',async()=>{
  const a=fake();
  await probe(packet('audio'),a.options);
  assert.equal(a.sent[0].payload.input_mode,'audio');
  assert.deepEqual(a.sent[1].input,{...first,video_frames:[]});
  assert.equal(first.video_frames.length,1);
});
test('reject invalid stage, input or port before sending data',()=>{
  assert.throws(()=>packet('other'));
  assert.throws(()=>makeProbe('audio',work,manifest,reference,{}));
  assert.throws(()=>probe(packet('init'),{port:0}));
});
for (const fault of ['family','id','index','drop','early','timeout']) {
  test('fail on '+fault,async()=>{
    const a=fake(fault);
    await assert.rejects(probe(packet('omni'),{...a.options,timeout:100}));
    assert.ok(!a.sent.some(x=>x.type==='session.close'));
  });
}
