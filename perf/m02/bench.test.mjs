// M02 bench: the init must be the Desktop wire format for both modes, and the plain voice shim
// must turn the reference WAV into float32 without touching its samples.
import test from 'node:test';
import assert from 'node:assert/strict';
import {desktopInit,wavToFloat32,MODES} from './bench.mjs';

const work={prompt:'任务提示词'};
const manifest={name:'check_speed',description:'d',paramsSchema:{type:'object',properties:{}}};

function wav(samples,rate=16000){
  const data=Buffer.alloc(samples.length*2);
  samples.forEach((s,i)=>data.writeInt16LE(s,i*2));
  const h=Buffer.alloc(44);
  h.write('RIFF',0);h.writeUInt32LE(36+data.length,4);h.write('WAVE',8);h.write('fmt ',12);h.writeUInt32LE(16,16);
  h.writeUInt16LE(1,20);h.writeUInt16LE(1,22);h.writeUInt32LE(rate,24);h.writeUInt32LE(rate*2,28);h.writeUInt16LE(2,32);
  h.writeUInt16LE(16,34);h.write('data',36);h.writeUInt32LE(data.length,40);
  return Buffer.concat([h,data]).toString('base64');
}

test('two modes only: chat is plain duplex, agent is FC',()=>{
  assert.deepEqual(MODES,{chat:false,agent:true});
});

test('agent init carries tools, reference voice segments and the FC-only config',()=>{
  const {payload:p}=desktopInit(true,{work,manifest,wav:wav([0,16384,-16384])});
  assert.equal(p.protocol_version,'5');assert.equal(p.input_mode,'omni');assert.equal(p.mode,'full_duplex');
  assert.equal(p.fc_duplex,true);assert.equal(p.generate_audio,true);
  assert.deepEqual(Object.keys(p.config).sort(),['decoding_policy','non_spoken_scheduling']);
  assert.equal(p.config.decoding_policy,'constrained_decoding');assert.equal(p.config.non_spoken_scheduling,'quality');
  assert.equal(p.system.tools.length,1);assert.equal(p.system.tools[0].function.name,'check_speed');
  assert.deepEqual(p.system.segments.map(s=>s.kind),['text','text','audio']);
  assert.equal(p.tts_prompt_audio.format,'wav');
  assert.equal('system_prompt' in p,false);assert.equal('voice' in p,false);
});

test('chat init has no tools, fc_duplex=false and the plain voice shim',()=>{
  const {payload:p}=desktopInit(false,{work,manifest,wav:wav([0,16384,-16384])});
  assert.equal(p.fc_duplex,false);assert.equal(p.input_mode,'omni');assert.equal(p.generate_audio,true);
  assert.deepEqual(p.system.tools,[]);assert.deepEqual(p.system.segments,[{kind:'text',text:'任务提示词'}]);
  assert.deepEqual(p.config,{decoding_policy:'constrained_decoding'});
  assert.equal(p.system_prompt,'任务提示词');
  assert.equal(typeof p.voice.ref_audio_base64,'string');assert.equal(p.voice.tts_ref_audio_base64,p.voice.ref_audio_base64);
});

test('WAV -> float32 keeps sample values and order (PCM16 mono)',()=>{
  const f32=Buffer.from(wavToFloat32(wav([0,16384,-16384,32767,-32768])),'base64');
  assert.equal(f32.length,20);
  const out=[0,16384,-16384,32767,-32768].map((s,i)=>f32.readFloatLE(i*4));
  assert.deepEqual(out.slice(0,3),[0,0.5,-0.5]);
  assert.ok(Math.abs(out[3]-32767/32768)<1e-9&&Math.abs(out[4]+1)<1e-9);
  assert.throws(()=>wavToFloat32(Buffer.from('notawav').toString('base64')),/RIFF/);
});
