const names = {umbrella:'雨伞',milk:'牛奶',card:'校卡'};
const labels = {wait:'待核对',seen:'已见',waive:'不用带'};
const exact = (obj,keys) => obj && typeof obj==='object' &&
  Object.keys(obj).sort().join('|')===keys && !Object.keys(obj).some(k=>k.includes('|'));

export function packing(state={umbrella:'wait',milk:'wait',card:'wait'}, event) {
  let note = '请逐件给我看';
  if (event !== undefined) {
    if (!exact(event,'action|item')) throw Error('fields');
    const {action,item}=event;
    if (!['seen','waive','restore','remove'].includes(action) || typeof item!=='string') throw Error('action');
    if (item==='badge' || item==='unclear') {
      if (action!=='seen') throw Error('item');
      note = item==='badge' ? '看到了工牌，不能当校卡' : '卡面没看清，请把正面转过来';
    } else {
      if (!Object.hasOwn(names,item)) throw Error('item');
      const value = action==='waive'?'waive':action==='restore'?'wait':
        state[item]==='waive'?'waive':action==='seen'?'seen':'wait';
      state={...state,[item]:value};
      note=names[item]+' · '+labels[value];
    }
  }
  const rows=Object.entries(state).map(([k,v])=>[names[k],labels[v],v]);
  const missing=rows.filter(r=>r[2]==='wait').map(r=>r[0]);
  const title=missing.length?'还差 '+missing.length+' 件':'清单已核对';
  const reply=note+'。'+(missing.length?'待核对：'+missing.join('、'):'已无待核对物品');
  return {state,rows,note,title,reply};
}

export function speed(state,event) {
  if (event===undefined) return {state:null,title:'等你开讲',rows:[],note:'请出示两组耗时，再说出倍数'};
  if (!exact(event,'after|before|claim') || Object.values(event).some(x=>!Number.isFinite(x)||x<=0||x>1e7||x<1e-6)) throw Error('numbers');
  const {before,after,claim}=event;
  const ratio=before/after;
  const good=Math.abs(claim-ratio)<0.005;
  const title=good?'数字对上了':'这句再来一遍';
  const note=before+' ÷ '+after+' ≈ '+ratio.toFixed(2)+' 倍';
  return {state:event,title,note,reply:title+'。口播 '+claim+' 倍，按耗时计算 '+note,
    rows:[['优化前',before+' 秒',''],['优化后',after+' 秒',''],['口播',claim+' 倍',good?'seen':'wrong']]};
}
// MAC_PARITY tools: the two functions the Mac reference benchmark registers (Anionex de75227
// sessions.json), implemented locally so the same questions can be replayed here.
// calculator evaluates a plain arithmetic expression (digits, decimal point, + - * / and parentheses
// only; anything else is rejected) and answers with the result.
export function calculator(state,event) {
  if (event===undefined) return {state:null,title:'等你出题',rows:[],note:'请说一道四则运算',reply:'请告诉我算式'};
  if (!exact(event,'expression') || typeof event.expression!=='string' || event.expression.length>80) throw Error('expression');
  const src=event.expression.replace(/\s+/g,'');
  if (!src || !/^[\d.+\-*/()]+$/.test(src)) throw Error('expression');
  let i=0;
  const peek=()=>src[i], take=c=>{ if(peek()!==c) throw Error('syntax'); i++; };
  function expr(){ let v=term(); while(peek()==='+'||peek()==='-'){ const op=src[i++]; const r=term(); v=op==='+'?v+r:v-r; } return v; }
  function term(){ let v=factor(); while(peek()==='*'||peek()==='/'){ const op=src[i++]; const r=factor(); if(op==='/'){ if(r===0) throw Error('divide by zero'); v/=r; } else v*=r; } return v; }
  function factor(){ let sign=1; while(peek()==='+'||peek()==='-'){ if(src[i]==='-')sign=-sign; i++; } let v;
    if(peek()==='('){ take('('); v=expr(); take(')'); }
    else { const m=/^\d+(\.\d+)?/.exec(src.slice(i)); if(!m) throw Error('number'); i+=m[0].length; v=Number(m[0]); }
    return sign*v; }
  const value=expr()*1; if(i!==src.length || !Number.isFinite(value)) throw Error('syntax');
  const text=Number.isInteger(value)?String(value):String(Number(value.toPrecision(10)));
  return {state:event,title:text,rows:[['算式',event.expression,''],['结果',text,'seen']],note:event.expression+' = '+text,
    reply:'计算结果：'+text+'。'};
}

// get_current_time answers with this computer's local date and time (the Mac tool's contract).
export function get_current_time(state,event,now=new Date()) {
  if (event!==undefined && !exact(event,'')) throw Error('no arguments');
  const pad=n=>String(n).padStart(2,'0');
  const week='日一二三四五六'[now.getDay()];
  const text=`${now.getFullYear()}年${now.getMonth()+1}月${now.getDate()}日 星期${week} ${pad(now.getHours())}:${pad(now.getMinutes())}`;
  return {state:null,title:text,rows:[['本地时间',text,'seen']],note:text,reply:'现在是 '+text+'。'};
}

export const scenes={pack:packing,speed,calculator,get_current_time};
