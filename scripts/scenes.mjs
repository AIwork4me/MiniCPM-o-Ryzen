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
export const scenes={pack:packing,speed};
