export function assertCreated(event) {
  const c=event.session_config;
  if (event.type!=='session.created' || event.mode!=='full_duplex' ||
      event.model_family!=='o5' || c?.input_mode!=='omni' || c.generate_audio!==true)
    throw Error('Expected O5 full_duplex, input_mode=omni, generate_audio=true');
}

export async function handshake(work,manifest) {
  const url='ws://127.0.0.1:8066/v1/realtime?mode=omni';
  const socket=new WebSocket(url);
  const started=performance.now();
  return new Promise((resolve,reject)=>{
    let ready=false, sent=false;
    const finish=(err)=>{
      clearTimeout(timer);
      socket.close();
      if(err) reject(err);
      else resolve({model_family:'o5',mode:'full_duplex',input_mode:'omni',generate_audio:true,
        handshake_ms:Math.round(performance.now()-started),media_sent:false});
    };
    const timer=setTimeout(()=>finish(Error('O5 handshake timeout')),300000);
    socket.onerror=()=>finish(Error('Gateway connection failed'));
    socket.onclose=()=>{if(!ready)finish(Error('Closed before session.created'));};
    socket.onmessage=({data})=>{
      try {
        const ev=JSON.parse(data);
        if(ev.type==='session.queue_done' && !sent) {
          sent=true;
          socket.send(JSON.stringify({type:'session.init',payload:{
            mode:'full_duplex',fc_duplex:true,input_mode:'omni',generate_audio:true,use_tts:true,
            config:{max_spoken_tokens:64},system:{
              segments:[{kind:'text',text:work.prompt}],
              tools:[{type:'function',function:{name:manifest.name,description:manifest.description,
                parameters:manifest.paramsSchema}}]
            }
          }}));
        } else if (ev.type==='session.created' && sent) {
          assertCreated(ev); ready=true;
          socket.send(JSON.stringify({type:'session.close'}));
          finish();
        } else if (ev.type==='session.closed' || ev.type==='error') finish(Error('Server rejected test session'));
      } catch(err) {finish(err);}
    };
  });
}
