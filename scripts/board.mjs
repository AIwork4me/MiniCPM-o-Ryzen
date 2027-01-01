import http from 'node:http';
import fs from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { scenes } from './scenes.mjs';

export const root = fileURLToPath(new URL('../',import.meta.url));
export function readWork(id) {
  if (!/^[0-9]{3}-[a-z][a-z0-9-]*$/.test(id)) throw Error('Use an ID such as 001-backpack');
  const work=JSON.parse(fs.readFileSync(join(root,'works',id,'brief.json'),'utf8'));
  if (!Object.hasOwn(scenes, work.tool)) throw Error('Implement the work adapter first.');
  const manifest=JSON.parse(fs.readFileSync(join(root,'tools',work.tool,'manifest.json'),'utf8'));
  return {work,manifest};
}
export function board(id,token,record) {
  const {work,manifest}=readWork(id);
  const reduce=scenes[work.tool];
  let view=reduce(), seq=0, step=0;
  const rehearsal=!token;
  const html=fs.readFileSync(join(root,'web','board.html'));
  const server=http.createServer(async(req,res)=>{
    const port=server.address().port;
    const host='127.0.0.1:'+port;
    const send=(status,body={})=>{
      res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'});
      res.end(JSON.stringify(body));
    };
    if (req.headers.host!==host || (req.headers.origin && req.headers.origin!=='http://'+host)) return send(403);
    const card=id==='002-speed' && req.url==='/speed';
    if (req.method==='GET' && (req.url==='/' || card)) {
      res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"});
      return res.end(card ? fs.readFileSync(join(root,'web','speed.html')) : html);
    }
    if (req.method==='GET' && req.url==='/state')
      return send(200,{...view,id,work:work.title,seq,rehearsal,step,total:work.demo.length});
    if (req.method!=='POST' || req.headers['content-type']!=='application/json') return send(404);
    try {
      let event;
      if (rehearsal && req.url==='/next') {
        if (step===work.demo.length) {step=0;seq=0;view=reduce();return send(200);}
        event=work.demo[step++];
      } else if (!rehearsal && req.url==='/call') {
        if (req.headers.authorization!=='Bearer '+token) return send(403);
        let raw='';
        for await(const buf of req) {raw+=buf; if (raw.length>2048) return send(413);}
        const call=JSON.parse(raw);
        if(call.tool!==manifest.name) return send(400);
        event=call.data;
      } else return send(404);
      if(!event) return send(400);
      const next=reduce(view.state,event);
      if(!rehearsal) record({seq:seq+1,t_ms:Math.round(performance.now()),tool:manifest.name,event});
      view=next; seq++;
      send(200,{reply:view.reply});
    } catch {send(400);}
  });
  return server;
}
if (process.argv[1]===fileURLToPath(import.meta.url)) {
  board(process.argv[2],null).listen(8765,'127.0.0.1',()=>console.log('Rehearsal only · http://127.0.0.1:8765'));
}
