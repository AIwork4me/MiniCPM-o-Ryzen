// CPM-o Desktop starts a fresh process for each approved node tool.
import { readFileSync } from 'node:fs';
const tool = JSON.parse(readFileSync(new URL('./manifest.json',import.meta.url))).name;
const token = process.env.RYZEN_STUDIO_TOKEN;
try {
  if (!token) throw Error();
  const data = JSON.parse(readFileSync(0,'utf8'));
  const r = await fetch('http://127.0.0.1:8765/call', {
    method:'POST', redirect:'error', signal:AbortSignal.timeout(3000),
    headers:{'content-type':'application/json','authorization':'Bearer '+token},
    body:JSON.stringify({tool,data})
  });
  if (!r.ok) throw Error();
  process.stdout.write((await r.json()).reply);
} catch {
  process.stderr.write('工具未更新。请核对演示台、作品和输入。');
  process.exitCode = 1;
}
