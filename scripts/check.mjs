import { readWork } from './board.mjs';
import { scenes } from './scenes.mjs';
const {work,manifest}=readWork(process.argv[2]);
const reduce=scenes[work.tool];
let view=reduce();
for(const e of work.demo) view=reduce(view.state,e);
console.log('Rehearsal configuration OK:',manifest.name);
