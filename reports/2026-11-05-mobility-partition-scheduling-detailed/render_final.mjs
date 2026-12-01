import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '/root/projects/master-thesis/.tools/artifact-authoring/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root='/root/projects/master-thesis/reports/2026-11-05-mobility-partition-scheduling-detailed';
const p=await PresentationFile.importPptx(await FileBlob.load(root+'/exports/考虑节点移动性的任务分割与并行调度_建模与算法详解版.pptx'));
await fs.mkdir(root+'/qa/final-slides',{recursive:true});
for(let i=0;i<p.slides.items.length;i++) {const png=await p.export({slide:p.slides.items[i],format:'png',scale:1.5});await fs.writeFile(root+'/qa/final-slides/slide-'+String(i+1).padStart(2,'0')+'.png',new Uint8Array(await png.arrayBuffer()));}
console.log('Final PPTX imported and rendered:',p.slides.items.length);
