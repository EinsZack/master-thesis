from pathlib import Path
import json,pypdfium2 as pdfium,gzip
from PIL import Image,ImageChops
r=Path(__file__).resolve().parent.parent
ids=list(json.loads((r/'assets/equations.json').read_text()))
pdf=pdfium.PdfDocument(str(r/'build/equations.pdf'))
assert len(pdf)==len(ids),(len(pdf),len(ids))
meta={}
for i,k in enumerate(ids):
 p=pdf[i]; im=p.render(scale=3).to_pil().convert('RGB'); diff=ImageChops.difference(im,Image.new('RGB',im.size,'white')); bb=diff.getbbox(); im=im.crop((max(0,bb[0]-8),max(0,bb[1]-8),min(im.width,bb[2]+8),min(im.height,bb[3]+8))); im.save(r/f'assets/eq-{k}.png');meta[k]={'width':im.width,'height':im.height}
(r/'assets/equations-meta.json').write_text(json.dumps(meta,indent=2))
# Derive timeline directly from retained resource segments, no simulation rerun.
source=Path('/root/projects/mfed/code/runs/analysis/20261013T075553-691a5f60/events/e6173cc6d24ffc11f479ce4b.jsonl.gz')
result=[]
with gzip.open(source,'rt') as f:
 for line in f:
  o=json.loads(line)
  if o['candidate_index'] not in (1,3):continue
  segments=[]
  for x in o['segments']:
   matching=next((a for a in reversed(segments) if a['task']==x['task'] and a['resource']==x['resource'] and abs(a['end_s']-x['start_s'])<1e-8),None)
   if matching:matching['end_s']=x['end_s'];matching['work']+=x['work']
   else:segments.append(dict(x))
  result.append({'candidate_index':o['candidate_index'],'result':o['result'],'events':o['events'],'segments':segments})
(r/'assets/case-timeline.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('rendered',len(ids),'equations; extracted',len(result),'candidate timelines')
