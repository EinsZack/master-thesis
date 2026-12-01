from pathlib import Path
import urllib.request, urllib.parse, json, re, hashlib, concurrent.futures
p=Path('/root/projects/master-thesis/plan/drafts/20261014')
sources=[
('eagle2024-pmlr','https://proceedings.mlr.press/v235/li24bt.html'),
('medusa2024-pmlr','https://proceedings.mlr.press/v235/cai24b.html'),
('dssd2025','https://arxiv.org/abs/2507.12000'),
('goodspeed2026','https://arxiv.org/abs/2512.09963'),
('timor2025-arxiv','https://arxiv.org/abs/2405.14105')
]

def fetch(s):
 key,url=s
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=35) as f:data=f.read();status=f.status
  ext='.pdf' if url.endswith('.pdf') else '.json' if 'format=json' in url or 'crossref.org' in url else '.html'
  (p/'literature-sources'/(key+ext)).write_bytes(data)
  return {'key':key,'url':url,'status':status,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
 except Exception as e:return {'key':key,'url':url,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:r=list(ex.map(fetch,sources))
(p/'literature-supplement2-retrieval.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
for m in r:print(m)
