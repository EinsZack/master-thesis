from pathlib import Path
import urllib.request, urllib.parse, json, re, hashlib, concurrent.futures
p=Path('/root/projects/master-thesis/plan/drafts/20261014')
sources=[
('vepakomma2018','https://arxiv.org/abs/1812.00564'),
('pmlr235','https://proceedings.mlr.press/v235/'),
('timor2025-iclr','https://proceedings.iclr.cc/paper_files/paper/2025/file/b36554b97da741b1c48c9de05c73993e-Paper-Conference.pdf'),
('goodspeed-crossref','https://api.crossref.org/works?rows=3&query.title='+urllib.parse.quote('GoodSpeed Optimizing Fair Goodput with Adaptive Speculative Decoding in Distributed Edge Inference')),
('dssd-dblp','https://dblp.org/search/publ/api?format=json&q='+urllib.parse.quote('DSSD Efficient Edge-Device LLM Deployment Collaborative Inference')),
('goodspeed-dblp','https://dblp.org/search/publ/api?format=json&q='+urllib.parse.quote('GoodSpeed')),
('dssd-arxiv','https://arxiv.org/search/?query=DSSD&searchtype=title&abstracts=show&order=-announced_date_first&size=50'),
('goodspeed-arxiv','https://arxiv.org/search/?query=GoodSpeed&searchtype=title&abstracts=show&order=-announced_date_first&size=50'),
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
(p/'literature-supplement-retrieval.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
for m in r:print(m)
