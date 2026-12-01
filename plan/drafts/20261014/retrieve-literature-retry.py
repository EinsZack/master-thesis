from pathlib import Path
import urllib.request, urllib.parse, json, time, concurrent.futures, hashlib, re
root=Path('/root/projects/master-thesis/plan/drafts/20261014')
raw=root/'literature-sources';raw.mkdir(exist_ok=True)
seeds=[
('shi2016','doi','10.1109/JIOT.2016.2579198'),
('mao2017','doi','10.1109/COMST.2017.2745201'),
('satyanarayanan2017','doi','10.1109/MC.2017.9'),
('gupta2018','doi','10.1016/j.jnca.2018.05.003'),
('thapa2022','doi','10.1609/aaai.v36i8.20825'),
('kairouz2021','doi','10.1561/2200000083'),
('li2020survey','doi','10.1109/MSP.2020.2975749'),
('chen2016offloading','doi','10.1109/TNET.2015.2487344'),
('mao2016offloading','doi','10.1109/JSAC.2016.2611964'),
('teerapittayanon2017','doi','10.1109/ICDCS.2017.226'),
('kang2017','doi','10.1145/3037697.3037698'),
('nishio2019','doi','10.1109/ICC.2019.8761315'),
('mirjalili2014','doi','10.1016/j.advengsoft.2013.12.007'),
('zhou2019','query','Edge Intelligence Paving the Last Mile of Artificial Intelligence with Edge Computing'),
('deepthings2018','query','DeepThings Distributed Adaptive Deep Learning Inference on Resource-Constrained IoT Edge Clusters'),
('coedge2021','query','CoEdge Cooperative DNN Inference With Adaptive Workload Partitioning Over Heterogeneous Edge Devices'),
('miao2024','query','SpecInfer Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification'),
('chen2024sequoia','query','Sequoia Scalable Robust and Hardware-aware Speculative Decoding'),
('ouyang2018','doi','10.1109/JSAC.2018.2869954'),
('lecun1998','doi','10.1109/5.726791'),
('krizhevsky2012','url','https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks'),
('mcmahan2017','url','https://proceedings.mlr.press/v54/mcmahan17a.html'),
('karimireddy2020','url','https://proceedings.mlr.press/v119/karimireddy20a.html'),
('leviathan2023','url','https://proceedings.mlr.press/v202/leviathan23a.html'),
('li2020fedprox','url','https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html'),
('schulman2017','url','https://arxiv.org/abs/1707.06347'),
('chen2023','url','https://arxiv.org/abs/2302.01318'),
('cai2024','url','https://arxiv.org/abs/2401.10774'),
('li2024','url','https://arxiv.org/abs/2401.15077'),
('li2024eagle2','url','https://aclanthology.org/2024.emnlp-main.422/'),
('qwen2024','url','https://arxiv.org/abs/2412.15115'),
('cobbe2021','url','https://arxiv.org/abs/2110.14168'),
('chen2021code','url','https://arxiv.org/abs/2107.03374'),
('timor2025','query','Distributed Speculative Inference of Large Language Models is Provably Faster'),
('zheng2009','query','Mining Interesting Locations and Travel Sequences From GPS Trajectories'),
('zheng2010geolife','url','https://www.microsoft.com/en-us/research/publication/geolife-building-social-networks-using-human-location-history/'),
('he2016','doi','10.1109/CVPR.2016.90'),
('vaswani2017','url','https://papers.nips.cc/paper/7181-attention-is-all-you-need'),
('abadi2016','url','https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi'),
('cnki-zhou2021','url','https://cdmd.cnki.com.cn/Article/CDMD-10486-1021659291.htm'),
('cnki-shu2021','url','https://cdmd.cnki.com.cn/Article/CDMD-10614-1021744218.htm'),
('cnki-liang2024','url','https://cdmd.cnki.com.cn/Article/CDMD-11414-1025307367.htm'),
('cnki-zhang2024','url','https://cdmd.cnki.com.cn/Article/CDMD-10335-1026281103.htm'),
('cnki-jiang2021','url','https://cdmd.cnki.com.cn/Article/CDMD-10614-1021746055.htm'),
('cnki-wang2021','url','https://cdmd.cnki.com.cn/Article/CDMD-10213-1021900353.htm')
]
def fetch(s):
 key,kind,value=s
 url=('https://api.crossref.org/works/'+urllib.parse.quote(value,safe='/')) if kind=='doi' else ('https://api.crossref.org/works?rows=3&query.title='+urllib.parse.quote(value)) if kind=='query' else value
 ext='.json' if kind in ('doi','query') else '.html'
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 LiteratureMetadataResearch/1.0'})
  with urllib.request.urlopen(req,timeout=35) as f:data=f.read();status=f.status;encoding=f.headers.get_content_charset()
  (raw/(key+ext)).write_bytes(data)
  result=dict(key=key,kind=kind,seed=value,url=url,status=status,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),encoding=encoding)
  if kind in ('doi','query'):
   body=json.loads(data)['message']
   items=body['items'] if kind=='query' else [body]
   result['candidates']=[{k:m.get(k) for k in ['title','DOI','author','published','issued','container-title','volume','issue','page','type','URL','resource','abstract']} for m in items]
  else:
   text=data.decode(encoding or 'utf-8',errors='replace')
   result['page_title']=re.findall(r'<title[^>]*>(.*?)</title>',text,re.S|re.I)[:1]
   result['citation_meta']=re.findall(r'<meta\s+[^>]*name=["\'](citation_[^"\']+)["\'][^>]*content=["\']([^"\']+)["\']',text,re.I)
  print(json.dumps({k:result[k] for k in ['key','status','bytes']},ensure_ascii=False),flush=True)
  return result
 except Exception as e:
  print(key,type(e).__name__,str(e)[:100],flush=True)
  return dict(key=key,kind=kind,seed=value,url=url,error=str(e))
old=json.loads((root/'literature-retrieval.json').read_text())
seeds=[(m['key'],m['kind'],m['seed']) for m in old if 'error' in m and m['key']!='zheng2010geolife']
results=[]
for seed in seeds:
 results.append(fetch(seed));time.sleep(2)
lookup={m['key']:m for m in results}
updated=[lookup.get(m['key'],m) for m in old]
(root/'literature-retrieval.json').write_text(json.dumps(updated,ensure_ascii=False,indent=2),encoding='utf-8')
