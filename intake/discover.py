import urllib.request as u,json,concurrent.futures as cf
from pathlib import Path
def get(k):
 try:
  url='https://huggingface.co/api/datasets/'+k if '/' in k else 'https://huggingface.co/api/datasets?search='+k
  j=json.load(u.urlopen(url,timeout=15));print(k,([x['id'] for x in j][:25] if type(j)==list else [j.get('sha'),len(j['siblings']),[a['rfilename'] for a in j['siblings'][:9]]]),flush=True)
  Path(k.replace("/","_")+'.json').write_text(json.dumps(j))
 except Exception as e:print(k,e)
with cf.ThreadPoolExecutor(4) as p:list(p.map(get,['HumanoidLab/HumanoidDojo','HumanoidLab/HumanoidDojo-Scenes']))
