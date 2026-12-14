from pathlib import Path
import json,urllib.request as u,urllib.parse as up,concurrent.futures as cf
root=Path(__file__).resolve().parent
def fetch(meta,f,d):
 j=json.loads((root/(meta+'.json')).read_text())
 url="https://huggingface.co/datasets/"+j['id']+'/resolve/'+j['sha']+'/'+up.quote(f)
 out=root/d/Path(f).name;out.parent.mkdir(exist_ok=True,parents=True)
 if out.exists():return
 try:
  data=u.urlopen(url,timeout=40).read(64*1024**2)
  if f.endswith('parquet'):assert data[:4]==data[-4:]==b'PAR1'
  if f.endswith('json'):json.loads(data)
  out.write_bytes(data);print(d,f,len(data),flush=True)
 except Exception as e:print(f,str(e),flush=True)
if __name__=='__main__':
 dojo='HumanoidLab_HumanoidDojo'
 with cf.ThreadPoolExecutor(7) as p:
  for repo in [dojo,dojo+'-Scenes','G1_Dex3_Trash_LocoManipulation','HIW-500','PhysicalAI-Robotics-Locomanipulation-GRAIL']:p.submit(fetch,repo,'README.md',repo)
  p.submit(fetch,dojo+'-Scenes','scenes/v1.0/scene-bundles.json',dojo+'-Scenes')
  names=[a['rfilename'].split('meta/info.json')[0] for a in json.load(open(dojo+'.json'))['siblings'] if 'Main ' in a['rfilename'] and '50hz/meta/info.json' in a['rfilename']]
  print(names)
  for path in names[::10]+[names[1],names[2]]:
   for f in ['meta/info.json','meta/tasks.jsonl','data/chunk-000/episode_000000.parquet']:p.submit(fetch,dojo,path+f,'dojo/'+path.split('/')[-3])
  for f in ['meta/info.json','meta/tasks.jsonl','data/chunk-000/episode_000000.parquet']:p.submit(fetch,'G1_Dex3_Trash_LocoManipulation',f,'trash')
  p.submit(fetch,'HIW-500','Clean-Up-The-Room/episode_2026-02-25_10-16-03/episode_0001/info.json','HIW-500')
