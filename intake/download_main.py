from sample import root,fetch,cf,json
from pathlib import Path
if __name__=="__main__":
 key='HumanoidLab_HumanoidDojo'
 files=[s["rfilename"] for s in json.loads((root/(key+".json")).read_text())['siblings'] if s["rfilename"].startswith('Humanoid-Main ') and '/50hz/' in s["rfilename"]]
 print(len(files),flush=True)
 with cf.ThreadPoolExecutor(7) as p:
  for name in files:
   if Path(name).name in ['tasks.jsonl','info.json','episode_000000.parquet','episodes.jsonl']:
    p.submit(fetch,key,name,'dojo/'+name.split('/')[2])
