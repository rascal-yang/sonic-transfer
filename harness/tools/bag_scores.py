import json,sys
from pathlib import Path
import numpy as np
for p in sys.argv[1:]:
    for case in sorted(Path(p).glob('cases/bag_*')):
        print(case.name)
        for f in sorted(case.glob('try*/result.json')):
            d=json.loads(f.read_text())
            if d['status']!='complete':
                print(f.parent.name,d['status'],d['frames'])
                continue
            if f.parent.name!='try00' and not d['held_frames']:continue
            a=d['grip_review']
            print(f.parent.name,'hold',d['held_frames'],a.get('last_opposed'),'grip',round(d['metrics']['grip_peak']),d.get('grip_peak_tick'),'joint/path',*[round(d['deformation'][k]['p95'],3) for k in ['joints_rad','path_m']],*[str(v['tick'])+'/'+v['pairs'][0][0]+'/'+v['pairs'][0][1]+'/'+str(round(v['N'])) for v in d['peak_impacts'].values()],'bin',d.get('above_bin'),d['physical'])
