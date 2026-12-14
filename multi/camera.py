"""HUMANO head frame; no additional physics advancement. Validate the decoded stream."""
import time,subprocess,json
import mujoco as mj
import numpy as np
from transforms3d.quaternions import mat2quat,qmult
from sonic_transfer.common import require,sha,now
from sonic_transfer.source import model
from pathlib import Path

def video(scene,states,out):
 t=time.monotonic();start=now()
 m=model(scene);d=mj.MjData(m)
 m.vis.global_.offwidth=640;m.vis.global_.offheight=360;m.vis.quality.offsamples=1
 m.vis.map.znear=.025/m.stat.extent;m.vis.map.zfar=14/m.stat.extent
 m.vis.global_.fovy=np.rad2deg(2*np.arctan(np.tan(np.deg2rad(55))*360/640))
 m.vis.headlight.ambient[:]=.48;m.vis.headlight.diffuse[:]=.62
 # Calibration in HUMANO/src/humano/engines/mujoco.py:_head_camera_mujoco_pose.
 from transforms3d.quaternions import quat2mat
 offset=np.array([.05366004+.0039635,.01752999,.4738702-.044],dtype=np.float32)
 orient=quat2mat(np.array([.91496,0.,.40355,0.],np.float32))
 torso=m.body('torso_link').id
 cmd=['ffmpeg','-loglevel','error','-nostdin','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','50','-i','-','-an','-c:v','libx264','-threads','3','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
 opt=mj.MjvOption()
 if m.nq in [51,50] or m.nq>=80 or m.nq==62:opt.geomgroup[3]=0
 if m.nq==51:opt.geomgroup[3]=1
 with mj.Renderer(m,height=360,width=640,max_geom=max(m.ngeom+300,1000)) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as pipe:
  spread=[];motion=[];last=None
  try:
   for q in states:
    d.qpos[:]=q;mj.mj_kinematics(m,d);mj.mj_camlight(m,d)
    # Update geometry without stepping dynamics or modifying the archived scene.
    mj.mj_fwdPosition(m,d)
    renderer.update_scene(d,scene_option=opt)
    a=d.xmat[torso].reshape(3,3)
    for cam in renderer.scene.camera:
     cam.pos[:]=d.xpos[torso]+a@offset
     cam.forward[:]=a@orient[:,0];cam.up[:]=a@orient[:,2]
    rgb=renderer.render()
    thumb=rgb[::12,::12].astype(float)
    spread.append(thumb.std())
    if last is not None:motion.append(abs(thumb-last).mean())
    last=thumb
    require(rgb.shape==(360,640,3) and spread[-1]>1,'Empty image')
    pipe.stdin.write(rgb.tobytes())
  finally:pipe.stdin.close()
  require(pipe.wait()==0 and (len(states)==2 or max(motion)>.05),'video encoding/static')
 stats=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate,duration,codec_name','-of','json',str(out)]))['streams'][0]
 require(int(stats['nb_read_frames'])==len(states) and stats['avg_frame_rate']=='50/1' and (stats['width'],stats['height'])==(640,360),'Video mismatch')
 return dict(**stats,path=str(out),bytes=out.stat().st_size,sha256=sha(out),start=start,end=now(),render_s=time.monotonic()-t,min_std=min(spread),peak_change=max(motion))
if __name__=='__main__':
 import os
 for k in ['539','215','almi']:
  p=Path(os.environ['D'])/'cases'/k
  print(video(p,[np.load(p/'input.npz')['initial']]*2,Path('/tmp/test_cam_'+k+'.mp4')))
