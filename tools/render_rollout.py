"""Render one archived episode from its commands, without loading a model.

Run from the project root after activating the LIBERO environment and sourcing
data_pipeline/env.sh. Set MUJOCO_GL and PYOPENGL_PLATFORM to osmesa for CPU replay.
Example: python -m tools.render_rollout milk /tmp/rollouts
"""

import argparse
import json
import random
import subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import imageio_ffmpeg
from data_pipeline.simulation import sim,protocol
from data_pipeline.build import setup_replay
from data_pipeline.camera import fingerprint
from eval.evaluate import placement_body,position
def export(r,out,slug):
    random.seed(r['seed']); np.random.seed(r['seed'])
    assert r['success'] and r['fps']==20
    q=sim.LiberoSim(r['task'],profile='libero',embodiment='panda',camera_config='native',camera_view='native')
    k=r['initial']; yaw=r['yaw']
    w=480
    def frame():
        return np.concatenate([q.rs.sim.render(width=w,height=w,camera_name=c)[::-1] for c in ('agentview','robot0_eye_in_hand')],axis=1)
    try:
        q.rs.ignore_done=False
        with patch.object(protocol,'init_index',return_value=k): q.reset(0)
        q.actions=[]
        assert fingerprint(q)==r['init']
        setup_replay(q,dict(mode='fixed',yaw=yaw) if yaw else 'native',np.array(r['gain']))
        cam=q.cam_ids['agentview']
        np.testing.assert_allclose(np.r_[q.data.cam_xpos[cam],q.data.cam_xmat[cam]],r['pose'],atol=1e-7)
        if r['trigger'] is not None:obj=placement_body(q)
        frames=[frame()]
        for tr in r['trace']:
            assert tr['start']==q.steps
            if r['trigger'] is not None:
                if q.steps==r['trigger']:peak=float(position(q,obj)[2])
                if q.steps==r['trigger']+20:
                    delta=100*(peak-position(q,obj)[2])
                    assert delta>=4 and abs(delta-r['drop_cm'])<0.001
            for _ in range(tr['end']-tr['start']):
                q.step(tr['cmd'])
                frames.append(frame())
        assert q.steps==r['steps'] and q.success and q.env.check_success() and len(frames)==q.steps+1
    finally:q.close()
    path=out/(slug+'.mp4')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-s',f'{2*w}x{w}','-pix_fmt','rgb24','-framerate','20','-i','pipe:0','-an','-vcodec','libx264','-threads','2','-pix_fmt','yuv420p','-preset','fast','-g','20','-crf','17','-movflags','+faststart','-y',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for x in frames:p.stdin.write(x.tobytes())
        p.stdin.close();assert p.wait()==0
    idx=(r['trigger']-2 if r['trigger'] else round(r['steps']*.54))
    Image.fromarray(frames[idx]).save(out/(slug+'.jpg'),quality=94)
    print('Verified',slug,len(frames),path)


if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('scene',choices=['milk','drawer','bowl','bottle','stove','basket'])
    pa.add_argument('out',type=Path)
    args=pa.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    media=Path(__file__).resolve().parents[1]/'docs/media'
    if args.out.resolve()==media:
        pa.error('Choose a new directory for the replay.')
    episode=json.loads((media/(args.scene+'.json')).read_text())
    export(episode,args.out,args.scene)
