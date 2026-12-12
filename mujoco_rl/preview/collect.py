import sys, os, json, time, hashlib, importlib
from pathlib import Path
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
assert os.environ['JAX_PLATFORMS']=='cpu' and not os.environ.get('CUDA_VISIBLE_DEVICES')
old=json.loads((base.parent/'motion_data.js').read_text().split('=',1)[1].rstrip(';\n '))
step=mj.mj_step
reset=mj.mj_resetDataKeyframe

def begin(*args):
    if not trials or trials[-1]: trials.append([])
    reset(*args)

def record(m,d):
    step(m,d)
    if round(d.time*200)%4: return
    flags=set()
    for c in d.contact:
        if c.dist>0: continue
        names={m.body(m.geom_bodyid[i]).name for i in c.geom}
        if 'world' in names:
            flags.update(s for s in ('l','r') if s+'_foot_body' in names)
        elif 'ball_body' in names and 'net_body' not in names: flags.add('b')
    parts=[]
    for i in range(m.ngeom):
        if m.geom_type[i] not in (2,3): continue
        p=d.geom_xpos[i]
        a=d.geom_xmat[i].reshape(3,3)[:,2]*m.geom_size[i,1] if m.geom_type[i]==3 else np.zeros(3)
        name=m.body(m.geom_bodyid[i]).name
        color=3 if 'ball' in name else 1 if name.startswith('l_') else 2 if name.startswith('r_') else 0
        parts.append([*(p-a),*(p+a),m.geom_size[i,0],color])
    frame=np.round(parts,4).tolist()
    n=len(trials[-1])
    if len(trials)==1 and n<len(old[k]) and old[k][n]==frame: frame=old[k][n]
    trials[-1].append([frame,round(float(np.linalg.norm(d.qvel[:2])),3),round(float(d.qpos[2]),3),''.join(sorted(flags))])

def command(d,target):
    t=d.time
    if len(trials)==1: return original(d,target)
    goal=[.65,0.,0.] if t<2 else [1.9,0.,0.] if t<5 else [1.,0.,1.2 if len(trials)==2 else -1.2] if t<8 else [0.,0.,0.]
    return np.array(goal,dtype=np.float32)

out=[]
for k,name in enumerate(['stage1a_locomotion','stage1b_jump','stage2a_receive','stage2b_serve']):
    src=base.parent/'checkpoints'/(name+'.pkl')
    stat=src.stat()
    assert time.time()-stat.st_mtime>10
    data=src.read_bytes()
    time.sleep(.5)
    assert stat==src.stat() and data==src.read_bytes()
    digest=hashlib.sha256(data).hexdigest()[:10]
    dst=base/(name+'_'+digest+'.pkl')
    if not dst.exists():
        dst.write_bytes(data)
        dst.chmod(0o444)
    assert dst.read_bytes()==data
    mod=importlib.import_module('eval_'+name.split('_')[1])
    trials=[]
    mj.mj_step=record
    mj.mj_resetDataKeyframe=begin
    try:
        if not k:
            original=mod.navigation_command
            mod.navigation_command=command
            mod.evaluate_cpu(dst,mod.TEST_SEED,3,navigate=True)
        else: print(mod.evaluate_cpu(dst,episodes=3))
    finally:
        mj.mj_step=step
        mj.mj_resetDataKeyframe=reset
    print(name,digest,list(map(len,trials)))
    assert len(trials)==3 and all(trials)
    out.append([src.name,digest,trials])
    (base/'clips.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
