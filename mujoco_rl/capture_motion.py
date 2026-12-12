import importlib, json, sys
from pathlib import Path
import numpy as np
import mujoco

step = mujoco.mj_step
def record(m,d,*args,**kwargs):
    step(m,d,*args,**kwargs)
    if round(d.time*200)%4:
        return
    parts=[]
    for i in range(m.ngeom):
        if m.geom_type[i] not in (2,3):
            continue
        p=d.geom_xpos[i]
        a=d.geom_xmat[i].reshape(3,3)[:,2]*m.geom_size[i,1] if m.geom_type[i]==3 else np.zeros(3)
        name=m.body(m.geom_bodyid[i]).name
        color=3 if 'ball' in name else 1 if name.startswith('l_') else 2 if name.startswith('r_') else 0
        parts.append([*(p-a),*(p+a),m.geom_size[i,0],color])
    frames.append(np.round(parts,4).tolist())

if __name__=='__main__':
    clips=[]
    for i,skill in enumerate(['locomotion','jump','receive','serve']):
        frames=[]
        module=importlib.import_module('eval_'+skill)
        checkpoint=Path('checkpoints')/(['stage1a','stage1b','stage2a','stage2b'][i]+'_'+skill+'.pkl')
        mujoco.mj_step=record
        try:
            if i==0:
                module.evaluate_cpu(checkpoint,module.TEST_SEED,1,navigate=True)
            else:
                print(module.evaluate_cpu(checkpoint,episodes=1))
        finally:
            mujoco.mj_step=step
        print(skill,len(frames),frames[0][-1])
        clips.append(frames)
        Path('motion_data.js').write_text('const clips='+json.dumps(clips,separators=(',',':'))+';')
