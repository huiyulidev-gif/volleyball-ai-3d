"""CPU-only native smoke and open-loop contact regression. No policy loading."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import numpy as np
from run_all_skills_cloud import STAGES, LEGACY, environment
from motions.motion_lib import LIMITS, KEYS, reference, walk_omni


def check():
    phase = np.linspace(0.,1.,61)
    for name in ("walk_omni",*KEYS):
        angles = np.asarray(reference(name,phase))
        assert angles.shape==(61,23) and np.isfinite(angles).all()
        assert (angles>=LIMITS[:,0]).all() and (angles<=LIMITS[:,1]).all()
    for x,y in ((0.,0.),(-1.,0.),(0.,-1.),(1.,1.),(0.,1.)):
        assert np.isfinite(walk_omni(phase,x,y)).all()
    for skill,_ in STAGES.values():
        if skill in LEGACY:
            continue
        env = environment(skill,cpu=True)
        strike = skill in ("spike","jump_serve")
        spawns = set()
        for seed in range(20):
            state = env.reset(jax.random.key(seed))
            x = round(float(state.data.qpos[0]),1)
            if x in spawns:
                continue
            spawns.add(x)
            contact = None
            for i in range(50 if strike else 10):
                state = env.step(state,np.zeros(23,np.float32))
                d = state.data
                assert state.obs.shape==(env.observation_size,)
                assert not state.metrics["nonfinite"]
                assert np.isfinite(np.r_[d.qpos,d.qvel,d.ctrl,d.actuator_force,state.obs,state.reward]).all()
                if strike and state.info["contact"]:
                    contact = round(d.time,3)
                    break
            print(skill,x,i+1,"ticks, right palm contact (s)",contact,flush=True)
            if strike:
                assert contact is not None
            if skill!="spike" or len(spawns)==2:
                break
        if skill=="spike":
            assert spawns=={-1.8,-3.2}


if __name__=="__main__":
    check()
