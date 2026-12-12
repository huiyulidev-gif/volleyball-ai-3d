"""Walk down the court with the ball model; use the same gains as the 1A controller."""
import os
os.environ["JAX_PLATFORMS"]="cpu"
import jax
import jax.numpy as jp
import mujoco as mj
import numpy as np
from eval_locomotion import CHECKPOINT, ROOT, LocomotionTask, inference

def test():
    task=LocomotionTask()
    m=mj.MjModel.from_xml_path(str(ROOT/"assets/humanoid_volley_ball.xml"))
    m.actuator_biasprm[task.ankles,2] *= task.ankle_scale
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0)
    d.qpos[0]=-8
    d.qpos[30:33]=[5,0,2]
    mj.mj_forward(m,d)
    key=jax.random.key(10)
    info=task.reset_info(key)
    feet=[m.geom(f"{side}_sole_{i}").id for side in "lr" for i in range(4)]
    pelvis=m.body("pelvis_body").id
    actor=inference(CHECKPOINT)

    @jax.jit
    def act(q,v,rot,info):
        local=rot.T@v[:3]
        phase=info["phase"]
        obs=jp.concatenate((local,.25*v[3:6],-rot[2],q[7:30]-task.rest,
                            .08*v[6:29],info["previous"],info["command"],
                            jp.stack((jp.sin(phase),jp.cos(phase)))))
        action=task.smooth_action(actor(obs,key)[0],info["previous"])
        return task.controls(action,info),action

    low=0.
    for step in range(250):
        speed=min(1.,step/40.)
        info["command"]=jp.array([speed,0.,0.])
        ctrl,action=act(d.qpos,d.qvel,d.xmat[pelvis].reshape(3,3),info)
        d.ctrl[:]=ctrl
        info["previous"]=action
        info["phase"]=(info["phase"]+2*np.pi*.02*1.8*(speed>.15))%(2*np.pi)
        for _ in range(4):
            mj.mj_step(m,d)
            low=min(low,float(d.geom_xpos[feet,2].min()-.025))
            assert d.qpos[2]>.55
    print("walked_m",d.qpos[0]+8,"lowest_m",low)
    assert low>=-.015 and d.qpos[0]+8>3


if __name__=="__main__":
    test()
