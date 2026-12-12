"""Native evaluation plus every-substep sole and trunk diagnostics."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import json
import numpy as np
import eval_locomotion as ev
from pathlib import Path
from foot_packet import foot_packet

def measure(path):
    sample = []
    poses = []
    step = ev.mujoco.mj_step
    def record(m,d):
        step(m,d)
        if not sample:
            nonlocal ids
            ids = [m.geom(f"{side}_sole_{i}").id for side in "lr" for i in range(4)]
        if len(sample) < 2400 and len(sample) % 20 == 0:
            poses.append(dict(step=len(poses),players=[dict(id=0, team=0, feet=foot_packet(d),
                            root_pos=d.qpos[:3].tolist(), root_quat=d.qpos[3:7].tolist(),
                            key_points={name:d.site(name).xpos.tolist() for name in ev.SITES})]))
        feet = d.geom_xpos[ids].reshape(2,4,3)
        width = (feet[0].mean(0)-feet[1].mean(0)) @ d.body("pelvis_body").xmat.reshape(3,3)[:,1]
        sample.append([feet[:,:,2].min()-.025,width,d.qpos[2],d.body("torso_body").xmat[8],d.qpos[21],d.qpos[27]])
    ids = []
    ev.mujoco.mj_step = record
    try:
        result = ev.evaluate_cpu(path,ev.TEST_SEED+3000,20)
    finally:
        ev.mujoco.mj_step = step
    x = np.array(sample)
    result.update(sole_min_m=x[:,0].min(),violations=int((x[:,0]<-.015).sum()),
        stance_width_m=x[:,1].mean(),width_p95_m=np.percentile(x[:,1],95),pelvis_m=x[:,2].mean(),
        lean_deg=np.degrees(np.arccos(x[:,3].clip(-1,1))).mean(),
        knee_p95_deg=np.degrees(np.percentile(x[:,4:],95)))
    folder = Path(__file__).parent/"runs"/"physics_fix"
    (folder/"poses.json").write_text(json.dumps(poses, allow_nan=False))
    (folder/"gait.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result,allow_nan=False))
    assert result["violations"] == 0
if __name__=="__main__":
    measure(ev.CHECKPOINT)
