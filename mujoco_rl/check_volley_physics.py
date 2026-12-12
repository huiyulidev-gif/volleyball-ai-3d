"""First-flight and sole tests, with the same 5 ms integration as training."""
import json
from pathlib import Path
import jax
import jax.numpy as j
import mujoco as mj
from mujoco import mjx
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"


def home(model, ball):
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model,d,0)
    if ball:
        d.qpos[0] = -5
        d.qpos[30:33] = [4,0,2]
    mj.mj_forward(model,d)
    return d


def bounce(z):
    trough = np.flatnonzero(np.diff(z)>0)[0]
    peak = trough + np.flatnonzero(np.diff(z[trough:])<=0)[0]
    h = float(z[peak])
    return dict(apex_m=h,e=((h-.105)/1.895)**.5)


def arm_test(m,name):
    d = home(m,True)
    gid = m.geom(name).id
    ball = m.geom("ball_geom").id
    d.qpos[30:33] = d.geom_xpos[gid]+[.26,0,.004]
    d.qvel[29]=-5
    hits=[]
    speeds=[]
    for tick in range(18):
        mj.mj_step(m,d)
        if any(set(c.geom)=={gid,ball} for c in d.contact):
            hits.append(tick)
        speeds.append(float(d.qvel[29]))
    assert hits, name
    return dict(contact_ms=len(hits)*5, incoming=-5, outgoing=speeds[hits[-1]+1],
                separated=hits[-1]<16 and speeds[hits[-1]+1]>0)


def main():
    result={}
    for ball in [False,True]:
        path=ASSETS/("humanoid_volley_ball.xml" if ball else "humanoid_volley.xml")
        m=mj.MjModel.from_xml_path(str(path))
        d=home(m,ball)
        ids=[m.geom(f"{side}_sole_{i}").id for side in "lr" for i in range(4)]
        z=[]
        low=0.
        for _ in range(300):
            mj.mj_step(m,d)
            low=min(low,float(d.geom_xpos[ids,2].min()-.025))
            if ball:z.append(d.qpos[32])
        result[path.name]=low
    result["CPU"]=bounce(np.asarray(z))
    for name in ("r_forearm_capsule","r_palm_capsule"):
        result[name]=arm_test(m,name)
    print(json.dumps(result),flush=True)
    wm=mjx.put_model(m,impl="warp")
    wd=mjx.put_data(m,home(m,True),impl="warp",naconmax=512*44,njmax=128)

    @jax.jit
    def simulate():
        def advance(d,_):
            d=mjx.step(wm,d)
            return d,d.qpos[32]
        return jax.lax.scan(advance,wd,None,length=300)[1]

    result["Warp"]=bounce(np.asarray(simulate()))
    print(json.dumps(result),flush=True)
    assert all(1.15<=result[k]["apex_m"]<=1.35 for k in ("CPU","Warp"))
    assert all(result[k]["separated"] for k in ("r_forearm_capsule","r_palm_capsule"))
    assert min(v for k,v in result.items() if k.endswith(".xml"))>=-.015


if __name__=="__main__":
    main()
