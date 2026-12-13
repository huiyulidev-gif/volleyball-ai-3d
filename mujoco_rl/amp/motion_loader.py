"""50 Hz NPZ: qpos[T,30] (xyz,wxyz,23 hinges), optional qvel[T,29], fps.
Alternatively features[T,71] in the same heading-local frame as features().
"""
from pathlib import Path
import jax.numpy as j
import numpy as np
import mujoco as mj
from motions.motion_lib import reference

ROOT = Path(__file__).resolve().parents[1] / "assets"


def features(q,v,points):
    w,x,y,z = q[3:7]
    r = j.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                 [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                 [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
    yaw = j.arctan2(r[1,0],r[0,0])
    c,s = j.cos(yaw),j.sin(yaw)
    heading = j.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    return j.concatenate([q[2:3],(heading@r)[:,:2].T.ravel(),r.T@v[:3],v[3:6],
                          q[7:30],v[6:29],((points-q[:3])@r).ravel()])


def ids(model):
    return np.array([model.site(n).id for n in ("l_hand","r_hand","l_foot","r_foot")])


def fallback(skill,m):
    for duration,amp in ((.84,.9),(1.,1.),(1.16,1.05)):
        phase=np.linspace(0,1,int(duration*50)+1)
        q=np.tile(m.key_qpos[0],(len(phase),1))
        q[:,7:]=np.asarray(reference(skill,j.asarray(phase),amp))*amp
        d=mj.MjData(m)
        for i,row in enumerate(q):
            d.qpos[:]=row
            mj.mj_forward(m,d)
            row[2]-=min(d.geom_xpos[m.geom(f"{side}_sole_{k}").id,2]-.025
                        for side in "lr" for k in range(4))
        if skill=="jump":
            t=np.clip((phase-.395)/.38,0,1)
            q[:,2]+=4*t*(1-t)*.48*amp
        if skill=="walk":
            q[:,0]+=phase*.78*amp
        yield dict(qpos=q)


def load(skill):
    import jax
    m=mj.MjModel.from_xml_path(str(ROOT/"humanoid_volley.xml"))
    d=mj.MjData(m)
    if skill in ("locomotion", "footwork"):
        skill = "walk"
    folders = ("locomotion", "footwork") if skill == "walk" else (skill,)
    roots = (ROOT/"motions", ROOT.parents[1]/"assets"/"motions")
    files = sorted({p.resolve() for root in roots for name in folders
                    for p in (root/name).glob("*.npz")})
    if not files and skill == "walk":
        files = sorted((ROOT/"motions"/skill).glob("*.npz"))
    def clips():
        for path in files:
            with np.load(path,allow_pickle=False) as a:
                yield {k: a[k] for k in a.files if k != "license_tag"}
    chunks=[]
    convert=jax.jit(jax.vmap(features))
    for a in (clips() if files else fallback(skill,m)):
        if float(a.get("fps",50))!=50:
            raise ValueError("Expected 50 Hz")
        if "features" in a:
            f=a["features"]
        else:
            if "qpos" not in a:
                a["qpos"] = np.concatenate((a["root_pos"], a["root_quat"], a["joints_q"]), axis=1)
            q=np.ascontiguousarray(a["qpos"][:,:30],dtype=float)
            if len(q) < 2:
                raise ValueError("AMP clip needs at least two frames")
            if "qvel" in a:
                v=a["qvel"][:,:29]
            else:
                v=np.zeros((len(q),29))
                for i in range(1,len(q)):
                    mj.mj_differentiatePos(m,v[i],.02,q[i-1],q[i])
                v[0]=v[1]
                if "joints_qd" in a:
                    v[:,6:] = a["joints_qd"]
            points=[]
            sites=ids(m)
            for row in q:
                d.qpos[:]=row
                mj.mj_forward(m,d)
                points.append(d.site_xpos[sites].copy())
            f=np.asarray(convert(q,v,np.array(points)))
        if f.shape!=(len(f),71) or len(f)<2 or not np.isfinite(f).all():
            raise ValueError("Invalid AMP clip")
        chunks.append(np.concatenate([f[:-1],f[1:]],axis=1))
    print("AMP",skill,len(chunks),"NPZ" if files else "procedural clips")
    return j.asarray(np.concatenate(chunks),dtype=j.float32)
