import numpy as np
import jax
import check_volley_physics as c

for ball in (False,True):
    m=c.mj.MjModel.from_xml_path(str(c.ASSETS/("humanoid_volley_ball.xml" if ball else "humanoid_volley.xml")))
    d=c.home(m,ball)
    wm=c.mjx.put_model(m,impl="warp")
    wd=c.mjx.put_data(m,d,impl="warp",naconmax=512*44,njmax=128)
    def advance(f,_):
        f=c.mjx.step(wm,f)
        return f,jax.numpy.concatenate([f.qpos,f.qvel])
    gpu=np.asarray(jax.jit(lambda x:jax.lax.scan(advance,x,None,length=300)[1])(wd))
    cpu=[]
    for i in range(300):
        c.mj.mj_step(m,d)
        cpu.append(np.r_[d.qpos,d.qvel])
    for name,a in zip(("CPU","Warp"),(np.array(cpu),gpu)):
        print(ball,name,a[:,2].min(),a[:,2].max(),c.bounce(a[:,32]) if ball else "")
        assert np.isfinite(a).all() and a[:,2].min()>.95
