"""One shared online discriminator per PPO replica, outside the environment vmap."""
import jax
import jax.numpy as j
import optax
from mujoco_playground import wrapper
from amp.motion_loader import load,features,ids

CAPACITY=100_000
optimizer=optax.adam(1e-4)


def init(key):
    return tuple((jax.random.normal(k,(a,b))*j.sqrt(1./a),j.zeros(b))
                 for k,a,b in zip(jax.random.split(key,3),(142,512,256),(512,256,1)))


def score(params,x):
    for w,b in params[:-1]:
        x=jax.nn.leaky_relu(x@w+b,.2)
    return (x@params[-1][0]+params[-1][1])[...,0]


def loss(params,real,fake,w_gp=5.):
    grad=jax.vmap(jax.grad(score,1),in_axes=(None,0))(params,real)
    return (.5*j.mean((score(params,real)-1)**2+(score(params,fake)+1)**2)
            + w_gp*j.mean(j.sum(grad**2,axis=-1)))


class AMP:
    def __init__(self,env,skill,**kwargs):
        self.env=wrapper.wrap_for_brax_training(env,full_reset=True,**kwargs)
        self.receive = env if skill == "receive" else None
        self.sites=ids(env.mj_model)
        expert=load(skill)
        self.mean=expert.mean(0)
        self.std=j.maximum(expert.std(0),.2)
        self.expert=self.normalize(expert)

    def __getattr__(self,name):
        return getattr(self.env,name)

    def normalize(self,x):
        return j.clip(j.nan_to_num((x-self.mean)/self.std),-4.,4.)

    def reset(self,rng):
        state=self.env.reset(rng)
        p=init(jax.random.PRNGKey(461))
        state.info["amp"]=(p,optimizer.init(p),j.zeros((CAPACITY,142)),j.int32(0))
        if self.receive is not None:
            state.info["amp_steps"] = j.int32(0)
        return state

    def extract(self,d):
        return jax.vmap(features)(d.qpos,d.qvel,d.site_xpos[:,self.sites])

    def step(self,state,action):
        info=dict(state.info)
        p,opt,buffer,count=info.pop("amp")
        steps = info.pop("amp_steps", 0) + action.shape[0]
        nxt=self.env.step(state.replace(info=info),action)
        if self.receive is not None:
            q, v, ideal, obs = jax.vmap(self.receive.rescale_reset, in_axes=(0, 0, 0, 0, 0, None))(
                nxt.data.qpos, nxt.data.qvel, nxt.data.xmat,
                {k: nxt.info[k] for k in ("previous", "ideal")}, nxt.done > 0, steps)
            nxt.info.update(ideal=ideal, amp_steps=steps)
            nxt = nxt.replace(data=nxt.data.replace(qpos=q, qvel=v),
                              obs=j.where(nxt.done[:, None] > 0, obs, nxt.obs))
        x=self.normalize(j.concatenate([self.extract(state.data),self.extract(nxt.data)],axis=1))
        valid=nxt.done==0
        style=j.maximum(0.,1.-.25*(score(p,x)-1.)**2)*valid
        # Compact valid transitions; never train on a terminal-to-reset jump.
        index=j.where(valid,(count+j.cumsum(valid.astype(j.int32))-1)%CAPACITY,CAPACITY)
        buffer=buffer.at[index].set(x,mode="drop")
        total=count+j.sum(valid,dtype=j.int32)

        def update(args):
            a,b=jax.random.split(jax.random.PRNGKey(total))
            real=self.expert[jax.random.randint(a,(256,),0,len(self.expert))]
            fake=buffer[jax.random.randint(b,(256,),0,j.minimum(total,CAPACITY))]
            g=jax.grad(loss)(args[0],real,fake)
            updates,o=optimizer.update(g,args[1],args[0])
            return optax.apply_updates(args[0],updates),o

        p,opt=jax.lax.cond(total//4096>count//4096,update,lambda a:a,(p,opt))
        nxt.info["amp"]=(p,opt,buffer,total)
        return nxt.replace(reward=nxt.reward+.8*style)
