"""Shared native MuJoCo and MJX volleyball tasks. One tick is four 5 ms solves."""
import jax
import jax.numpy as j
import numpy as np
import mujoco as mj
from mujoco import mjx
from mujoco_playground._src import mjx_env
from ml_collections import config_dict
from motions.motion_lib import XML, LIMITS, reference, approach, walk_omni

DT = .02
EPISODE_LENGTH = 150
ATTACK = ("spike", "jump_serve", "tip")
MOTION = {"getup":"get_up", "tip":"tip_feint"}


class ResidualEnv(mjx_env.MjxEnv):
    def __init__(self, *, cpu=False, num_envs=512):
        self.cpu = cpu
        self.ball = self.skill != "getup"
        self.motion = MOTION.get(self.skill, self.skill)
        self.path = XML.with_name("humanoid_volley_ball.xml") if self.ball else XML
        super().__init__(config_dict.ConfigDict(dict(ctrl_dt=DT, sim_dt=.005, impl="warp")))
        m = self._mj_model = mj.MjModel.from_xml_path(str(self.path))
        home = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, home, 0)
        if self.skill in ATTACK:
            home.qpos[7:30] = np.asarray(reference(self.motion,.26))
            home.qpos[0] = -3.
            home.qvel[0] = .5
            mj.mj_forward(m,home)
            home.qpos[2] -= min(home.geom(f"{side}_sole_{i}").xpos[2]-.025
                                for side in "lr" for i in range(4))
        elif not self.ball:
            home.qpos[2:7] = [.25,2**-.5,0,2**-.5,0]
            home.qpos[7:] = np.asarray(reference(self.motion,0.))
        mj.mj_forward(m, home)
        self.base = j.asarray(home.qpos), j.asarray(home.qvel)
        self.pelvis = m.body("pelvis_body").id
        self.torso = m.body("torso_body").id
        self.hands = np.array([m.site(s+"_hand").id for s in "lr"])
        if self.ball:
            self.bid = m.geom("ball_geom").id
            self.ids = np.array([m.geom(s+"_"+part+"_capsule").id
                                 for part in ("palm","forearm") for s in "lr"])
            self.length = j.asarray(m.geom_size[self.ids,1])
            self.radius = j.asarray(m.geom_size[self.ids,0]+m.geom_size[self.bid,0])
        if cpu:
            self.init_cpu = jax.jit(self.initial)
            self.ctrl_cpu = jax.jit(self.control)
            self.score_cpu = jax.jit(self.score)
            self.obs_cpu = jax.jit(self.observe)
        else:
            self._mjx_model = mjx.put_model(m, impl="warp")
            self.template = mjx.put_data(m,home,impl="warp",naconmax=num_envs*44,njmax=128)

    @property
    def xml_path(self): return str(self.path)
    @property
    def mj_model(self): return self._mj_model
    @property
    def mjx_model(self): return self._mjx_model
    @property
    def observation_size(self): return 89
    @property
    def action_size(self): return 23

    def initial(self, rng):
        q,v = self.base
        a,b,c = jax.random.uniform(rng,(3,))
        side = j.where(b<.5,-1.,1.)
        goal = j.zeros(3)
        time = 2.5
        if self.skill in ATTACK:
            serve = self.skill == "jump_serve"
            x = -9.8 if serve else (-.95 if self.skill=="tip" else j.where(a<.5,-1.8,-3.2))
            time = .68 if serve else .70
            point = j.array([x+(.50 if serve else .28),(-.20 if serve else -.13)+.04*(b-.5),
                             (2.43 if serve else 2.51)+.04*(c-.5)])
            start = j.array([x+.23 if serve else x+1.5,point[1],1.85 if serve else 2.38])
            goal = j.array([1.65 if self.skill=="tip" else 5.,0.,.105])
        elif self.skill=="block":
            x,time = -.55,.99
            point = j.array([-.27,3*a-1.5,2.53])
            start = j.array([9.,point[1]+b-.5,3.2])
            goal = j.array([2.,point[1],.105])
        elif self.skill=="dig":
            x,time = -5.,.79
            angle = side*(.12+1.38*c)
            r = 1.5+1.3*a
            point = j.array([x+r*j.cos(angle),r*j.sin(angle),.46])
            start = j.array([7.,point[1]*.65,3.35])
            goal = j.array([-1.,1.,2.6])
        elif self.skill=="toss":
            x,time = -1.55,1.
            r = 1.2*j.sqrt(a)
            point = j.array([x+r*j.cos(2*j.pi*c),r*j.sin(2*j.pi*c),1.99])
            start = j.array([-5.,point[1]*.5,2.3])
            goal = j.array([-1.,2.5*side,3.])
        if self.ball:
            q = q.at[0].set(x).at[30:33].set(start)
            v = v.at[29:32].set((point-start)/time+j.array([0.,0.,4.905*(time+.005)]))
        info = dict(tick=j.int32(0), previous=j.zeros(23), goal=goal, timing=j.float32(time),
                    contact=j.array(False), crossed=j.array(False), success=j.array(False),
                    speed=j.float32(0), stable=j.int32(0), airborne=j.array(False),
                    last_touch=j.full(2,-100,dtype=j.int32))
        if self.skill=="getup":
            info.update(height=j.float32(0),upright=j.float32(0),raised=j.array(False))
        elif self.skill=="dig":
            info.update(point=point,distance=j.linalg.norm(point[:2]-q[:2]),
                        peak=j.float32(0),lifted=j.array(False))
        elif self.skill=="block":
            speed = j.linalg.norm(v[29:32])
            info.update(point=point,previous_speed=speed,incoming=speed,impact_tick=j.int32(-100))
        elif self.skill=="toss":
            info.update(peak=j.float32(0),apex=j.array(False))
        return q,v,info

    def observe(self,q,v,rot,info):
        rel = rot.T@(q[30:33]-q[:3]) if self.ball else j.zeros(3)
        vel = rot.T@v[29:32] if self.ball else j.zeros(3)
        return j.concatenate((rot.T@v[:3],v[3:6]*.25,-rot[2],q[7:30],v[6:29]*.08,
                              info["previous"],rel,vel*.2,rot.T@(info["goal"]-q[:3])*.25,
                              j.array([q[2],info["timing"]-info["tick"]*DT])))

    def control(self,q,v,rot,info,action):
        tick = info["tick"]
        t = tick*DT
        remaining = j.maximum(info["timing"]-t,0.)
        if not self.ball:
            u = j.clip((t-1.9)/.45,0.,1.)
            ref = (1-u)*reference(self.motion,t/2.2)+u*walk_omni(t,0.,0.)
        else:
            point = q[30:32]+remaining*v[29:31]
            delta = point-q[:2]
            phase = .71*t/info["timing"]
            if self.skill in ATTACK:
                phase = .26+tick/80.
                offset = (.50,-.20) if self.skill=="jump_serve" else (.28,-.13)
                delta -= j.array(offset)
            elif self.skill=="block":
                delta = delta.at[0].add(-.28)
                phase = (t-.35)/1.1
            elif self.skill=="dig":
                phase = .69*t/info["timing"]
            else:
                delta = delta.at[0].add(-.23)
            pose = reference(self.motion,phase)
            if self.skill=="dig":
                # Mirror the extended right arm and leading leg for left targets.
                mirrored = pose[j.array([0,1,2,7,8,9,10,3,4,5,6,17,18,19,20,21,22,11,12,13,14,15,16])]
                pose = j.where(delta[1]>0,mirrored*j.array([-1,1,-1]+[-1,-1,1,1]*2+[-1,-1,1,1,1,-1]*2),pose)
                delta *= j.maximum(0.,1.-.85/j.maximum(.01,j.linalg.norm(delta)))
            ref = approach(tick,rot[:2,:2].T@delta,remaining,pose)
            ref = j.where((remaining<=0.) | info["contact"],pose,ref)
        act = .8*j.clip(action,-1.,1.)+.2*info["previous"]
        return j.clip(ref+act*j.array([.23]*11+[.35]*12),LIMITS[:,0],LIMITS[:,1]),act

    def event(self,d):
        if not self.ball:
            return j.zeros(4,bool),j.zeros(3),j.zeros(3)
        vec = d.geom_xpos[self.bid]-d.geom_xpos[self.ids]
        axis = d.geom_xmat[self.ids].reshape((-1,3,3))[:,:,2]
        proj = j.clip((vec*axis).sum(1),-self.length,self.length)
        hits = ((vec-axis*proj[:,None])**2).sum(1)<=self.radius**2
        return hits,d.qpos[30:33],d.qvel[29:32]

    def score(self,q,v,mat,sites,events,info,act):
        tick = info["tick"]+1
        up = mat[self.torso,2,2]
        reward = -.05*j.mean(act**2)-.1*j.mean((act-info["previous"])**2)
        new = dict(info,tick=tick,previous=act)
        if not self.ball:
            steady = (q[2]>=.9)&(up>.93)&(mat[self.pelvis,2,2]>.92)&(j.linalg.norm(v[:6])<.75)
            count = j.where(steady,info["stable"]+1,0)
            success = (count>=10)&(tick<=125)
            reward += self.recovery(q,up,info,new) + .2*steady + success*100.
            done = success|(tick>=125)
            new.update(stable=count,success=success)
        else:
            hits,pos,vel = events
            ground = pos[:,2]<=.105
            hits = hits & (j.cumsum(ground)==0)[:,None]
            hands = sites[self.hands]
            dist = j.linalg.norm(hands-q[30:33],axis=1)
            airborne = q[2]>1.04
            last = j.where(hits[:,:2].any(0),tick,info["last_touch"])
            if self.skill=="toss":
                touch = j.all(tick-last<=1)
                gap = dist.mean()
            elif self.skill in ATTACK:
                touch = hits[:,1].any() & airborne
                gap = dist[1]
            else:
                touch = hits.any()
                gap = dist.min()
                if self.skill=="block":
                    touch &= airborne
                    window = j.exp(-((tick*DT-info["timing"])/.17)**2)
                    reward += window*.5*j.clip(hands[:,2].min()-1.8,0.,1.)
            first = touch & ~info["contact"]
            contact = info["contact"] | touch
            # Read the post-impact velocity at the final contact substep.
            last_hit = 3-j.argmax(hits.any(1)[::-1])
            speed = j.where(touch,j.linalg.norm(vel[last_hit]),info["speed"])
            if self.skill in ("spike","tip"):
                reward += j.exp(-((tick*DT-info["timing"])/.2)**2)*j.clip(q[2]-.85,0.,.8)*3.
            if self.skill not in ("jump_serve","dig"):
                reward += (~info["contact"])*j.exp(-2*gap)*4 + first*30.
                if self.skill!="block":
                    reward += .25*up
            prev_x = j.concatenate((pos[:1,0]-vel[:1,0]*.005,pos[:-1,0]))
            crossed = info["crossed"] | (contact & j.any((prev_x<0)&(pos[:,0]>=0)&((pos[:,2]>=2.535)&(j.abs(pos[:,1])<=4.75))))
            ball = q[30:33]
            if self.skill=="toss":
                # Penalize even a one-handed overpass. The feed starts on our side.
                crossed = info["crossed"] | j.any(pos[:,0]>=0.)
                bonus,success = self.set_reward(ball,v[29:32],contact,crossed,info,new)
                reward += bonus
            elif self.skill=="dig":
                bonus,success = self.dig_reward(q,ball,v[29:32],contact,first,gap,info,new)
                reward += bonus
            elif self.skill=="block":
                bonus,success = self.block_reward(q,v[29:32],contact,first,info,new)
                reward += bonus
            elif self.skill=="jump_serve":
                x,y,_ = pos[j.argmax(ground)]
                landed = crossed & ground.any() & (x>=0.) & (x<=9.) & (j.abs(y)<=4.5)
                success = landed & (speed>=13.) & (speed<=18.)
                reward += self.serve_reward(gap,first,crossed,landed,info)
            else:
                tip = self.skill=="tip"
                lo,hi,width = (.5,3.,3.8) if tip else (1.,8.5,4.3)
                x,y,_ = pos[j.argmax(ground)]
                valid = (x>=lo)&(x<=hi)&(j.abs(y)<=width)
                if tip:
                    valid &= speed<9.
                success = crossed & ground.any() & valid
                flight = (v[31]+j.sqrt(j.maximum(0.,v[31]**2+19.62*(ball[2]-.105))))/9.81
                miss = j.linalg.norm(ball[:2]+flight*v[29:31]-info["goal"][:2])
                desired = 4. if tip else 15.5
                reward += contact*(2*j.exp(-miss/3)+j.exp(-((speed-desired)/4)**2))
                reward += (crossed & ~info["crossed"])*35.
            if self.skill not in ("jump_serve","block"):
                reward += success*120.
            done = success|ground.any()
            new.update(contact=contact,success=success,crossed=crossed,speed=speed,
                       last_touch=last,airborne=airborne)
        finite = j.isfinite(q).all() & j.isfinite(v).all() & j.isfinite(reward)
        obs = self.observe(q,v,mat[self.pelvis],new)
        return mjx_env.State(None,j.nan_to_num(obs),j.where(finite,reward,-100.),
                             (done|~finite|(tick>=EPISODE_LENGTH)).astype(j.float32),
                             dict(success=success*1.,contact=new["contact"]*1.,nonfinite=(~finite)*1.),new)

    def reset(self,rng):
        q,v,info = self.init_cpu(rng) if self.cpu else self.initial(rng)
        if self.cpu:
            d = mj.MjData(self.mj_model)
            d.qpos[:],d.qvel[:] = q,v
            mj.mj_forward(self.mj_model,d)
        else:
            d = self.template.replace(qpos=q,qvel=v)
        rot = d.xmat.reshape((-1,3,3))[self.pelvis]
        obs = (self.obs_cpu if self.cpu else self.observe)(q,v,rot,info)
        return mjx_env.State(d,obs,j.array(0.),j.array(0.),
                             dict(success=j.array(0.),contact=j.array(0.),nonfinite=j.array(0.)),info)

    def step(self,state,action):
        d = state.data
        rot = d.xmat.reshape((-1,3,3))[self.pelvis]
        ctrl,act = (self.ctrl_cpu if self.cpu else self.control)(d.qpos,d.qvel,rot,state.info,action)
        if self.cpu:
            d.ctrl[:] = ctrl
            rows = []
            for _ in range(4):
                mj.mj_step(self.mj_model,d)
                hit = np.zeros(4,bool)
                if self.ball:
                    for c in d.contact:
                        if self.bid in c.geom and c.dist<=0:
                            hit |= self.ids==(sum(c.geom)-self.bid)
                rows.append((hit,d.qpos[30:33].copy(),d.qvel[29:32].copy()))
            events = tuple(map(np.stack,zip(*rows)))
        else:
            def substep(data,_):
                data = mjx.step(self.mjx_model,data.replace(ctrl=ctrl))
                return data,self.event(data)
            d,events = jax.lax.scan(substep,d,None,length=4)
        result = (self.score_cpu if self.cpu else self.score)(
            d.qpos,d.qvel,d.xmat.reshape((-1,3,3)),d.site_xpos,events,state.info,act)
        return result.replace(data=d,metrics=dict(state.metrics,**result.metrics))
