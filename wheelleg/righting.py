"""Independent self-righting skill. Runtime handover never writes simulator state."""
import math
import os
from dataclasses import dataclass

import torch
from mjlab.envs import mdp
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointVelocityAction
from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul
from wheelleg import env as T

HIP_SCALE = math.pi / 1.5
WHEEL_SCALE = 45.0


def wrap(angle):
  return torch.atan2(torch.sin(angle), torch.cos(angle))

BUCKETS = ('left', 'right', 'nose', 'tail', 'inverted', 'oblique')
OBS_DIM = 30


def refs(env):
  if not hasattr(env, '_right_refs'):
    r = env.scene['robot']
    env._right_refs = (r.find_joints(T.LEG_JOINTS, preserve_order=True)[0],
                       r.find_joints(T.WHEEL_JOINTS, preserve_order=True)[0],
                       r.find_geoms(T.WHEEL_GEOMS, preserve_order=True)[0])
  return env._right_refs


def measures(env):
  r = env.scene['robot'].data
  wc = (env.scene['wheel_contact'].data.found.reshape(env.num_envs,2)>0)
  body = (env.scene['body_contact'].data.found.reshape(env.num_envs,-1)>0).any(1)
  h = r.root_link_pos_w[:,2] - r.geom_pos_w[:,refs(env)[2],2].mean(1)
  return -r.projected_gravity_b[:,2], wc, body, h, r.root_link_lin_vel_w.norm(dim=1), r.root_link_ang_vel_b.norm(dim=1)


def stable(up, wheels, body, clearance, speed, rate):
  return ((up > math.cos(math.radians(18))) & wheels.all(1) & ~body &
          (clearance > .17) & (speed < .42) & (rate < 1.2))


def right_obs(env):
  r=env.scene['robot'].data
  hips,wheels,_=refs(env)
  q=r.joint_pos[:,hips]-r.default_joint_pos[:,hips]
  _, contact,body,h,_,_=measures(env)
  return torch.cat((r.projected_gravity_b, (r.root_link_ang_vel_b*.2).clamp(-4,4), q.sin(),q.cos(),
    (r.joint_vel[:,hips]*.1).clamp(-4,4), (r.joint_vel[:,wheels]*.035).clamp(-4,4),
    contact.float(),body[:,None].float(),h[:,None],env.action_manager.action.clamp(-1.5,1.5)),dim=1)


class RightHip(JointPositionAction):
  def process_actions(self, actions):
    super().process_actions(quiet_start(self._env,actions))

  def apply_actions(self):
    q=self._entity.data.joint_pos[:,self.target_ids]
    bias=self._entity.data.encoder_bias[:,self.target_ids]
    self._entity.set_joint_position_target(q+wrap(self._processed_actions-bias-q),joint_ids=self.target_ids)


@dataclass(kw_only=True)
class RightHipCfg(T.JointPositionActionCfg):
  def build(self,env): return RightHip(self,env)


def quiet_start(env,a):
  if env.cfg.commands:  # field takeover: immediately control the already-fallen robot
    return a
  return torch.where((env.episode_length_buf*env.step_dt >= .65)[:,None],a,0.)


class RightWheel(JointVelocityAction):
  def process_actions(self, actions):
    super().process_actions(quiet_start(self._env,actions))


@dataclass(kw_only=True)
class RightWheelCfg(T.JointVelocityActionCfg):
  def build(self,env): return RightWheel(self,env)


def act_cfg():
  return {'leg_pos': RightHipCfg(entity_name='robot',actuator_names=T.LEG_JOINTS,scale=HIP_SCALE),
          'wheel_vel': RightWheelCfg(entity_name='robot',actuator_names=T.WHEEL_JOINTS,
            scale={'Left_Wheel_joint': WHEEL_SCALE,'Right_Wheel_joint': -WHEEL_SCALE})}


def install_switchable_actions(cfg):
  # Build both action implementations on the SAME entity. Select before processing
  # and on every physics substep. No teleport, mechanical-limit edit or second sim.
  for key,right_cfg in act_cfg().items():
    base=cfg.actions[key]; normal_type=type(base)
    class SwitchCfg(normal_type):
      def build(self,env,base=base,right_cfg=right_cfg):
        normal=base.build(env); right=right_cfg.build(env)
        assert normal.target_names == right.target_names
        process,apply=normal.process_actions,normal.apply_actions
        normal.process_actions=lambda a: right.process_actions(a) if getattr(env,'_righting_active',False) else process(a)
        normal.apply_actions=lambda: right.apply_actions() if getattr(env,'_righting_active',False) else apply()
        return normal
    from dataclasses import fields
    cfg.actions[key]=SwitchCfg(**{f.name:getattr(base,f.name) for f in fields(base) if f.init})


def fallen_reset(env,env_ids):
  n=len(env_ids); dev=env.device
  kind=torch.randint(6,(n,),device=dev) if not getattr(env,'_right_eval',False) else env_ids%6
  u=torch.rand(n,device=dev); axis_yaw=torch.rand(n,device=dev)*2*math.pi
  # roll+/-, pitch+/- by fixed axis; remap labels to left/right/nose/tail order.
  fixed=torch.tensor([0.,math.pi,math.pi/2,-math.pi/2],device=dev)
  axis_yaw=torch.where(kind<4,fixed[kind.clamp(max=3)]+(u-.5)*.36,axis_yaw)
  angle=torch.where(kind<4, 82+torch.rand_like(u)*34,
    torch.where(kind==4,164+torch.rand_like(u)*16,100+torch.rand_like(u)*62))*math.pi/180
  tilt=quat_from_angle_axis(angle,torch.stack((axis_yaw.cos(),axis_yaw.sin(),torch.zeros_like(u)),1))
  zaxis=torch.zeros(n,3,device=dev); zaxis[:,2]=1
  rot=quat_mul(quat_from_angle_axis(torch.rand_like(u)*2*math.pi,zaxis),tilt)
  robot=env.scene['robot']; pos=env.scene.env_origins[env_ids].clone(); pos[:,2]+=.52
  robot.write_root_link_pose_to_sim(torch.cat((pos,rot),1),env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(torch.zeros(n,6,device=dev),env_ids=env_ids)
  if not hasattr(env,'_right_hold'):
    env._right_hold=torch.zeros(env.num_envs,device=dev)
    env._right_seen=torch.zeros(env.num_envs,device=dev,dtype=torch.bool)
    env._right_kind=torch.zeros(env.num_envs,device=dev,dtype=torch.long)
    env._right_age=torch.full((env.num_envs,2),1.,device=dev)
  env._right_hold[env_ids]=0; env._right_seen[env_ids]=False; env._right_kind[env_ids]=kind; env._right_age[env_ids]=1.


def right_success(env):
  up,wc,body,h,speed,rate=measures(env)
  env._right_seen |= (up < .35) & body & (env.episode_length_buf*env.step_dt >= .60)
  env._right_age=torch.where(wc,0.,env._right_age+env.step_dt)
  ok=env._right_seen & stable(up,env._right_age<=.06,body,h,speed,rate)
  env._right_hold=torch.where(ok,env._right_hold+env.step_dt,0.)
  return env._right_hold>=.5-1e-6


def quality(env):
  up,wc,body,h,speed,rate=measures(env)
  vertical=(1.+up)*.5
  near=(up>.85).float()
  return (3.*vertical.square()+1.5*wc.float().mean(1)+1.2*h.clamp(-.3,.29)/.29+
    near*(1.2*torch.exp(-(speed/.35).square())+torch.exp(-(rate/1.2).square())+.8*(~body).float())+
    4.*env._right_hold.clamp(max=.5) + 8.*(env._right_hold>=.5-1e-6).float()/env.step_dt)


def finish_quality(env):
  """All nonterminal scores are costs; no profitable upright-but-skating loop."""
  up,wc,body,h,speed,rate=measures(env)
  r=env.scene['robot'].data; hips,wheels,_=refs(env)
  tilt=(1.-up).clamp(0.,2.)
  near=((up-.45)/.45).clamp(0.,1.)
  angle_error=1.-(r.joint_pos[:,hips]-r.default_joint_pos[:,hips]).cos().mean(1)
  wheel_speed=.058*r.joint_vel[:,wheels].abs().mean(1)
  cost=(1.+3.*tilt + 1.5*body.float() + 3.*(.23-h).clamp(0.,.5) +
    near*(2.5*speed.clamp(max=4.) + .8*rate.clamp(max=5.) + 1.1*wheel_speed.clamp(max=4.) +
          1.2*angle_error + 1.2*(~wc).float().mean(1) + 2.*(.5-env._right_hold).clamp(0.,.5)))
  win=(env._right_hold>=.5-1e-6).float()
  return -cost + (20.*win-25.*env.termination_manager.get_term('nan').float())/env.step_dt


def config(n,seed):
  os.environ['WL_CONTINUOUS_HIPS']='1'
  cfg=T.skill_env_cfg(); cfg.seed=seed; cfg.scene.num_envs=n
  cfg.scene.terrain=T.TerrainEntityCfg(terrain_type='plane'); cfg.scene.sensors=cfg.scene.sensors[1:]
  cfg.actions=act_cfg(); cfg.commands={}; cfg.curriculum={}; cfg.episode_length_s=8.
  cfg.events.pop('push_robot',None); cfg.events['reset_base']=T.EventTermCfg(func=fallen_reset,mode='reset')
  cfg.observations={k:T.ObservationGroupCfg(terms={'right':T.ObservationTermCfg(func=right_obs)},
    concatenate_terms=True,enable_corruption=False) for k in ('actor','critic')}
  cfg.terminations={k:cfg.terminations[k] for k in ('time_out','nan')}
  cfg.terminations['righted']=T.TerminationTermCfg(func=right_success)
  cfg.rewards={'posture':T.RewardTermCfg(func=quality,weight=1.),
    'action_rate':T.RewardTermCfg(func=mdp.action_rate_l2,weight=-.025)}
  return cfg


class Handover:
  """Hysteresis; latch righting until planted and quiet. No attempt timeout."""
  def __init__(self, *, brace=True):
    self.active=False; self.down=0.; self.good=0.; self.steady=0.; self.wall_good=0.; self.perched=0.; self.contact_age=[1.,1.]
    self.allow_brace=brace
    self.bracing=False; self.near=0.
    self.attempt_age=0.; self.recenter=0.; self.retries=0

  def update(self,dt,up,contacts,body,h,speed,rate):
    self.contact_age=[0. if flag else a+dt for flag,a in zip(contacts,self.contact_age,strict=True)]
    if not self.active:
      # Also recognise a chassis stranded belly-down, even with an upright IMU.
      # Low clearance + a missing wheel distinguish it from a nominal low stance.
      collapsed=body and h<.10 and not all(contacts) and speed<.25 and rate<1.
      down=(up<.35 and (body or up<.17)) or (body and up<.65 and speed<.3 and rate<1.) or collapsed
      self.down=self.down+dt if down else 0.
      if self.down >= .30-1e-6:
        self.active=True; self.good=0.; self.steady=0.; self.wall_good=0.; self.perched=0.; self.bracing=False; self.near=0.
        self.attempt_age=0.; self.recenter=0.; self.retries=0; return 'FALL'
    else:
      # Once the chassis is off the ground on both wheels, use the ordinary
      # zero-command balance controller to catch it. Operator input remains locked.
      max_age=max(self.contact_age); min_age=min(self.contact_age)
      nearly=up>.88 and not body and max_age<=.100001 and h>.12 and rate<3.
      self.near=self.near+dt if nearly else 0.
      if self.allow_brace and self.near>=.10-1e-6: self.bracing=True
      if up<.72 or (body and up<.85) or (max_age>.20): self.bracing=False
      good=up>math.cos(math.radians(22)) and max_age<=.100001 and not body and h>.12 and speed<.75 and rate<2.2
      self.good=self.good+dt if good else 0.
      # Leaky upright timer: immune to body-contact flicker or 1-frame speed/rate spikes
      steady_ok=up>.85 and max_age<=.160001 and h>.11 and speed<1.05 and rate<2.8
      self.steady=self.steady+dt if steady_ok else max(0.,self.steady-2.*dt)
      # Obstacle-adjacent release: upright on >=1 wheel while leaning against a wall/curb
      wall_ok=body and up>.85 and min_age<=.160001 and h>.12 and speed<.75 and rate<2.2
      self.wall_good=self.wall_good+dt if wall_ok else max(0.,self.wall_good-2.*dt)
      # Perched-wheel failsafe: upright and quiet for 2.0s even if one wheel hangs over an edge
      perched_ok=up>.88 and min_age<=.160001 and h>.13 and speed<.65 and rate<1.8
      self.perched=self.perched+dt if perched_ok else max(0.,self.perched-2.*dt)
      if self.good>=.5-1e-6 or self.steady>=1.15-1e-6 or self.wall_good>=.65-1e-6 or self.perched>=2.0-1e-6:
        self.active=False; self.bracing=False; self.down=0.; self.good=0.; self.steady=0.; self.wall_good=0.; self.perched=0.; return 'RIGHTED'
      self.attempt_age+=dt
      self.recenter=max(0.,self.recenter-dt)
      # A deterministic controller can sit indefinitely on its belly. Re-angle
      # the hips using bounded PD targets (no reset or force) and then try again.
      if self.attempt_age>=4. and not self.bracing and self.good==0. and (body or not nearly):
        self.attempt_age=0.; self.recenter=.6; self.retries+=1; return 'RIGHTING_RETRY'
    return None
