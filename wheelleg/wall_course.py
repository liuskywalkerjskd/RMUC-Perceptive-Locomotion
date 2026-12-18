"""Shared locomotion task and action contract for the wall course."""
from dataclasses import dataclass
import math
import os

import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from wheelleg import env as T
from wheelleg.ame2_utils import periodic_joint_pos
from wheelleg.righting import RightHipCfg

CONTRACT = 'continuous-wall-drive-v1'
HIP_SCALE, WHEEL_SCALE = math.pi / 1.5, 48.
SPEED, GAIN, YAW_MAX, YAW_ACCEL = 3.6, 11.0, 10.0, 150.
LIP = .15
ROWS = 10
# Approximate crest / landing above the approach floor. Training varies both
# from low risers to these dimensions (slight margin over the CAD sections).
CREST = (.35, .40)
DECK = (.19, .34)


def height(top, difficulty):
  return .06 + (top - .06)*difficulty


@dataclass(kw_only=True)
class WallTile(SubTerrainCfg):
  kind: int = 0

  def function(self, difficulty, spec, rng):
    sx,sy = self.size; b=spec.body('terrain'); edge=sx/2
    gs=[]
    for x,dx,z,h in ((sx/2,sx/2,-.05,.1), (edge+LIP/2,LIP/2,None,height(CREST[self.kind],difficulty)),
                     (edge+LIP+2.,2.,None,height(DECK[self.kind],difficulty))):
      g=b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=(x,sy/2,h/2 if z is None else z),
                   size=(dx,sy/2 if z is not None else 1.8,h/2))
      gs.append(TerrainGeometry(geom=g))
    return TerrainOutput(origin=np.array([edge-1.,sy/2,0.]),geometries=gs)


def install_interface(cfg):
  cfg.actions['leg_pos']=RightHipCfg(entity_name='robot',actuator_names=T.LEG_JOINTS,scale=HIP_SCALE)
  cfg.actions['wheel_vel']=T.JointVelocityActionCfg(entity_name='robot',actuator_names=T.WHEEL_JOINTS,
    scale={'Left_Wheel_joint':WHEEL_SCALE,'Right_Wheel_joint':-WHEEL_SCALE})
  for group in cfg.observations.values():
    if 'leg_pos' in group.terms: group.terms['leg_pos'].func=periodic_joint_pos
  mass=cfg.events['base_mass']; mass.func=T.dr.pseudo_inertia
  mass.params={'asset_cfg':mass.params['asset_cfg'],'alpha_range':(.5*math.log(.85),.5*math.log(1.15))}


@dataclass(kw_only=True)
class DriveTwistCfg(T.UniformVelocityCommandCfg):
  def build(self,env): return DriveTwist(self,env)


class DriveTwist(T.UniformVelocityCommand):
  def __init__(self,cfg,env):
    super().__init__(cfg,env)
    self.wall=env.scene.terrain.terrain_types<2
    self.cruise=torch.zeros(self.num_envs,device=self.device)
    self.hold=torch.zeros_like(self.cruise); self.yaw_rate=torch.zeros_like(self.cruise)
    self.wheel_ids=self.robot.find_geoms(T.WHEEL_GEOMS,preserve_order=True)[0]
    self.age=torch.full((self.num_envs,2),10.,device=self.device)

  def _resample_command(self,ids):
    super()._resample_command(ids)
    v=self.vel_command_b[ids,0].clone()
    self.cruise[ids]=torch.where(self.wall[ids],torch.empty_like(v).uniform_(.65,2.0),v)
    fast=(self._env.scene.terrain.terrain_types[ids]==2) & self.is_forward_env[ids]
    self.cruise[ids]=torch.where(fast,SPEED,self.cruise[ids])

  def reset(self,env_ids):
    self.hold[env_ids]=0.; self.age[env_ids]=10.; self.yaw_rate[env_ids]=0.
    return super().reset(env_ids)

  def _update_command(self,env_ids=None):
    super()._update_command(env_ids)
    r=self.robot.data;env=self._env;head=r.heading_w
    # Closed-loop yaw step/ramp commands like moving the operator's yaw target.
    # Other general trials rehearse straight drive, stops and spinning.
    err=torch.where(self.wall,-head,self.heading_target-head)
    err=torch.atan2(err.sin(),err.cos()); follow=self.is_heading_env|self.wall
    target=(GAIN*err).clamp(-YAW_MAX,YAW_MAX)
    dt=env.step_dt if env_ids is None else 0.
    self.yaw_rate+=(target-self.yaw_rate).clamp(-YAW_ACCEL*dt,YAW_ACCEL*dt)
    stop=self.is_standing_env & ~self.wall
    self.vel_command_b[:,2]=torch.where(follow,self.yaw_rate,self.vel_command_b[:,2]).masked_fill(stop,0.)
    x=r.root_link_pos_w[:,0]-env.scene.env_origins[:,0]
    wall_speed=torch.minimum(self.cruise,(1.95-x).clamp(min=0.)*2.)
    speed=torch.where(self.wall,wall_speed,self.cruise)
    self.vel_command_b[:,0]=torch.where(follow,speed*err.cos().clamp_min(0.),speed).masked_fill(stop,0.)


def reset_pose(env,env_ids):
  wall=env.scene.terrain.terrain_types[env_ids]<2
  for ids,limits in ((env_ids[wall],{'x':(-.35,.40),'y':(-.2,.2),'yaw':(-.16,.16)}),
                     (env_ids[~wall],{'x':(-.2,.2),'y':(-.2,.2),'yaw':(-math.pi,math.pi)})):
    if len(ids): mdp.reset_root_state_uniform(env,ids,pose_range={**limits,'z':(0.,.02)},velocity_range={})
  if hasattr(env,'_ovt_steps'): env._ovt_steps[env_ids]=0


def deck_success(env):
  t=env.command_manager.get_term('twist'); r=t.robot.data; terrain=env.scene.terrain
  xyz=r.geom_pos_w[:,t.wheel_ids]-env.scene.env_origins[:,None,:]
  h=height(torch.where(terrain.terrain_types==0,DECK[0],DECK[1]),terrain.terrain_levels/(ROWS-1))
  # Physical contacts well beyond the lip, not sidewall hits or chassis wedging.
  planted=((env.scene['wheel_contact'].data.found.reshape(-1,2)>0) &
           ((xyz[:,:,2]-h[:,None]-.058).abs()<.022) & (xyz[:,:,0]>1.+LIP+.065) &
           (xyz[:,:,0]<5.+LIP-.065) & (xyz[:,:,1].abs()<1.73))
  t.age=torch.where(planted,0.,t.age+env.step_dt)
  ok=(t.wall & (t.age<=.06).all(1) & (-r.projected_gravity_b[:,2]>.94) &
      ~(env.scene['body_contact'].data.found>0).any(1) & (r.root_link_lin_vel_w[:,2].abs()<.3) &
      (r.root_link_ang_vel_b[:,:2].norm(dim=1)<1.3))
  t.hold=torch.where(ok,t.hold+env.step_dt,0.)
  return t.hold>=.5-1e-6


def curriculum(env,env_ids):
  t=env.command_manager.get_term('twist');terrain=env.scene.terrain
  ids=env_ids[t.wall[env_ids] & (env.episode_length_buf[env_ids]>0)]
  won=t.hold[ids]>=.5-1e-6
  terrain.terrain_levels[ids]=(terrain.terrain_levels[ids]+won.long()-(~won).long()).clamp(0,ROWS-1)
  terrain.env_origins[ids]=terrain.terrain_origins[terrain.terrain_levels[ids],terrain.terrain_types[ids]]
  rest=env_ids[~t.wall[env_ids]]
  if len(rest): T.mdp.terrain_levels_vel(env,rest,command_name='twist')
  return {'wall_level':terrain.terrain_levels[t.wall].float().mean()}


def preload(env):
  sk=env.command_manager.get_term('skill'); t=env.command_manager.get_term('twist');r=t.robot.data
  # Leg compression relative to the actual wheels, insensitive to a scan of
  # the wall being mistaken for the floor. Require support under both wheels.
  leg=r.root_link_pos_w[:,2]-r.geom_pos_w[:,t.wheel_ids,2].mean(1)
  wc=(env.scene['wheel_contact'].data.found.reshape(-1,2)>0).all(1)
  target=(sk.h_cmd-.058-.09).clamp(.10,.17)
  return (wc & (sk.phase==T.CROUCH)).float()*torch.exp(-((leg-target)/.035).square())


def symmetry(env):
  sk=env.command_manager.get_term('skill');t=env.command_manager.get_term('twist');r=t.robot.data
  scan=env.scene['fwd_scan'].data
  patch=scan.hit_pos_w[...,2].reshape(-1,sk.ny,sk.nx)[:,:,sk.under]
  known=(scan.distances.reshape(-1,sk.ny,sk.nx)[:,:,sk.under]>=0).all((1,2))
  flat=(patch.amax((1,2))-patch.amin((1,2)))<.035
  l,rr=t.wheel_ids;delta=quat_apply_inverse(r.root_link_quat_w,r.geom_pos_w[:,l]-r.geom_pos_w[:,rr])
  return ((delta[:,0].abs()-.028).clamp(0,.18)/.08 +
          (delta[:,2].abs()-.012).clamp(0,.12)/.045)*(known & flat & (sk.phase==T.IDLE) & ~sk.wheel_air)


def landing(env):
  hold=env.command_manager.get_term('twist').hold
  return 4.*(hold>0).float()+9.*(hold>=.5-1e-6).float()/env.step_dt


def config(stage,n,seed):
  from wheelleg import perceived_env as P,student as ST
  os.environ['WL_CONTINUOUS_HIPS']='1'
  cfg=T.skill_env_cfg() if stage=='oracle' else P.perceived_env_cfg(trigger_source='perceived')
  if stage=='student':cfg.observations.update(ST.student_groups())
  cfg.seed=seed;cfg.scene.num_envs=n;install_interface(cfg)
  gen=cfg.scene.terrain.terrain_generator; gen.num_rows=ROWS
  gen.sub_terrains={'road_lip':WallTile(proportion=.27,kind=0),'highland_lip':WallTile(proportion=.27,kind=1),**gen.sub_terrains}
  gen.sub_terrains['flat'].proportion=.45
  cfg.commands['twist']=DriveTwistCfg(entity_name='robot',resampling_time_range=(1.,3.2),
    heading_command=True,rel_heading_envs=.6,heading_control_stiffness=GAIN,rel_forward_envs=.25,
    rel_standing_envs=.15,rel_world_envs=0.,ranges=T.UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-.8,SPEED),lin_vel_y=(0.,0.),ang_vel_z=(-5.,5.),heading=(-math.pi,math.pi)))
  sk=cfg.commands['skill'];sk.step_dz_range=(.055,.46);sk.t_crouch=.16;sk.t_push=.14
  sk.assist_prob=(0.,0.);sk.random_jump_rate=0.;sk.cooldown_s=.35
  if stage!='oracle': sk.stationary_trigger_distance=.42;sk.lead_from_cmd=True
  cfg.events['reset_base'].func=reset_pose;cfg.events['reset_base'].params={}
  cfg.curriculum={'course':T.CurriculumTermCfg(func=curriculum)}
  cfg.terminations['deck_landed']=T.TerminationTermCfg(func=deck_success,time_out=True)
  cfg.rewards.pop('leg_limits',None)
  for name,fn,w in [('leg_symmetry',symmetry,-1.2),('wall_preload',preload,3.),('deck_support',landing,1.)]:
    cfg.rewards[name]=T.RewardTermCfg(func=fn,weight=w)
  cfg.rewards['jump_push'].weight=6.;cfg.rewards['track_wz'].weight=1.6
  cfg.rewards['track_vx_sq'].weight=-.5
  cfg.episode_length_s=9.
  return cfg
