"""Teacher env with the jump trigger driven by SIMULATED perception.

The low-level policy and its observation layout are unchanged from the privileged teacher env
(wheelleg.env), so teacher checkpoints load directly. Only the source of the jump trigger changes:
  trigger_source = "oracle"     exact forward scan (teacher-env behaviour, for A/B comparison)
                 = "perceived"  Mid-360 + ToF elevation map with defects (wheelleg.perception)
                 = "mixed"      per-jump random choice with probability perceived_prob
The rule itself is shared (wheelleg.perception.extract_features), so an A/B evaluation isolates
the effect of perception defects.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from wheelleg import env as T
from wheelleg.perception import (
  Mid360PatternCfg,
  PerceptionCfg,
  PerceptionModel,
  ToFPatternCfg,
  extract_features,
)
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ObjRef, RayCastSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


@dataclass(kw_only=True)
class PerceivedSkillCommandCfg(T.SkillCommandCfg):
  trigger_source: str = "perceived"
  perceived_prob: float = 0.5
  perceived_gap_lo: float = -0.10   # carved pit evidence (see wheelleg.perception)
  perceived_ramp_rise: float | None = None   # ramp rejection on the perceived map (off by default)
  # Trigger lead from max(measured, commanded) forward speed. With the measured speed alone
  # the lead shrinks when the robot slows, so it learned to brake at each edge and hop from
  # a near standstill (1 m stairs: 2.6 s between jumps, 18-30 % of time stalled).
  lead_from_cmd: bool = False
  stationary_trigger_distance: float = 0.0  # optional close-step trigger for stationary-trained teachers
  perception: PerceptionCfg = field(default_factory=PerceptionCfg)

  def build(self, env):
    return PerceivedSkillCommand(self, env)


class PerceivedSkillCommand(T.SkillCommand):
  cfg: PerceivedSkillCommandCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    xs, ys = T._scan_axes()
    wheel_ids = self.robot.find_bodies(T.WHEEL_BODIES)[0]
    self.perc = PerceptionModel(env, cfg.perception, self.robot, xs, ys, wheel_ids)
    self.perc.reset(torch.arange(self.num_envs, device=self.device))
    self.metrics["perceived_jumps"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["map_known_ahead"] = torch.zeros(self.num_envs, device=self.device)
    self._known_acc = torch.zeros(self.num_envs, device=self.device)
    self._known_n = torch.zeros(self.num_envs, device=self.device)
    self.ahead_cols = (self.scan_x >= 0.3) & (self.scan_x <= 1.5)

  def reset(self, env_ids):
    extras = super().reset(env_ids)
    self.perc.reset(env_ids)
    self._known_acc[env_ids] = 0.0
    self._known_n[env_ids] = 0.0
    return extras

  def _update_command(self, env_ids):
    c = self.cfg
    env = self._env
    dt = env.step_dt if env_ids is None else 0.0
    n = self.num_envs

    # ---- exact scan (ground reference for rewards / critic, oracle features) --------
    scan = env.scene[c.scan_name].data
    hz = scan.hit_pos_w[..., 2].clone()
    hz[scan.distances < 0] = -10.0
    grid = hz.view(n, self.ny, self.nx)
    gz = grid[:, self.band, :].amax(dim=1)[:, self.under].mean(dim=1)
    self.ground_z = gz
    base_z = self.robot.data.root_link_pos_w[:, 2]
    self.base_h = base_z - gz
    rel_exact = grid - gz[:, None, None]

    found = env.scene[c.wheel_contact_name].data.found
    self.wheel_air = (found <= 0).all(dim=-1)
    self.air_time = torch.where(self.wheel_air, self.air_time + dt, torch.zeros_like(self.air_time))

    # ---- phase machine (identical to the privileged teacher env) ----------------------------------------------
    self.t_phase += dt
    self.cooldown = (self.cooldown - dt).clamp(min=0.0)
    dur = self._phase_duration()
    done = (self.phase > T.IDLE) & (self.t_phase >= dur)
    nxt = torch.where(done, (self.phase + 1) % 5, self.phase)
    entering_flight = done & (self.phase == T.PUSH)
    self.z_takeoff = torch.where(entering_flight, base_z, self.z_takeoff)
    finished = done & (self.phase == T.LAND)
    self.cooldown = torch.where(finished, torch.full_like(self.cooldown, c.cooldown_s), self.cooldown)
    self.dz = torch.where(finished, torch.zeros_like(self.dz), self.dz)
    self.apex = torch.where(finished, torch.zeros_like(self.apex), self.apex)
    self.phase = nxt
    self.t_phase = torch.where(done, torch.zeros_like(self.t_phase), self.t_phase)

    if env_ids is None:
      # ---- perception update and features ---------------------------------------------
      self.perc.update(env.step_dt)
      rel_p, known_p = self.perc.delayed_map()
      f_or = extract_features(rel_exact, torch.ones_like(rel_exact, dtype=torch.bool), self.band, self.scan_x)
      f_pe = extract_features(rel_p, known_p, self.band, self.scan_x, rel_low=self.perc.low_map(),
                              gap_lo=c.perceived_gap_lo, ramp_rise=c.perceived_ramp_rise)
      kb = known_p[:, self.band, :][:, :, self.ahead_cols].float().mean((1, 2))
      self._known_acc += kb
      self._known_n += 1
      self.metrics["map_known_ahead"] = self._known_acc / self._known_n.clamp(min=1)

      if c.trigger_source == "oracle":
        use_p = torch.zeros(n, dtype=torch.bool, device=self.device)
      elif c.trigger_source == "perceived":
        use_p = torch.ones(n, dtype=torch.bool, device=self.device)
      else:
        use_p = torch.rand(n, device=self.device) < c.perceived_prob
      f = {k: torch.where(use_p, f_pe[k], f_or[k]) for k in f_or}

      vx = self.robot.data.root_link_lin_vel_b[:, 0].clamp(min=0.0)
      vcmd = env.command_manager.get_command(c.twist_name)[:, 0]
      v_lead = torch.maximum(vx, vcmd.clamp(min=0.0)) if c.lead_from_cmd else vx
      lead = v_lead * (c.t_crouch + c.t_push)
      ready = (self.phase == T.IDLE) & (self.cooldown <= 0.0) & (~self.wheel_air)
      self.feature_near = f["feature_near"]
      step_ok = f["has_up"] & (f["dz_up"] >= c.step_dz_range[0]) & (f["dz_up"] <= c.step_dz_range[1])
      step_lead = torch.where(vx < .15, torch.maximum(lead + .12,
        torch.full_like(lead, c.stationary_trigger_distance)), lead + .12)
      step_go = ready & (vcmd > 0.2) & step_ok & (f["d_up"] <= step_lead) & (f["d_up"] > -0.05)
      gap_ok = f["has_gap"] & (f["gap_w"] >= c.gap_width_range[0]) & (f["gap_w"] <= c.gap_width_range[1])
      gap_go = ready & (vcmd > 0.3) & gap_ok & (f["d_gap"] <= lead + 0.05) & ~step_go
      ids = step_go.nonzero().flatten()
      if len(ids):
        dz = f["dz_up"][ids]
        self._start_jump(ids, dz, dz + c.step_clearance)
        self.metrics["oracle_jumps"][ids] += (~use_p[ids]).float()
        self.metrics["perceived_jumps"][ids] += use_p[ids].float()
      ids = gap_go.nonzero().flatten()
      if len(ids):
        self._start_jump(ids, f["dz_far"][ids], 0.08 + 0.25 * f["gap_w"][ids] + f["dz_far"][ids])
        self.metrics["oracle_jumps"][ids] += (~use_p[ids]).float()
        self.metrics["perceived_jumps"][ids] += use_p[ids].float()
      ready = ready & ~step_go & ~gap_go
      rnd = ready & ~self.feature_near & (torch.rand(n, device=self.device) < c.random_jump_rate * dt)
      ids = rnd.nonzero().flatten()
      if len(ids):
        apex = torch.empty(len(ids), device=self.device).uniform_(*c.random_apex_range)
        self._start_jump(ids, torch.zeros_like(apex), apex)

    # ---- assist force (same schedule as the privileged teacher env; disabled in evaluation via assist_prob) -----
    _, scale = self._assist_schedule()
    on = (self.phase == T.PUSH) & self.assist
    fz = on.float() * T.ROBOT_MASS_KG * c.assist_accel * scale
    forces = torch.zeros(n, 1, 3, device=self.device)
    forces[:, 0, 2] = fz
    self.robot.write_external_wrench_to_sim(forces, torch.zeros_like(forces), body_ids=[self.base_id])


def perceived_env_cfg(play: bool = False, trigger_source: str = "perceived", mid360_rays: int = 512):
  cfg = T.skill_env_cfg(play)
  mid360 = RayCastSensorCfg(
    name="mid360",
    frame=ObjRef(type="site", name="mid360_optical_frame", entity="robot"),
    ray_alignment="base",
    pattern=Mid360PatternCfg(rays=mid360_rays),
    max_distance=8.0,
    exclude_parent_body=True,
    include_geom_groups=(0, 2, 3),   # terrain + wheels + chassis boxes (self-occlusion)
  )
  tof = RayCastSensorCfg(
    name="tof",
    frame=ObjRef(type="site", name="tof_front", entity="robot"),
    ray_alignment="base",
    pattern=ToFPatternCfg(),
    max_distance=3.5,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (mid360, tof)
  old = cfg.commands["skill"]
  cfg.commands["skill"] = PerceivedSkillCommandCfg(
    resampling_time_range=old.resampling_time_range, trigger_source=trigger_source,
  )
  return cfg


def eval_env_cfg(trigger_source: str = "perceived"):
  """Evaluation config: no assist force (the policy must jump unaided)."""
  cfg = perceived_env_cfg(trigger_source=trigger_source)
  cfg.commands["skill"].assist_prob = (0.0, 0.0)
  return cfg


register_mjlab_task(
  task_id="WheelLeg-Teacher-Perceived",
  env_cfg=perceived_env_cfg(trigger_source="mixed"),
  play_env_cfg=perceived_env_cfg(play=True),
  rl_cfg=T.ppo_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# ---------------------------------------------------------------------------------------
# Smoothness-regularised variant (used by the student env). Driving straight on flat ground the
# unregularised teacher chatters (leg action change ~0.8 per step, leg velocity RMS ~6 rad/s),
# a policy property, not a perception effect. Penalties are gated by jump phase so the
# push/flight motions stay unconstrained.
# ---------------------------------------------------------------------------------------

def _idle_weight(env, jump_scale: float):
  sk = env.command_manager.get_term("skill")
  return torch.where(sk.phase == T.IDLE, torch.ones_like(sk.h_cmd), torch.full_like(sk.h_cmd, jump_scale))


def gated_action_rate(env, jump_scale: float = 0.2):
  return _idle_weight(env, jump_scale) * envs_mdp.action_rate_l2(env)


def gated_action_acc(env, jump_scale: float = 0.2):
  return _idle_weight(env, jump_scale) * envs_mdp.action_acc_l2(env)


def gated_leg_vel(env, jump_scale: float = 0.2):
  robot = env.scene["robot"]
  ids = robot.find_joints(T.LEG_JOINTS)[0]
  return _idle_weight(env, jump_scale) * (robot.data.joint_vel[:, ids] ** 2).sum(-1)


def smooth_env_cfg(play: bool = False, trigger_source: str = "mixed",
                   w_rate: float = -0.15, w_acc: float = -0.02, w_vel: float = -2e-3):
  cfg = perceived_env_cfg(play, trigger_source=trigger_source)
  cfg.rewards.pop("action_rate", None)
  cfg.rewards["action_rate_gated"] = RewardTermCfg(func=gated_action_rate, weight=w_rate)
  cfg.rewards["action_acc_gated"] = RewardTermCfg(func=gated_action_acc, weight=w_acc)
  cfg.rewards["leg_vel_gated"] = RewardTermCfg(func=gated_leg_vel, weight=w_vel)
  return cfg


# Weights chosen to keep traversal success while cutting chatter (strong weights lowered success).
MILD = dict(w_rate=-0.05, w_acc=-0.01, w_vel=-1e-3)


def smooth_ppo_cfg():
  p = T.ppo_cfg()
  p.actor.distribution_cfg["std_range"] = (0.05, 0.8)
  return p

