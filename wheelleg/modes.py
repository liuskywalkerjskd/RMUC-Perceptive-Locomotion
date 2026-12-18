"""Operator-level motion modes on top of the general locomotion policy.

Operator inputs (all in the world frame):  v_cmd (forward / backward speed), gimbal yaw target
phi_g, and a spin button. The policy still receives only its usual body-frame (vx, wz) command.

  FOLLOW (default)  the gimbal holds phi_g in the world; the chassis follows the gimbal yaw:
                      wz = clip(k_follow * wrap(phi_g - heading)),  vx = v_cmd
                    The chassis therefore drives toward the gimbal heading and steps / gaps are
                    taken by the normal traversal rule (chassis forward = gimbal forward).
  SPIN              the gimbal still holds phi_g in the world, the chassis spins at spin_rate
                    (sign chosen at entry) and translates along phi_g with the body-x component
                      vx = v_cmd * cos(heading - phi_g)
  RECOVER           the spin button was released: the chassis slows its rotation and returns to the
                    gimbal heading, gimbal target unchanged. Back in FOLLOW when |error| is small.

The gimbal yaw joint target is q + wrap(phi_g - heading - q) (so it never winds up) with velocity
feed-forward -wz, the same controller as wheelleg.spin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand


def _wrap(angle: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(angle), torch.cos(angle))

FOLLOW, SPIN, RECOVER = 0, 1, 2


@dataclass(kw_only=True)
class ModeCommandCfg(UniformVelocityCommandCfg):
  k_follow: float = 2.0            # chassis yaw-follow P gain (1/s)
  ki_follow: float = 1.2           # chassis yaw-follow I gain (1/s^2)
  kd_follow: float = 2.4           # chassis yaw-follow D gain (damping on err_dot = phi_dot - wz)
  kff_follow: float = 1.0          # gimbal angular velocity feedforward gain
  follow_int_max: float = 0.18     # anti-windup clamp on integral error (rad*s)
  yaw_assist: float = 0.0          # direct wheel-differential yaw-rate closed-loop assist (interactive driving)
  wz_follow_max: float = 2.0       # rad/s, same range as the traversal training commands
  spin_rate: float = 5.0           # rad/s, inside the trained 3-7 rad/s band
  spin_ramp: float = 4.0           # rad/s^2 acceleration limit of the spin command
  follow_ramp: float = 4.0         # independent slew limit for operator heading changes
  recover_done_deg: float = 8.0    # back in FOLLOW below this heading error
  v_max: float = 2.0
  stabilize_sensor: bool = False
  # Drop-off assist: when the perceived map shows a vertical drop ahead and the operator drives
  # forward, raise the speed command to edge_speed for edge_hold_s. The student lands drops of
  # 0.15-0.55 m only at >= ~2 m/s (it tips over when it rolls off slowly).
  edge_speed: float = 0.0          # 0 disables the assist
  edge_drop: float = 0.12          # m, fall between neighbouring known map columns
  edge_slope: float = 0.6          # fall / run; slopes (<= 0.45) are not edges
  edge_hold_s: float = 2.0
  edge_far: float = 1.3            # m, farthest map column used (the far columns show phantom drops)

  def build(self, env):
    return ModeCommand(self, env)


class ModeCommand(UniformVelocityCommand):
  """Command term driven by an operator (no random resampling); see the module docstring."""

  cfg: ModeCommandCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    n = self.num_envs
    self.mode = torch.zeros(n, dtype=torch.long, device=self.device)
    self.v_cmd = torch.zeros(n, device=self.device)
    self.phi_g = torch.zeros(n, device=self.device)         # gimbal yaw target, world frame
    self.prev_phi_g = torch.zeros(n, device=self.device)
    self.err_int = torch.zeros(n, device=self.device)
    self.sensor_yaw = self.phi_g.clone()
    self.spin_btn = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.spin_dir = torch.ones(n, device=self.device)
    self.wz_cmd = torch.zeros(n, device=self.device)
    self.is_spin = torch.zeros(n, dtype=torch.bool, device=self.device)   # compatibility with spin rewards
    self.gimbal_id = self.robot.find_joints(["gimbal_yaw_joint"])[0]
    self.time_left = torch.full((n,), 1e9, device=self.device)
    self.edge_t = torch.zeros(n, device=self.device)         # remaining assist time
    self.edge_seen = torch.zeros(n, dtype=torch.bool, device=self.device)

  # -- operator interface -------------------------------------------------------------
  def set_inputs(self, v_cmd=None, phi_g=None, spin=None, sensor_yaw=None):
    if v_cmd is not None:
      self.v_cmd[:] = torch.as_tensor(v_cmd, device=self.device).clamp(-self.cfg.v_max, self.cfg.v_max)
    if phi_g is not None:
      self.phi_g[:] = torch.as_tensor(phi_g, device=self.device)
    if sensor_yaw is not None or phi_g is not None:
      self.sensor_yaw[:] = self.phi_g if sensor_yaw is None else torch.as_tensor(sensor_yaw,device=self.device)
    if spin is not None:
      self.spin_btn[:] = torch.as_tensor(spin, device=self.device)

  def _detect_edge(self) -> torch.Tensor:
    """True where the perceived map ahead (x in 0.3..1.8 m, centre band) has a vertical drop."""
    sk = self._env.command_manager.get_term("skill")
    if not hasattr(sk, "perc"):
      return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    rel, known = sk.perc.delayed_map()
    kb = known[:, sk.band, :]
    kcol = kb.any(1)
    big = 1e3
    prof = torch.where(kb, rel[:, sk.band, :], torch.full_like(rel[:, sk.band, :], -big)).amax(1)
    nx = prof.shape[1]
    ar = torch.arange(nx, device=self.device)[None, :].expand(prof.shape[0], -1)
    last = torch.cummax(torch.where(kcol, ar, torch.full_like(ar, -1)), dim=1).values
    prev = torch.zeros_like(last)
    prev[:, 1:] = last[:, :-1]
    ok = kcol & (prev >= 0)
    fall = prof - prof.gather(1, prev.clamp(min=0))
    dx = float(sk.scan_x[1] - sk.scan_x[0])
    run = (ar - prev).clamp(min=1).float() * dx
    cols = ((sk.scan_x >= 0.3) & (sk.scan_x <= self.cfg.edge_far)).to(self.device)[None, :]
    edge = ok & cols & (fall < -self.cfg.edge_drop) & (fall / run < -self.cfg.edge_slope) & (run <= 0.5)
    # the far columns of the map are sparse and show phantom drops on gentle downhill slopes, so the
    # drop must be corroborated: the next known column after the edge is also clearly below the
    # level before it
    lvl = prof.gather(1, prev.clamp(min=0))
    after = torch.where(kcol[:, None, :].expand(-1, nx, -1) & (ar[:, None, :] > ar[:, :, None]),
                        prof[:, None, :], torch.full((prof.shape[0], nx, nx), big, device=self.device))
    second = after.min(2).values        # lowest known value strictly after this column (big if none)
    confirmed = (second < lvl - self.cfg.edge_drop) | (ar >= nx - 1)
    return (edge & confirmed).any(1)

  def _resample_command(self, env_ids):
    # operator driven: keep everything the operator set, only reset on episode start
    pass

  def reset(self, env_ids):
    extras = super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self.mode[env_ids] = FOLLOW
    self.wz_cmd[env_ids] = 0.0
    self.phi_g[env_ids] = self.robot.data.heading_w[env_ids]
    self.prev_phi_g[env_ids] = self.phi_g[env_ids]
    self.err_int[env_ids] = 0.0
    self.sensor_yaw[env_ids] = self.phi_g[env_ids]
    self.time_left[env_ids] = 1e9
    self.edge_t[env_ids] = 0.0
    return extras

  def _update_command(self, env_ids=None):
    c = self.cfg
    dt = self._env.step_dt
    head = self.robot.data.heading_w
    err = _wrap(self.phi_g - head)

    # ---- mode transitions -------------------------------------------------------------
    enter = self.spin_btn & (self.mode != SPIN)
    self.spin_dir = torch.where(enter, torch.where(err >= 0, 1.0, -1.0), self.spin_dir)
    self.mode = torch.where(enter, torch.full_like(self.mode, SPIN), self.mode)
    leave = ~self.spin_btn & (self.mode == SPIN)
    self.mode = torch.where(leave, torch.full_like(self.mode, RECOVER), self.mode)
    done = (self.mode == RECOVER) & (err.abs() < math.radians(c.recover_done_deg)) & \
           (self.robot.data.root_link_ang_vel_b[:, 2].abs() < 0.6)
    self.mode = torch.where(done, torch.full_like(self.mode, FOLLOW), self.mode)

    # ---- desired yaw rate (PID on gimbal error + gimbal rate feedforward) and forward speed ---
    self.phi_g = _wrap(self.phi_g)
    dphi = _wrap(self.phi_g - self.prev_phi_g)
    self.prev_phi_g.copy_(self.phi_g)
    # Ignore large discrete step jumps (>0.35 rad/step) in feedforward; pass smooth operator rotation
    phi_dot = torch.where(dphi.abs() <= 0.35, dphi / max(dt, 1e-4), torch.zeros_like(dphi)).clamp(-c.wz_follow_max, c.wz_follow_max)
    self.phi_dot = phi_dot
    wz_now = self.robot.data.root_link_ang_vel_b[:, 2]
    upright_ok = (-self.robot.data.projected_gravity_b[:, 2]) > 0.55
    in_follow = (self.mode == FOLLOW) & upright_ok
    # Zero-crossing anti-windup: clear integral immediately when error crosses zero to eliminate overshoot
    crossed = (err * self.err_int) < 0.0
    next_int = torch.where(crossed, torch.zeros_like(self.err_int), self.err_int + err * dt).clamp(-c.follow_int_max, c.follow_int_max)
    self.err_int = torch.where(in_follow, next_int, torch.zeros_like(self.err_int))
    follow_pid = c.k_follow * err + c.ki_follow * self.err_int + c.kd_follow * (phi_dot - wz_now) + c.kff_follow * phi_dot
    follow = follow_pid.clamp(-c.wz_follow_max, c.wz_follow_max)
    spin = self.spin_dir * c.spin_rate
    target = torch.where(self.mode == SPIN, spin, follow)
    # rate-limit so entering / leaving a spin is a ramp, not a step
    step = torch.where(self.mode==FOLLOW,c.follow_ramp,c.spin_ramp)*dt
    self.wz_cmd = self.wz_cmd + (target - self.wz_cmd).clamp(-step, step)
    # while recovering, never command a turn away from the gimbal heading
    rec = self.mode == RECOVER
    self.wz_cmd = torch.where(rec & (torch.sign(self.wz_cmd) != torch.sign(err)) & (self.wz_cmd.abs() < 1.0),
                              follow, self.wz_cmd)
    # body-x component of the world-frame speed command along the gimbal heading. In FOLLOW the
    # chassis is turning toward the gimbal, so do not drive away from it (clamp the cosine at 0).
    cosd = torch.cos(err)
    v_cmd = self.v_cmd
    if c.edge_speed > 0.0:
      fwd = (self.v_cmd > 0.2) & (self.mode == FOLLOW)
      self.edge_seen = self._detect_edge() & fwd
      self.edge_t = torch.where(self.edge_seen, torch.full_like(self.edge_t, c.edge_hold_s),
                                (self.edge_t - dt).clamp(min=0.0))
      v_cmd = torch.where(fwd & (self.edge_t > 0.0), torch.maximum(self.v_cmd, torch.full_like(self.v_cmd, c.edge_speed)),
                          self.v_cmd)
    vx = v_cmd * torch.where(self.mode == FOLLOW, cosd.clamp(min=0.0), cosd)

    self.vel_command_b[:, 0] = vx
    self.vel_command_b[:, 1] = 0.0
    self.vel_command_b[:, 2] = self.wz_cmd
    self.is_spin[:] = self.mode == SPIN
    self.is_standing_env[:] = False

    # ---- gimbal: hold phi_g in the world, never wind up ---------------------------------
    q = self.robot.data.joint_pos[:, self.gimbal_id][:, 0]
    if c.stabilize_sensor:
      d=self.robot.data;phi=self.sensor_yaw
      # The turret's X axis must be perpendicular to the horizontal side
      # vector, even when chassis X/Y are pitched or rolled. Differentiate
      # that constraint for the gyro feed-forward (stationary world heading).
      side=quat_apply_inverse(d.root_link_quat_w,torch.stack((-phi.sin(),phi.cos(),torch.zeros_like(phi)),1))
      x,y,z=side.unbind(1);wx,wy,wz=d.root_link_ang_vel_b.unbind(1)
      rate=(-wz+z*(x*wx+y*wy)/(x*x+y*y).clamp_min(.16)).clamp(-8.,8.)
      # Horizontal heading is ill-conditioned on the robot's side. Dampen
      # the hinge in that region; smoothly resume after self-righting.
      gain=((-d.projected_gravity_b[:,2]-.37)/.25).clamp(0.,1.)
      err=_wrap(torch.atan2(-x,y)-q)
      tgt=q+gain*(err+(dt*.5+.006)*rate).clamp(-.85,.85)
      self.robot.set_joint_position_target(tgt[:,None],joint_ids=self.gimbal_id)
      self.robot.set_joint_velocity_target((gain*rate)[:,None],joint_ids=self.gimbal_id)
      return
    tgt = q + _wrap(err - q)
    wz = self.robot.data.root_link_ang_vel_w[:, 2]
    self.robot.set_joint_position_target(tgt[:, None], joint_ids=self.gimbal_id)
    self.robot.set_joint_velocity_target((-wz)[:, None], joint_ids=self.gimbal_id)
