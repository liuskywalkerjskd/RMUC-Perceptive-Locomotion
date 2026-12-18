"""Privileged teacher env for the wheel-leg robot.

Blind, command-driven low-level policy. Commands: twist (vx, wz) + skill
(h_cmd, jump_dz, apex_gain, jump phase). Jumps are triggered by the command, never
discovered by the policy:
  * random jumps on open ground (skill variety),
  * oracle jumps from an exact forward height scan in front of steps and gaps
    (same idea as scutrobotlab step_up/jump_takeoff, but driven by the scan so it
    works on any terrain type),
  * an upward assist force during the push phase whose probability and size decay
    with training iterations (scutrobotlab jump_takeoff assist curriculum).
Jump rewards are active only inside the commanded jump phases (unlike the Fudan jump
config, which rewarded flight unconditionally and learned to hop all the time), and
unrequested flight on open ground is penalised.

Design choices:
  * actuators use the MJCF envelope (legs 40 Nm, kp 65, kd 2; wheels 5 Nm), not 4/2 Nm;
  * the 36 x 24 m hfield and the XML motors are removed from the robot spec;
  * initial joints come from the model keyframe (passive linkage joints consistent).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch

from mjlab.actuator import BuiltinPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains import config as tcfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

MJCF = os.environ.get("WL_MJCF", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "loco_scene.xml"))

LEG_JOINTS = ("Left_front_joint", "Left_rear_joint", "Right_front_joint", "Right_rear_joint")
WHEEL_JOINTS = ("Left_Wheel_joint", "Right_Wheel_joint")
WHEEL_BODIES = ("Left_Wheel_link", "Right_Wheel_link")
WHEEL_GEOMS = ("Left_Wheel_joint_collision", "Right_Wheel_joint_collision")
NON_WHEEL_BODIES = r"^(base_link|Left_front.*|Left_rear.*|Right_front.*|Right_rear.*)$"
ROBOT_MASS_KG = 19.3
G = 9.81

# Forward height scan: grid centred on a site 0.6 m ahead of / 0.6 m above base_link.
SCAN_SITE = (0.6, 0.0, 0.6)
SCAN_SIZE = (2.4, 0.8)
SCAN_RES = 0.1
SCAN_MAX = 3.0

# Jump phases.
IDLE, CROUCH, PUSH, FLIGHT, LAND = 0, 1, 2, 3, 4


def _scan_axes():
  """Replicates GridPatternCfg.generate_rays ordering (meshgrid indexing='xy')."""
  sx, sy = SCAN_SIZE
  xs = torch.arange(-sx / 2, sx / 2 + SCAN_RES * 0.5, SCAN_RES, dtype=torch.float32)
  ys = torch.arange(-sy / 2, sy / 2 + SCAN_RES * 0.5, SCAN_RES, dtype=torch.float32)
  return xs + SCAN_SITE[0], ys  # x relative to base_link origin


# ---------------------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------------------

def _base_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(MJCF)
  # Hardware hips are continuous. Opt in while revalidating existing checkpoints,
  # which were trained with the legacy XML stops. Passive knee limits are retained.
  if os.environ.get("WL_CONTINUOUS_HIPS", "0") == "1":
    for name in LEG_JOINTS:
      spec.joint(name).limited = False
  for g in list(spec.geoms):
    if g.name == "terrain":
      spec.delete(g)
  for h in list(spec.hfields):
    spec.delete(h)
  for a in list(spec.actuators):  # XML torque motors; mjlab adds its own PD actuators
    spec.delete(a)
  return spec


# Hand-fitted chassis collision boxes in base_link frame, from the base mesh vertex
# distribution (lower slab bottom is ~8 cm above ground at the 0.31 m keyframe stance).
BASE_BOXES = (
  # (center xyz, half sizes xyz). Split into small boxes: mujoco_warp selects heightfield
  # cells by the geom's bounding-sphere radius and drops prisms beyond 50 per pair, so one
  # large chassis box (rbound ~0.38 m) overflowed even while standing.
  # lower chassis slab, x in [-0.31, 0.27], y +-0.11, z in [-0.227, -0.10]
  ((-0.165, 0.0, -0.164), (0.145, 0.110, 0.064)),
  ((0.125, 0.0, -0.164), (0.145, 0.110, 0.064)),
  # upper body, x in [-0.27, 0.22], y +-0.18, z in [-0.10, 0.24]
  ((-0.1475, 0.09, 0.070), (0.1225, 0.090, 0.170)),
  ((-0.1475, -0.09, 0.070), (0.1225, 0.090, 0.170)),
  ((0.0975, 0.09, 0.070), (0.1225, 0.090, 0.170)),
  ((0.0975, -0.09, 0.070), (0.1225, 0.090, 0.170)),
)


# Display-only gimbal split. The CAD base_link.STL has the gimbal turret fused into the chassis,
# so the turret was drawn rigidly on the chassis and spun with it, although gimbal_yaw_joint holds a
# world heading. assets/meshes_split/ holds the mesh cut at z = 0.02 m in base_link (chassis top
# plate ~0.01 m): base_chassis.STL stays on base_link, gimbal_turret.STL is re-expressed in the
# gimbal_yaw frame (pos 0 0 0.09) and attached to that body. Visual group 1, no collision, mass 0:
# the explicit <inertial> of both bodies, the collision boxes and all ray sensors (groups 0/2/3) are
# unchanged, so physics and trained policies are not affected.
_SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "meshes_split")


def _split_gimbal_visual(spec: mujoco.MjSpec) -> None:
  chassis = os.path.join(_SPLIT_DIR, "base_chassis.STL")
  turret = os.path.join(_SPLIT_DIR, "gimbal_turret.STL")
  if not (os.path.exists(chassis) and os.path.exists(turret)):
    return
  spec.add_mesh(name="base_chassis", file=chassis)
  spec.add_mesh(name="gimbal_turret", file=turret)
  for g in spec.body("base_link").geoms:
    if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname == "base_link":
      g.meshname = "base_chassis"
  spec.body("gimbal_yaw").add_geom(
    name="gimbal_turret_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="gimbal_turret",
    group=1, contype=0, conaffinity=0, mass=0.0, rgba=[0.86, 0.86, 0.88, 1.0],
  )


def _spec() -> mujoco.MjSpec:
  """Robot-only spec with primitive collision geometry.

  The convex hulls of the CAD meshes (base hull is 0.47 x 0.57 x 0.56 m and reaches the
  ground) overflowed MuJoCo's per-pair contact buffer against heightfields and dominated
  step time. Meshes stay for display only; collision uses the wheel cylinders and two
  chassis boxes. Leg links do not collide (documented simplification).
  """
  spec = _base_spec()
  _split_gimbal_visual(spec)
  for g in spec.geoms:
    if g.type == mujoco.mjtGeom.mjGEOM_MESH:
      g.contype = 0
      g.conaffinity = 0
  base = spec.body("base_link")
  for i, (c, h) in enumerate(BASE_BOXES):
    base.add_geom(
      name=f"base_col{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(h), pos=list(c),
      contype=1, conaffinity=0, group=3, density=0.0, rgba=[0.8, 0.2, 0.2, 0.0],
    )
  base.add_site(name="fwd_scan", pos=list(SCAN_SITE), size=[0.01, 0.01, 0.01])
  return spec


LEG_ACT = BuiltinPdActuatorCfg(
  target_names_expr=LEG_JOINTS, stiffness=65.0, damping=2.0, effort_limit=40.0
)
WHEEL_ACT = BuiltinPdActuatorCfg(
  target_names_expr=WHEEL_JOINTS, stiffness=0.0, damping=1.0, effort_limit=5.0
)
# Gimbal yaw is not commanded; hold it at its default with a weak PD.
GIMBAL_ACT = BuiltinPdActuatorCfg(
  target_names_expr=("gimbal_yaw_joint",), stiffness=8.0, damping=0.5, effort_limit=2.0
)


def _keyframe_joint_pos() -> dict[str, float]:
  """Hinge-joint angles of the model keyframe, as plain floats.

  Passing joint_pos=None makes mjlab keep the keyframe as float64, which then clashes with
  the float32 position-target buffer; an explicit dict keeps the consistent linkage pose.
  """
  m = _spec().compile()
  out = {}
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
      out[m.joint(j).name] = float(m.key_qpos[0][m.jnt_qposadr[j]])
  return out


def _robot() -> EntityCfg:
  return EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.31), joint_pos=_keyframe_joint_pos()),
    articulation=EntityArticulationInfoCfg(actuators=(LEG_ACT, WHEEL_ACT, GIMBAL_ACT)),
  )


# ---------------------------------------------------------------------------------------
# Terrain: concentric ring gaps (stock mjlab has no gap terrain)
# ---------------------------------------------------------------------------------------

@dataclass(kw_only=True)
class RingGapTerrainCfg(SubTerrainCfg):
  gap_range: tuple[float, float] = (0.10, 0.45)
  ring_width: float = 0.9
  platform_width: float = 2.5
  pit_depth: float = 0.5

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    gap = self.gap_range[0] + difficulty * (self.gap_range[1] - self.gap_range[0])
    sx, sy = self.size
    cx, cy = sx / 2, sy / 2
    hd = self.pit_depth / 2
    box = mujoco.mjtGeom.mjGEOM_BOX
    geoms = []
    # pit floor
    geoms.append(body.add_geom(type=box, size=(sx / 2, sy / 2, 0.05), pos=(cx, cy, -self.pit_depth - 0.05)))
    half = self.platform_width / 2
    geoms.append(body.add_geom(type=box, size=(half, half, hd), pos=(cx, cy, -hd)))
    inner = half + gap
    lim = min(sx, sy) / 2

    def frame(a, b):  # square frame between half-widths a < b
      w = (b - a) / 2
      m = (a + b) / 2
      out = [
        body.add_geom(type=box, size=(b, w, hd), pos=(cx, cy + m, -hd)),
        body.add_geom(type=box, size=(b, w, hd), pos=(cx, cy - m, -hd)),
        body.add_geom(type=box, size=(w, a, hd), pos=(cx + m, cy, -hd)),
        body.add_geom(type=box, size=(w, a, hd), pos=(cx - m, cy, -hd)),
      ]
      return out

    while inner + self.ring_width < lim - 0.3:
      geoms += frame(inner, inner + self.ring_width)
      inner = inner + self.ring_width + gap
    if inner < lim:
      geoms += frame(inner, lim)  # flush border so neighbouring tiles join
    col = (0.45, 0.42, 0.38, 1.0)
    return TerrainOutput(
      origin=np.array([cx, cy, 0.0]),
      geometries=[TerrainGeometry(geom=g, color=col) for g in geoms],
    )


# Heightfield cell size. With the split chassis boxes (rbound <= 0.23 m) a 0.15 m grid keeps
# every geom-hfield pair under mujoco_warp's 50-prism limit.
HF_RES = 0.15


def _terrain_generator_base() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(10.0, 10.0),
    border_width=10.0,
    num_rows=10,
    num_cols=16,
    curriculum=True,
    sub_terrains={
      "flat": tcfg.flat(proportion=0.10),
      "rough": tcfg.random_rough(proportion=0.10, noise_range=(0.0, 0.05), horizontal_scale=HF_RES),
      "wave": tcfg.wave_terrain(proportion=0.10, amplitude_range=(0.0, 0.15), horizontal_scale=HF_RES),
      "slope_up": tcfg.hf_pyramid_slope_inv(proportion=0.10, slope_range=(0.0, 0.45), horizontal_scale=HF_RES),
      "slope_down": tcfg.hf_pyramid_slope(proportion=0.05, slope_range=(0.0, 0.45), horizontal_scale=HF_RES),
      "steps_up": tcfg.pyramid_stairs_inv(
        proportion=0.25, step_height_range=(0.04, 0.20), step_width=1.0,
        platform_width=2.0, border_width=0.5,
      ),
      "steps_down": tcfg.pyramid_stairs(
        proportion=0.10, step_height_range=(0.04, 0.20), step_width=1.0,
        platform_width=2.0, border_width=0.5,
      ),
      "gaps": RingGapTerrainCfg(proportion=0.20, gap_range=(0.10, 0.45)),
    },
    add_lights=True,
  )


# WL_HIGH=1 adds taller steps and thin walls (up to ~0.40 m, the field has 0.22-0.45 m risers and
# low barriers) and raises the step height the trigger rule accepts. Default off: the released
# policy was trained without them.
HIGH = os.environ.get("WL_HIGH", "0") == "1"
STEP_DZ_MAX = 0.42 if HIGH else 0.30
# WL_LOW_SPEED=1: more low-speed forward commands (see LowSpeedTwistCfg)
LOW_SPEED = os.environ.get("WL_LOW_SPEED", "0") == "1"


def _terrain_generator_high() -> TerrainGeneratorCfg:
  from wheelleg.ledge import WallRingTerrainCfg
  gen = _terrain_generator_base()
  gen.sub_terrains["steps_high"] = tcfg.pyramid_stairs_inv(
    proportion=0.15, step_height_range=(0.16, 0.38), step_width=1.0, platform_width=2.0, border_width=0.5,
  )
  gen.sub_terrains["wall_ring"] = WallRingTerrainCfg(proportion=0.15)
  return gen


@dataclass(kw_only=True)
class LowSpeedTwistCfg(UniformVelocityCommandCfg):
  """Uniform twist command where a share of the forward-only envs is drawn from a LOW speed range.

  Low-speed step climbing was the weakest case of the released policy (the robot arrives with no
  momentum and hops in place), but speeds of 0.3-1.0 m/s are only ~20 % of the uniform range."""
  low_prob: float = 0.5
  low_range: tuple[float, float] = (0.3, 1.0)

  def build(self, env):
    return LowSpeedTwist(self, env)


class LowSpeedTwist(UniformVelocityCommand):
  cfg: LowSpeedTwistCfg

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    low = self.is_forward_env[env_ids] & (torch.rand(len(env_ids), device=self.device) < self.cfg.low_prob)
    ids = env_ids[low]
    if len(ids):
      v = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.low_range)
      self.vel_command_b[ids, 0] = v
      self.vel_command_w[ids, 0] = v


def _terrain_generator() -> TerrainGeneratorCfg:
  return _terrain_generator_high() if HIGH else _terrain_generator_base()


# ---------------------------------------------------------------------------------------
# Skill command: leg height + jump state machine + oracle trigger + assist force
# ---------------------------------------------------------------------------------------

@dataclass(kw_only=True)
class SkillCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  twist_name: str = "twist"
  scan_name: str = "fwd_scan"
  wheel_contact_name: str = "wheel_contact"
  height_range: tuple[float, float] = (0.25, 0.33)
  random_jump_rate: float = 0.10       # per second, open ground only
  random_apex_range: tuple[float, float] = (0.06, 0.20)
  oracle: bool = True
  t_crouch: float = 0.12
  t_push: float = 0.15
  t_land: float = 0.30
  cooldown_s: float = 0.6
  step_clearance: float = 0.10
  step_dz_range: tuple[float, float] = field(default_factory=lambda: (0.06, STEP_DZ_MAX))
  gap_width_range: tuple[float, float] = (0.08, 0.70)
  assist_prob: tuple[float, float] = (0.8, 0.0)
  assist_iters: tuple[int, int] = field(default_factory=lambda: (0, int(os.environ.get("WL_ASSIST_END", "2000"))))
  assist_accel: float = 14.0           # m/s^2 at full scale (upward, push phase)
  steps_per_iter: int = 24

  def build(self, env: ManagerBasedRlEnv) -> "SkillCommand":
    return SkillCommand(self, env)


class SkillCommand(CommandTerm):
  cfg: SkillCommandCfg

  def __init__(self, cfg: SkillCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self.robot = env.scene[cfg.entity_name]
    self.base_id = self.robot.find_bodies(("base_link",))[0][0]
    xs, ys = _scan_axes()
    self.scan_x = xs.to(dev)
    self.nx, self.ny = len(xs), len(ys)
    self.band = (ys.abs() <= 0.21).to(dev)
    self.under = ((self.scan_x >= -0.12) & (self.scan_x <= 0.12))
    self.ahead = self.scan_x >= 0.15
    self.h_cmd = torch.zeros(n, device=dev)
    self.dz = torch.zeros(n, device=dev)
    self.apex = torch.zeros(n, device=dev)
    self.vz_ref = torch.zeros(n, device=dev)
    self.t_flight = torch.zeros(n, device=dev)
    self.phase = torch.zeros(n, dtype=torch.long, device=dev)
    self.t_phase = torch.zeros(n, device=dev)
    self.cooldown = torch.zeros(n, device=dev)
    self.z_takeoff = torch.zeros(n, device=dev)
    self.assist = torch.zeros(n, dtype=torch.bool, device=dev)
    self.air_time = torch.zeros(n, device=dev)
    # state shared with rewards (refreshed every step)
    self.ground_z = torch.zeros(n, device=dev)
    self.base_h = torch.full((n,), 0.28, device=dev)
    self.wheel_air = torch.zeros(n, dtype=torch.bool, device=dev)
    self.feature_near = torch.zeros(n, dtype=torch.bool, device=dev)
    self._cmd = torch.zeros(n, 8, device=dev)
    self.metrics["jumps"] = torch.zeros(n, device=dev)
    self.metrics["oracle_jumps"] = torch.zeros(n, device=dev)
    self.metrics["assisted"] = torch.zeros(n, device=dev)

  @property
  def command(self) -> torch.Tensor:
    c = self._cmd
    c[:, 0] = self.h_cmd
    c[:, 1] = self.dz
    c[:, 2] = self.apex
    c[:, 3:7] = 0.0
    act = self.phase > IDLE
    idx = (self.phase - 1).clamp(min=0)
    c[:, 3:7].scatter_(1, idx.unsqueeze(1), act.float().unsqueeze(1))
    dur = self._phase_duration()
    c[:, 7] = torch.where(act, (self.t_phase / dur).clamp(0, 1), torch.zeros_like(self.t_phase))
    return c

  def _phase_duration(self):
    c = self.cfg
    d = torch.full_like(self.t_phase, 1.0)
    d = torch.where(self.phase == CROUCH, torch.full_like(d, c.t_crouch), d)
    d = torch.where(self.phase == PUSH, torch.full_like(d, c.t_push), d)
    d = torch.where(self.phase == FLIGHT, self.t_flight, d)
    d = torch.where(self.phase == LAND, torch.full_like(d, c.t_land), d)
    return d

  def iteration(self) -> int:
    # WL_ITER_OFFSET: iterations already trained before a resume (the env step counter
    # restarts at 0 in a new process, which would otherwise restart the assist schedule).
    return int(self._env.common_step_counter // self.cfg.steps_per_iter) + int(
      os.environ.get("WL_ITER_OFFSET", "0"))

  def _assist_schedule(self):
    c = self.cfg
    i0, i1 = c.assist_iters
    p = min(max((self.iteration() - i0) / max(i1 - i0, 1), 0.0), 1.0)
    prob = c.assist_prob[0] + (c.assist_prob[1] - c.assist_prob[0]) * p
    return prob, 1.0 - p

  # -- command interface --------------------------------------------------------------
  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.h_cmd[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.height_range)

  def reset(self, env_ids):
    extras = super().reset(env_ids)
    self.phase[env_ids] = IDLE
    self.t_phase[env_ids] = 0.0
    self.cooldown[env_ids] = 0.5
    self.dz[env_ids] = 0.0
    self.apex[env_ids] = 0.0
    self.assist[env_ids] = False
    self.air_time[env_ids] = 0.0
    return extras

  def _start_jump(self, ids, dz, apex):
    c = self.cfg
    self.phase[ids] = CROUCH
    self.t_phase[ids] = 0.0
    self.dz[ids] = dz
    self.apex[ids] = apex
    self.vz_ref[ids] = torch.sqrt(2 * G * apex)
    down = (apex - dz).clamp(min=0.02)
    self.t_flight[ids] = (self.vz_ref[ids] / G + torch.sqrt(2 * down / G)).clamp(0.15, 0.8)
    prob, _ = self._assist_schedule()
    self.assist[ids] = torch.rand(len(ids), device=self.device) < prob
    self.metrics["jumps"][ids] += 1.0
    self.metrics["assisted"][ids] += self.assist[ids].float()

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    c = self.cfg
    env = self._env
    dt = env.step_dt if env_ids is None else 0.0
    n = self.num_envs

    # ---- terrain profile from the exact forward scan --------------------------------
    scan = env.scene[c.scan_name].data
    hz = scan.hit_pos_w[..., 2].clone()
    hz[scan.distances < 0] = -10.0
    grid = hz.view(n, self.ny, self.nx)
    prof = grid[:, self.band, :].amax(dim=1)                    # (n, nx) world z
    gz = prof[:, self.under].mean(dim=1)
    self.ground_z = gz
    base_z = self.robot.data.root_link_pos_w[:, 2]
    self.base_h = base_z - gz
    rel = prof - gz[:, None]

    found = env.scene[c.wheel_contact_name].data.found
    self.wheel_air = (found <= 0).all(dim=-1)
    self.air_time = torch.where(self.wheel_air, self.air_time + dt, torch.zeros_like(self.air_time))

    # ---- advance the phase machine ---------------------------------------------------
    self.t_phase += dt
    self.cooldown = (self.cooldown - dt).clamp(min=0.0)
    dur = self._phase_duration()
    done = (self.phase > IDLE) & (self.t_phase >= dur)
    nxt = torch.where(done, (self.phase + 1) % 5, self.phase)
    entering_flight = done & (self.phase == PUSH)
    self.z_takeoff = torch.where(entering_flight, base_z, self.z_takeoff)
    finished = done & (self.phase == LAND)
    self.cooldown = torch.where(finished, torch.full_like(self.cooldown, c.cooldown_s), self.cooldown)
    self.dz = torch.where(finished, torch.zeros_like(self.dz), self.dz)
    self.apex = torch.where(finished, torch.zeros_like(self.apex), self.apex)
    self.phase = nxt
    self.t_phase = torch.where(done, torch.zeros_like(self.t_phase), self.t_phase)

    # ---- triggers ------------------------------------------------------------------
    if env_ids is None:
      ahead = self.ahead[None, :]
      ax = self.scan_x[None, :].expand(n, -1)
      big = 1e3
      up = (rel > 0.05) & ahead
      has_up = up.any(1)
      i_up = up.float().argmax(1)
      d_up = torch.where(has_up, ax.gather(1, i_up[:, None])[:, 0] - 0.06, torch.full_like(gz, big))
      win = (torch.arange(self.nx, device=self.device)[None, :] >= i_up[:, None]) & (
        torch.arange(self.nx, device=self.device)[None, :] < i_up[:, None] + 4)
      dz_up = torch.where(win, rel, torch.full_like(rel, -big)).amax(1)

      low = (rel < -0.15) & ahead
      has_gap = low.any(1)
      i_gap = low.float().argmax(1)
      after = torch.arange(self.nx, device=self.device)[None, :] > i_gap[:, None]
      hi = (~low) & after & ahead
      i_end = torch.where(hi.any(1), hi.float().argmax(1), torch.full_like(i_gap, self.nx - 1))
      gap_w = (i_end - i_gap).float() * SCAN_RES
      d_gap = torch.where(has_gap, ax.gather(1, i_gap[:, None])[:, 0] - 0.06, torch.full_like(gz, big))
      dz_far = rel.gather(1, i_end[:, None])[:, 0].clamp(min=0.0)

      self.feature_near = (d_up < 1.2) | (d_gap < 1.2)
      vx = self.robot.data.root_link_lin_vel_b[:, 0].clamp(min=0.0)
      vcmd = env.command_manager.get_command(c.twist_name)[:, 0]
      lead = vx * (c.t_crouch + c.t_push)
      ready = (self.phase == IDLE) & (self.cooldown <= 0.0) & (~self.wheel_air)

      if c.oracle:
        step_ok = has_up & (dz_up >= c.step_dz_range[0]) & (dz_up <= c.step_dz_range[1])
        step_go = ready & (vcmd > 0.2) & step_ok & (d_up <= lead + 0.12) & (d_up > -0.05)
        gap_ok = has_gap & (gap_w >= c.gap_width_range[0]) & (gap_w <= c.gap_width_range[1])
        gap_go = ready & (vcmd > 0.3) & gap_ok & (d_gap <= lead + 0.05) & ~step_go
        ids = step_go.nonzero().flatten()
        if len(ids):
          dz = dz_up[ids]
          self._start_jump(ids, dz, dz + c.step_clearance)
          self.metrics["oracle_jumps"][ids] += 1.0
        ids = gap_go.nonzero().flatten()
        if len(ids):
          self._start_jump(ids, dz_far[ids], 0.08 + 0.25 * gap_w[ids] + dz_far[ids])
          self.metrics["oracle_jumps"][ids] += 1.0
        ready = ready & ~step_go & ~gap_go

      rnd = ready & ~self.feature_near & (torch.rand(n, device=self.device) < c.random_jump_rate * dt)
      ids = rnd.nonzero().flatten()
      if len(ids):
        apex = torch.empty(len(ids), device=self.device).uniform_(*c.random_apex_range)
        self._start_jump(ids, torch.zeros_like(apex), apex)

    # ---- assist force (push phase only) ----------------------------------------------
    _, scale = self._assist_schedule()
    on = (self.phase == PUSH) & self.assist
    fz = on.float() * ROBOT_MASS_KG * c.assist_accel * scale
    forces = torch.zeros(n, 1, 3, device=self.device)
    forces[:, 0, 2] = fz
    self.robot.write_external_wrench_to_sim(forces, torch.zeros_like(forces), body_ids=[self.base_id])


def _skill(env) -> SkillCommand:
  return env.command_manager.get_term("skill")


# ---------------------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------------------

def _twist(env):
  return env.command_manager.get_command("twist")


def track_vx(env) -> torch.Tensor:
  cmd = _twist(env)[:, 0]
  vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
  std = 0.25 + 0.2 * cmd.abs()
  return torch.exp(-((vx - cmd) / std) ** 2)


def track_vx_sq(env) -> torch.Tensor:
  cmd = _twist(env)[:, 0]
  vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
  return ((vx - cmd) ** 2).clamp(max=4.0)


def track_wz(env) -> torch.Tensor:
  cmd = _twist(env)[:, 2]
  wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return torch.exp(-((wz - cmd) ** 2) / 0.5)


def track_wz_sq(env) -> torch.Tensor:
  cmd = _twist(env)[:, 2]
  wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return ((wz - cmd) ** 2).clamp(max=9.0)


def lin_vel_y_sq(env) -> torch.Tensor:
  return env.scene["robot"].data.root_link_lin_vel_b[:, 1] ** 2


def lin_vel_z_idle(env) -> torch.Tensor:
  s = _skill(env)
  return (s.phase == IDLE).float() * env.scene["robot"].data.root_link_lin_vel_b[:, 2] ** 2


def height_track(env) -> torch.Tensor:
  s = _skill(env)
  return (s.phase == IDLE).float() * torch.exp(-((s.base_h - s.h_cmd) / 0.03) ** 2)


def height_track_sq(env) -> torch.Tensor:
  s = _skill(env)
  return (s.phase == IDLE).float() * ((s.base_h - s.h_cmd) ** 2).clamp(max=0.1)


def orientation(env, jump_scale: float = 0.25) -> torch.Tensor:
  s = _skill(env)
  g = env.scene["robot"].data.projected_gravity_b
  w = torch.where(s.phase == IDLE, torch.ones_like(s.h_cmd), torch.full_like(s.h_cmd, jump_scale))
  return w * (g[:, 0] ** 2 + g[:, 1] ** 2)


def ang_vel_xy(env) -> torch.Tensor:
  w = env.scene["robot"].data.root_link_ang_vel_b
  return w[:, 0] ** 2 + w[:, 1] ** 2


def body_collision(env, sensor_name: str = "body_contact") -> torch.Tensor:
  found = env.scene[sensor_name].data.found
  return (found > 0).float().sum(dim=-1)


def jump_crouch(env) -> torch.Tensor:
  s = _skill(env)
  target = (s.h_cmd - 0.05).clamp(min=0.23)
  return (s.phase == CROUCH).float() * torch.exp(-((s.base_h - target).clamp(min=0.0) / 0.03) ** 2)


def jump_push(env) -> torch.Tensor:
  """Upward velocity toward the reference take-off speed (push and early flight)."""
  s = _skill(env)
  vz = env.scene["robot"].data.root_link_lin_vel_w[:, 2]
  early_flight = (s.phase == FLIGHT) & (s.t_phase < 0.4 * s.t_flight)
  on = (s.phase == PUSH) | early_flight
  return on.float() * (vz / s.vz_ref.clamp(min=0.5)).clamp(0.0, 1.2)


def jump_height(env) -> torch.Tensor:
  """Flight: base height above take-off must not fall below the ballistic reference."""
  s = _skill(env)
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - s.z_takeoff
  t = s.t_phase
  zref = (s.vz_ref * t - 0.5 * G * t * t).clamp(min=0.0)
  zref = torch.maximum(zref, torch.where(t > s.vz_ref / G, s.dz, torch.zeros_like(zref)))
  short = (zref - z).clamp(min=0.0)
  return (s.phase == FLIGHT).float() * torch.exp(-(short / 0.05) ** 2)


def jump_airborne(env) -> torch.Tensor:
  s = _skill(env)
  return ((s.phase == FLIGHT) & s.wheel_air).float()


def jump_land(env) -> torch.Tensor:
  """Landing: wheels down, upright, height recovering toward h_cmd."""
  s = _skill(env)
  up = -env.scene["robot"].data.projected_gravity_b[:, 2]
  ok = (~s.wheel_air).float() * up.clamp(min=0.0) * torch.exp(-((s.base_h - s.h_cmd) / 0.06) ** 2)
  return (s.phase == LAND).float() * ok


def unrequested_air(env) -> torch.Tensor:
  s = _skill(env)
  return ((s.phase == IDLE) & (s.air_time > 0.15)).float()


# ---------------------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------------------

def sustained_overturn(env, up_threshold: float = 0.17, sustain_s: float = 0.5) -> torch.Tensor:
  g = env.scene["robot"].data.projected_gravity_b
  bad = (-g[:, 2]) < up_threshold
  if not hasattr(env, "_ovt_steps"):
    env._ovt_steps = torch.zeros(env.num_envs, device=env.device)
  env._ovt_steps = torch.where(bad, env._ovt_steps + 1.0, torch.zeros_like(env._ovt_steps))
  return env._ovt_steps >= sustain_s / env.step_dt


# ---------------------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------------------

def base_height_obs(env) -> torch.Tensor:
  return _skill(env).base_h.unsqueeze(-1)


def wheel_contact_obs(env) -> torch.Tensor:
  return (env.scene["wheel_contact"].data.found > 0).float()


def _obs_terms(noise: bool) -> dict:
  def nz(lo):
    return Unoise(n_min=-lo, n_max=lo) if noise else None

  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  wheels = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)
  return {
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, noise=nz(0.2)),
    "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity, noise=nz(0.05)),
    "leg_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel, params={"asset_cfg": legs}, noise=nz(0.01)),
    "leg_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": legs}, noise=nz(1.0), scale=0.1),
    "wheel_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": wheels}, noise=nz(0.5), scale=0.05),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
    "twist": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"}),
    "skill": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "skill"}),
  }


# ---------------------------------------------------------------------------------------
# Env config
# ---------------------------------------------------------------------------------------

def skill_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  fwd_scan = RayCastSensorCfg(
    name="fwd_scan",
    frame=ObjRef(type="site", name="fwd_scan", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=SCAN_SIZE, resolution=SCAN_RES),
    max_distance=SCAN_MAX,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  wheel_contact = ContactSensorCfg(
    name="wheel_contact",
    primary=ContactMatch(mode="body", pattern=WHEEL_BODIES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  body_contact = ContactSensorCfg(
    name="body_contact",
    primary=ContactMatch(mode="body", pattern=NON_WHEEL_BODIES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  actor = ObservationGroupCfg(terms=_obs_terms(True), concatenate_terms=True, enable_corruption=True, history_length=6)
  critic_terms = _obs_terms(False)
  critic_terms.update({
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_height": ObservationTermCfg(func=base_height_obs),
    "wheel_contact": ObservationTermCfg(func=wheel_contact_obs),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan, params={"sensor_name": "fwd_scan"}, scale=1.0 / SCAN_MAX
    ),
  })
  critic = ObservationGroupCfg(terms=critic_terms, concatenate_terms=True, enable_corruption=False)

  actions = {
    "leg_pos": JointPositionActionCfg(
      entity_name="robot", actuator_names=LEG_JOINTS, scale=0.8, use_default_offset=True
    ),
    # Right wheel axis is -Y in the world: negate its scale so +1 is forward on both.
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot", actuator_names=WHEEL_JOINTS,
      scale={"Left_Wheel_joint": 35.0, "Right_Wheel_joint": -35.0},
    ),
  }

  commands = {
    "twist": (LowSpeedTwistCfg if LOW_SPEED else UniformVelocityCommandCfg)(
      entity_name="robot",
      resampling_time_range=(4.0, 8.0),
      rel_standing_envs=0.05,
      rel_heading_envs=0.0,
      rel_forward_envs=0.6 if LOW_SPEED else 0.4,
      heading_command=False,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.6, 3.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-2.0, 2.0),
      ),
    ),
    "skill": SkillCommandCfg(resampling_time_range=(4.0, 8.0), oracle=True),
  }

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform, mode="reset",
      params={"pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (0.0, 0.02), "yaw": (-3.14, 3.14)},
              "velocity_range": {}},
    ),
    "wheel_friction": EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS), "operation": "abs",
              "ranges": (0.5, 1.25), "shared_random": True},
    ),
    "base_mass": EventTermCfg(
      mode="startup", func=dr.body_mass,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)), "operation": "scale",
              "ranges": (0.85, 1.15)},
    ),
    "base_com": EventTermCfg(
      mode="startup", func=dr.body_com_offset,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)), "operation": "add",
              "ranges": {0: (-0.02, 0.02), 1: (-0.015, 0.015), 2: (-0.02, 0.02)}},
    ),
    "leg_pd": EventTermCfg(
      mode="startup", func=dr.pd_gains,
      # All actuators (legs, wheel velocity loops, gimbal); BuiltinPd actuator names carry
      # _pd_pos/_pd_vel suffixes, so a per-joint filter does not resolve here.
      params={"asset_cfg": SceneEntityCfg("robot"),
              "kp_range": (0.85, 1.15), "kd_range": (0.8, 1.2), "operation": "scale"},
    ),
    "encoder_bias": EventTermCfg(
      mode="startup", func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS), "bias_range": (-0.01, 0.01)},
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(3.0, 6.0),
      params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.3, 0.3), "yaw": (-0.5, 0.5)}},
    ),
  }

  R = RewardTermCfg
  rewards = {
    # tracking (exp positive + squared negative, scutrobotlab-style pairs)
    "track_vx": R(func=track_vx, weight=1.5),
    "track_vx_sq": R(func=track_vx_sq, weight=-0.3),
    "track_wz": R(func=track_wz, weight=0.8),
    "track_wz_sq": R(func=track_wz_sq, weight=-0.1),
    "height": R(func=height_track, weight=0.6),
    "height_sq": R(func=height_track_sq, weight=-20.0),
    # posture / smoothness
    "lin_vel_y": R(func=lin_vel_y_sq, weight=-0.5),
    "lin_vel_z_idle": R(func=lin_vel_z_idle, weight=-0.3),
    "orientation": R(func=orientation, weight=-8.0),
    "ang_vel_xy": R(func=ang_vel_xy, weight=-0.05),
    "action_rate": R(func=envs_mdp.action_rate_l2, weight=-0.01),
    "leg_torques": R(func=envs_mdp.joint_torques_l2, weight=-1e-5,
                     params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)}),
    "leg_limits": R(func=envs_mdp.joint_pos_limits, weight=-2.0,
                    params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)}),
    "body_collision": R(func=body_collision, weight=-1.0),
    # jump (active only inside commanded phases)
    "jump_crouch": R(func=jump_crouch, weight=1.0),
    "jump_push": R(func=jump_push, weight=4.0),
    "jump_height": R(func=jump_height, weight=3.0),
    "jump_airborne": R(func=jump_airborne, weight=1.0),
    "jump_land": R(func=jump_land, weight=2.0),
    "unrequested_air": R(func=unrequested_air, weight=-1.0),
    # failure
    "terminated": R(func=envs_mdp.is_terminated, weight=-200.0),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "overturn": TerminationTermCfg(func=sustained_overturn),
    # Reset only the environment with a diverged physics state.
    "nan": TerminationTermCfg(func=envs_mdp.nan_detection),
    "out_of_terrain_bounds": TerminationTermCfg(func=mdp.out_of_terrain_bounds, time_out=True),
  }

  curriculum = {
    "terrain_levels": CurriculumTermCfg(func=mdp.terrain_levels_vel, params={"command_name": "twist"}),
  }

  gen = _terrain_generator()
  if play:
    gen.curriculum = False
    gen.num_rows = 5
    gen.num_cols = 8

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="generator", terrain_generator=gen, max_init_terrain_level=2),
      entities={"robot": _robot()},
      sensors=(fwd_scan, wheel_contact, body_contact),
      num_envs=1,
      extent=2.0,
    ),
    observations={"actor": actor, "critic": critic},
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="base_link",
      distance=2.5, elevation=-10.0, azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=60,
      njmax=600,
      mujoco=MujocoCfg(timestep=float(os.environ.get("WL_DT", "0.0025")), iterations=10, ls_iterations=20),
    ),
    decimation=int(os.environ.get("WL_DEC", "8")),
    episode_length_s=20.0,
  )
  if play:
    cfg.episode_length_s = 30.0
    cfg.events.pop("push_robot", None)
  return cfg


def ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar",
                        # Limit the noise to avoid saturating most clipped actions.
                        "std_range": (0.05, 1.2)},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.004,
      num_learning_epochs=5, num_mini_batches=4, learning_rate=1e-3, schedule="adaptive",
      gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
    ),
    experiment_name="wheelleg",
    clip_actions=1.5,
    save_interval=200,
    num_steps_per_env=24,
    max_iterations=8000,
  )


register_mjlab_task(
  task_id="WheelLeg-Teacher",
  env_cfg=skill_env_cfg(),
  play_env_cfg=skill_env_cfg(play=True),
  rl_cfg=ppo_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
