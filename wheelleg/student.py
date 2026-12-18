"""End-to-end perceptive student.

The student acts from proprioception + velocity command + the PERCEIVED elevation map and ToF
(wheelleg.perception), with no jump command. It is distilled by DAgger from the teacher system
"skill policy + oracle traversal rule": the env keeps running the oracle trigger and jump
phase machine, which give the teacher its skill command; the teacher's action is the label.

Observation groups added to the teacher env:
  student_prop : IMU, leg joints, wheel speeds, last action, twist command (history 6, noisy)
  student_map  : perceived map channels (rel max height, rel min height, known mask; 9 x 25)
                 + 64 ToF zone distances
The teacher keeps using the unchanged "actor" group, so teacher checkpoints load directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from wheelleg import fluent as FL
from wheelleg import env as T
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

MAP_CLIP = 0.5


def _perc(env):
  return env.command_manager.get_term("skill").perc


def map_obs(env) -> torch.Tensor:
  p = _perc(env)
  rel, known = p.delayed_map()
  low = p.low_map()
  k = known.float()
  hi = torch.where(known, rel.clamp(-MAP_CLIP, MAP_CLIP), torch.zeros_like(rel))
  lo = torch.where(known, low.clamp(-MAP_CLIP, MAP_CLIP), torch.zeros_like(rel))
  return torch.cat([hi.flatten(1), lo.flatten(1), k.flatten(1)], 1)


def tof_obs(env) -> torch.Tensor:
  d = env.scene["tof"].data.distances
  n = d.shape[0]
  d = torch.where(d > 0, d, torch.full_like(d, 3.5)).view(n, -1, 4).amin(-1)
  return (d / 3.5).clamp(0, 1)


def student_groups():
  legs = SceneEntityCfg("robot", joint_names=T.LEG_JOINTS)
  wheels = SceneEntityCfg("robot", joint_names=T.WHEEL_JOINTS)
  prop = ObservationGroupCfg(
    terms={
      "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)),
      "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
      "leg_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel, params={"asset_cfg": legs}, noise=Unoise(n_min=-0.01, n_max=0.01)),
      "leg_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": legs}, noise=Unoise(n_min=-1.0, n_max=1.0), scale=0.1),
      "wheel_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": wheels}, noise=Unoise(n_min=-0.5, n_max=0.5), scale=0.05),
      "actions": ObservationTermCfg(func=envs_mdp.last_action),
      "twist": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"}),
    },
    concatenate_terms=True, enable_corruption=True, history_length=6,
  )
  pmap = ObservationGroupCfg(
    terms={"map": ObservationTermCfg(func=map_obs), "tof": ObservationTermCfg(func=tof_obs)},
    concatenate_terms=True, enable_corruption=False,
  )
  return {"student_prop": prop, "student_map": pmap}


def student_env_cfg(play: bool = False):
  """Teacher env with oracle triggers (teacher labels) plus the student observation groups."""
  cfg = FL.fluent_env_cfg(play, trigger_source="oracle")
  cfg.observations.update(student_groups())
  return cfg


def eval_env_cfg(trigger_source: str = "oracle"):
  cfg = student_env_cfg()
  cfg.commands["skill"].assist_prob = (0.0, 0.0)
  return cfg


class Student(nn.Module):
  """Map CNN + ToF MLP + proprio-history MLP -> action mean."""

  def __init__(self, prop_dim: int, ny: int = 9, nx: int = 25, n_tof: int = 64, act_dim: int = 6):
    super().__init__()
    self.ny, self.nx, self.n_tof = ny, nx, n_tof
    self.cnn = nn.Sequential(
      nn.Conv2d(3, 16, 3, padding=1), nn.ELU(),
      nn.Conv2d(16, 32, 3, stride=(1, 2), padding=1), nn.ELU(),
      nn.Conv2d(32, 32, 3, stride=(2, 2), padding=1), nn.ELU(),
      nn.Flatten())
    with torch.no_grad():
      flat = self.cnn(torch.zeros(1, 3, ny, nx)).shape[-1]
    self.map_head = nn.Sequential(nn.Linear(flat, 128), nn.ELU())
    self.tof_head = nn.Sequential(nn.Linear(n_tof, 32), nn.ELU())
    self.prop_norm = nn.LayerNorm(prop_dim)
    self.mlp = nn.Sequential(
      nn.Linear(prop_dim + 128 + 32, 512), nn.ELU(),
      nn.Linear(512, 256), nn.ELU(),
      nn.Linear(256, 128), nn.ELU(),
      nn.Linear(128, act_dim))

  def encode(self, pmap: torch.Tensor) -> torch.Tensor:
    """Deployable perception latent; exposed for concurrent teacher-student training."""
    n = pmap.shape[0]
    m = pmap[:, : 3 * self.ny * self.nx].view(n, 3, self.ny, self.nx)
    tof = pmap[:, 3 * self.ny * self.nx:]
    return torch.cat([self.map_head(self.cnn(m)), self.tof_head(tof)], -1)

  def act(self, prop: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    return self.mlp(torch.cat([self.prop_norm(prop), latent], -1))

  def forward(self, prop: torch.Tensor, pmap: torch.Tensor) -> torch.Tensor:
    return self.act(prop, self.encode(pmap))


def load_student(path: str, device: str):
  ck = torch.load(path, map_location=device, weights_only=False)
  net = Student(ck["prop_dim"]).to(device)
  net.load_state_dict(ck["student"])
  net.eval()
  return net
