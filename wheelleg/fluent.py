"""Dynamic traversal env used for the perceptive student: consecutive step climbing and fast command changes.

On top of the smoothness-regularised perceived env:
  * jump cooldown 0.6 -> 0.15 s, land phase 0.30 -> 0.18 s, trigger lead from max(measured, commanded)
    speed (otherwise the policy learns to brake and hop from a standstill at each edge)
  * extra "stairs_tight" terrain: 0.6 m treads, 4-16 cm risers (consecutive jumps)
  * velocity commands resampled every 2-5 s: more reversals and turn changes
"""
from wheelleg import perceived_env as PE
from mjlab.terrains import config as tcfg


def fluent_env_cfg(play: bool = False, trigger_source: str = "mixed"):
  cfg = PE.smooth_env_cfg(play, trigger_source=trigger_source, **PE.MILD)
  sk = cfg.commands["skill"]
  sk.cooldown_s = 0.15
  sk.t_land = 0.18
  sk.lead_from_cmd = True
  cfg.commands["twist"].resampling_time_range = (2.0, 5.0)
  gen = cfg.scene.terrain.terrain_generator
  gen.sub_terrains["stairs_tight"] = tcfg.pyramid_stairs_inv(
    proportion=0.15, step_height_range=(0.04, 0.16), step_width=0.6,
    platform_width=2.0, border_width=0.5,
  )
  return cfg

