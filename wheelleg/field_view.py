"""Display aids for the RMUC field. Only the driver instantiates these."""
import copy
import re



class FieldView:
  def __init__(self, model):
    self.model = model
    self.debug_model = None
    self.visual, self.hulls, self.perimeters = [], [], []
    for gid in range(model.ngeom):
      name = model.geom(gid).name.rsplit('/',1)[-1]
      if re.fullmatch(r'field_v(\d+)',name):
        self.visual.append(gid)
      elif match := re.fullmatch(r'field_c(\d+)_(\d+)',name):
        self.hulls.append((gid,int(match[1]),int(match[2])))
      elif name.startswith('field_c_perimeter_'):
        self.perimeters.append(gid)

  def collision_model(self):
    if self.debug_model is None:
      # A rendering-only copy keeps even geom groups/alpha untouched for the ray sensors.
      model = copy.copy(self.model)
      model.geom_rgba[self.visual,3] = 0
      for gid,sid,part in self.hulls:
        model.geom_group[gid] = 0
        factor = 1. - .035*(part % 5)
        rgb = (.34,.38,.41) if sid == 0 else (1.,.60,.13)
        model.geom_rgba[gid] = (*[c*factor for c in rgb],1.)
      for gid in self.perimeters:
        model.geom_group[gid] = 0
        model.geom_rgba[gid] = (.30, .55, .85, .22)
      self.debug_model = model
    return self.debug_model
