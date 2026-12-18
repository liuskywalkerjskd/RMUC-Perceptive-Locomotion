"""Relative mouse input for the driver. Window-manager pointer warps are not commands."""
import math


class MouseYaw:
  def __init__(self, gain):
    self.gain=gain;self.reset()

  def reset(self):
    self.last=None;self.pending=0.;self.rebase=True

  def sample(self,x,enabled,width):
    if not enabled or not math.isfinite(x):self.reset();return
    old=self.last;self.last=x
    if self.rebase or old is None:return
    dx=x-old
    if abs(dx)>max(120.,min(320.,width*.28)):
      self.reset();return
    self.pending-=dx*self.gain

  def advance(self,yaw,dt):
    # Ignore all events in the focus/resize poll, then establish a new cursor
    # baseline. Bound one frame, without queuing motion after the mouse stops.
    if self.rebase:
      self.last=None;self.rebase=False
    limit=8.*dt;d=max(-limit,min(limit,self.pending));self.pending=0.
    return math.remainder(yaw+d,math.tau) if d else yaw
