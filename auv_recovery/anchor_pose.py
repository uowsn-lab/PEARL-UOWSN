"""Choose a physically feasible X read point before seeing erasures or readings."""
from dataclasses import replace
from functools import lru_cache
from math import cos,radians,sin
from random import Random

from .anchor_checkpoint import AnchorReplay
from .interactive_recovery import ATTENUATION,FRAME_HEADER,UP,head
from .online_contact import motion
from .optical import OpticalHead
from .optical_network import LinkBudget


@lru_cache(8192)
def physical_poses(seed):
    # Reconstruct public geometry; do not expose seed or candidate samples
    # to the policy. Verify the original two legs against the supplied layout.
    rng=Random(seed)
    n=rng.choice((64,128,256))
    k=rng.choice((4,8,16,24))
    rng.sample(range(n),k)
    w,h=rng.randint(5,13),rng.randint(4,12)
    caps=[rng.choice((12,16,24,40)) for _ in range(4)]
    backup_x=rng.choice((0,w))
    origin=OpticalHead((1,0,-3),(-1,0,0),(-1,0,0),25,25,.01)
    src=OpticalHead((w,0,-3),(0,1,0),(-1,0,0),25,25,.01)
    upload=head(backup_x,-1,UP,UP)
    link=LinkBudget(1,1e-7,caps[1]*8,1,FRAME_HEADER)
    poses=[]
    for dist in (1.,2.,3.,4.,5.):
        for angle in (0.,10.,20.,24.):
            for az in (0.,45.,90.,135.,180.):
                a,b=radians(angle),radians(az)
                v=(sin(a)*cos(b),cos(a),sin(a)*sin(b))
                pos=tuple(p+dist*d for p,d in zip(src.position,v))
                if pos[2]>-1 or pos[1]>h:
                    continue
                look=tuple(-d for d in v)
                r=OpticalHead(pos,look,look,25,25,.01)
                if link.byte_capacity(src,r,ATTENUATION,1)==caps[1]:
                    legs=motion(origin,r),motion(r,upload)
                    if legs not in poses:
                        poses.append(legs)
    return tuple(poses)


class PoseAnchor(AnchorReplay):
    def __init__(self,g,inputs,seed,conditions,budget,reserve=3,rf_wait=3,pace=.5):
        poses=physical_poses(seed)
        assert poses[0]==(g.origin["X"],g.recovery["X"])
        def quality(pair):
            (t,e),(rt,re)=pair
            arrival=g.bootstrap+t
            last=min(g.deadline-rt-4,arrival+g.energy4-g.bootstrap-e-re-2)
            slots=max(0,1+(last-(arrival+(4-arrival)%5))//5)
            return slots,-e-re,-t-rt
        outbound,inbound=max(poses,key=quality)
        self.pose_changed=(outbound,inbound)!=poses[0]
        tuned=replace(g,origin={**g.origin,"X":outbound},recovery={**g.recovery,"X":inbound})
        super().__init__(tuned,inputs,seed,conditions,budget,0,4,reserve,rf_wait,pace)
