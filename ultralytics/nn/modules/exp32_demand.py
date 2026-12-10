import torch
from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from Exp32_Demand_Fusion.ops import ExchangeStage
from Exp32_Demand_Fusion.specs import SPECS

class HRNetDemandExp32(HRNetRepStarFast):
    """Reuse the fork's native Stem, Stage2, transitions, Haar Fold, RepStar blocks."""
    def __init__(self, pretrained=True, variant='D3', pretrained_path=None):
        if variant not in SPECS or variant=='R0': raise ValueError(variant)
        super().__init__(pretrained=pretrained,pretrained_path=pretrained_path)
        self.variant=variant
        for name,channels,hw,spec in zip(('stage3','stage4'),((18,36,72),(36,72,144)),((160,80,40),(80,40,20)),SPECS[variant][1:]):
            if spec is not None:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed((torch.initial_seed() + (32003 if name=="stage3" else 32004)) % (2**63))
                    setattr(self,name,ExchangeStage(getattr(self,name),channels,hw,**spec))
        self.out_channels=[36,72,144]
