"""ACT-Sort. Only current RGB and proprioception cross the inference boundary."""
import json
from pathlib import Path
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors

from sim.g3_raw import require
from sim.g3_split import digest

CONFIG = Path(__file__).resolve().parents[1] / "configs/g6.json"
VIEWS = ("observation.images.work", "observation.images.inspect")
STATE = "observation.state"
OBS = (*VIEWS, STATE)
TARGET = ("action", "action_is_pad")


def settings():
    require(digest(CONFIG) == "3e248711c5777c87d681cb34e00f767a20ffe48e85bb45b268e59f0e75ffa2ea",
            "Unapproved ACT configuration")
    return json.loads(CONFIG.read_bytes())


def config(device):
    return ACTConfig(
        **settings()["act"], device=device,
        input_features={STATE: PolicyFeature(FeatureType.STATE, (9,)),
                        **{k: PolicyFeature(FeatureType.VISUAL, (3, 256, 256)) for k in VIEWS}},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))})


def validate(batch, train=False):
    require(set(batch) == set(OBS + (TARGET if train else ())), "Unexpected fields")
    n = len(batch[STATE])
    shapes = {STATE: (9,), **dict.fromkeys(VIEWS, (3, 256, 256)),
              "action": (20, 7), "action_is_pad": (20,)}
    for k, x in batch.items():
        require(n > 0 and x.shape == (n, *shapes[k]) and
                x.dtype == (torch.bool if k == TARGET[1] else torch.float32), f"Invalid {k}")
        require(torch.isfinite(x).all().item(), f"Nonfinite {k}")


    goal=batch[STATE][:,-2:]
    require(((goal==0)|(goal==1)).all().item() and (goal.sum(1)==1).all().item(),"Invalid goal")


class Processor:
    def __init__(self, stats, device):
        self.stats = {k: {m: torch.tensor(v, dtype=torch.float32, device=device)
                          for m, v in values.items()} for k, values in stats.items()}
        require(set(self.stats) == {*OBS, "action"}, "Invalid Train statistics")
        self.forward, self.inverse = make_act_pre_post_processors(config(device), self.stats)

    def manual(self, batch):
        return {k: ((x - self.stats[k]["mean"]) / (self.stats[k]["std"] + 1e-8)
                    if k in self.stats else x) for k, x in batch.items()}

    def undo(self, actions):
        s = self.stats["action"]
        return actions * s["std"] + s["mean"]


@torch.inference_mode()
def predict(policy: ACTPolicy, observation):
    validate(observation)
    policy.eval()
    y = policy.predict_action_chunk(observation)
    require(y.shape == (len(observation[STATE]), 20, 7) and torch.isfinite(y).all().item(),
            "Invalid ACT chunk")
    return y

