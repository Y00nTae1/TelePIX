"""Real CUDA and checkpoint smoke tests for the G3 input contract (TEST_ONLY)."""
from dataclasses import asdict
import gc
import hashlib
import json
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18

DEV = Path("workflow/evidence/G2/revisions/R3/impl/G2-R3-B/r3b01/dev/"
           "b0b6ee69d18f42b3b8bd6f619518ddaa")
CAMERAS = ("work", "inspect")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_tensor(path):
    with Image.open(path) as source:
        image = np.array(source)
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError(f"Invalid RGB: {path}")
    return torch.from_numpy(image).permute(2, 0, 1).float().div_(255)


def development_batch(attempt, module):
    paths = [attempt / f"{name}.jsonl" for name in ("observations", "actions", "command")]
    observations, actions, commands = map(read_rows, paths)
    command, = commands
    start = 0 if module == "A" else next(
        i for i, action in enumerate(actions) if action["step"] == command["step"])
    action, observation = actions[start], observations[start]
    if action["frame_id"] != observation["frame_id"]:
        raise ValueError("Development action and observation IDs differ")
    state = observation["q"] + [observation["gap"]]
    if module == "C":
        state += [int(command["goal"] == goal) for goal in (0, 1)]
    chunk = []
    for row in actions[start:start + 20]:
        if row["phase"] != action["phase"]:
            break
        chunk.append(row["action"])
    if not chunk:
        raise ValueError("No real development targets")
    length = len(chunk)
    batch = {
        "observation.state": torch.tensor([state], dtype=torch.float32),
        "action": torch.tensor([chunk + [chunk[-1]] * (20 - length)], dtype=torch.float32),
        "action_is_pad": (torch.arange(20) >= length).unsqueeze(0),
    }
    for key in CAMERAS:
        path = attempt / observation[key]
        batch[f"observation.images.{key}"] = image_tensor(path).unsqueeze(0)
        paths.append(path)
    return batch, {str(path): sha(path) for path in paths}


def free_memory():
    free, total = torch.cuda.mem_get_info()
    return {"free_bytes": free, "total_bytes": total,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def train_once(model, optimizer, compute_loss):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model)
    if loss.device.type != "cuda" or not torch.isfinite(loss):
        raise ValueError(f"Invalid CUDA loss: {loss}")
    loss.backward()
    gradients = [(parameter, parameter.grad) for parameter in model.parameters()
                 if parameter.grad is not None]
    if not gradients or any(grad.device.type != "cuda" for _, grad in gradients):
        raise ValueError("Missing gradients or gradient on wrong device")
    maxima = torch.stack([gradient.abs().max() for _, gradient in gradients])
    if not torch.isfinite(maxima).all() or maxima.max() == 0:
        raise ValueError("Invalid or all-zero gradients")
    parameter, _ = gradients[int(maxima.argmax())]
    before = parameter.detach().clone()
    optimizer.step()
    difference = (parameter.detach() - before).abs().max().item()
    if not np.isfinite(difference) or difference == 0 or not optimizer.state:
        raise ValueError("Optimizer did not update a parameter")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"loss": loss.item(), "gradient_abs_max": maxima.max().item(),
            "parameter_abs_change": difference, "optimizer_states": len(optimizer.state),
            "step_ms": 1000 * elapsed, "samples_per_second": 1 / elapsed, **free_memory()}


def random_states():
    numpy = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
            "python": random.getstate(),
            "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:])}


def restore_random_states(rng):
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    numpy = rng["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))


def rng_probe():
    return (random.random(), float(np.random.random()), torch.rand(1).item(),
            torch.rand(1, device="cuda").item())


def load_checkpoint(path, digest, identity):
    if sha(path) != digest:
        raise ValueError("Checkpoint SHA-256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["identity"] != identity or checkpoint["step"] != 1:
        raise ValueError("Checkpoint identity or step mismatch")
    return checkpoint


def reject(operation):
    try:
        operation()
    except ValueError as error:
        return str(error)
    raise AssertionError("Invalid checkpoint was accepted")


def exercise(name, build, loss, prediction, identity, out):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_memory = free_memory()
    model = build().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    parameter_count = sum(param.numel() for param in model.parameters())
    step1 = train_once(model, optimizer, loss)
    before = prediction(model)
    checkpoint_path = out / f"{name}.TEST_ONLY.pt"
    temporary = checkpoint_path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        torch.save({"identity": identity, "step": 1, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "rng": random_states()}, stream)
    temporary.replace(checkpoint_path)
    digest = sha(checkpoint_path)
    expected_rng = rng_probe()
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    checkpoint = load_checkpoint(checkpoint_path, digest, identity)
    model = build().cuda()
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.load_state_dict(checkpoint["optimizer"])
    if not optimizer.state or any(int(state["step"]) != 1 for state in optimizer.state.values()):
        raise ValueError("Optimizer step was not restored")
    after = prediction(model)
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    reload_memory = free_memory()
    restore_random_states(checkpoint["rng"])
    if rng_probe() != expected_rng:
        raise ValueError("Random state was not restored")
    restore_random_states(checkpoint["rng"])
    del checkpoint
    step2 = train_once(model, optimizer, loss)
    if any(int(state["step"]) != 2 for state in optimizer.state.values()):
        raise ValueError("Optimizer did not resume at the next step")
    wrong_identity = reject(lambda: load_checkpoint(checkpoint_path, digest, {}))
    corrupt_path = out / f"{name}.TEST_ONLY.corrupt.pt"
    with checkpoint_path.open("rb") as stream:
        corrupt_path.write_bytes(stream.read(100))
    corrupt = reject(lambda: load_checkpoint(corrupt_path, digest, identity))
    return {"module": name, "parameters": parameter_count, "batch_size": 1,
            "output_shape": list(after.shape), "evaluation_exact_match": True,
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": digest,
            "start_memory": start_memory, "reload_memory": reload_memory,
            "step1": step1, "step2": step2, "input_files": identity["inputs"],
            "rejected": {"wrong_identity": wrong_identity, "corrupt": corrupt}}


def test_act(module, batch, inputs, versions, out, *, normalization=None):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    state_size = {"A": 7, "C": 9}[module]
    image_keys = {f"observation.images.{key}": PolicyFeature(FeatureType.VISUAL, (3, 256, 256))
                  for key in CAMERAS}
    config = ACTConfig(
        device="cuda", n_obs_steps=1, chunk_size=20, n_action_steps=4,
        temporal_ensemble_coeff=None, pretrained_backbone_weights=None,
        input_features={**image_keys, "observation.state": PolicyFeature(FeatureType.STATE, (state_size,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    shapes = {"observation.state": (1, state_size), "action": (1, 20, 7),
              "action_is_pad": (1, 20), **{key: (1, 3, 256, 256) for key in image_keys}}
    if {key: tuple(value.shape) for key, value in batch.items()} != shapes:
        raise ValueError(f"Unexpected ACT inputs: {[(key, value.shape) for key, value in batch.items()]}")
    if batch["action_is_pad"].dtype != torch.bool:
        raise ValueError("Expected bool action mask")
    if normalization is not None:
        from lerobot.policies.act.processor_act import make_act_pre_post_processors

        stats = {
            key: {metric: torch.tensor(values) for metric, values in metrics.items()}
            for key, metrics in normalization.items()
        }
        processor, postprocessor = make_act_pre_post_processors(config, stats)
        original = batch
        converted = processor(batch)
        batch = {key: converted[key] for key in shapes}
        for key in shapes:
            if key != "action_is_pad":
                scaling = stats[key]
                expected = (original[key] - scaling["mean"]) / (scaling["std"] + 1e-8)
                torch.testing.assert_close(batch[key].cpu(), expected, rtol=0, atol=1e-6)
            else:
                torch.testing.assert_close(batch[key].cpu(), original[key], rtol=0, atol=0)
        torch.testing.assert_close(postprocessor(batch["action"]), original["action"], rtol=0, atol=1e-6)
        if module == "C":
            torch.testing.assert_close(batch["observation.state"].cpu()[..., -2:],
                                       original["observation.state"][..., -2:], rtol=0, atol=0)
    batch = {key: value.cuda() for key, value in batch.items()}
    eval_batch = {key: batch[key] for key in config.input_features}

    @torch.inference_mode()
    def predict(model):
        model.eval()
        model.reset()
        chunk = model.predict_action_chunk(eval_batch)
        four_actions = torch.stack([model.select_action(eval_batch) for _ in range(4)], dim=1)
        if chunk.shape != (1, 20, 7) or four_actions.shape != (1, 4, 7):
            raise ValueError("Unexpected ACT evaluation shapes")
        if any(value.device.type != "cuda" or not torch.isfinite(value).all()
               for value in (chunk, four_actions)):
            raise ValueError("Unexpected ACT evaluation device/values")
        torch.testing.assert_close(four_actions, chunk[:, :4], atol=0, rtol=0)
        if normalization is not None:
            physical = postprocessor(chunk)
            if physical.shape != chunk.shape or not torch.isfinite(physical).all():
                raise ValueError("Unexpected postprocessed ACT output")
        return chunk.cpu()

    identity = {"versions": versions, "inputs": inputs, "TEST_ONLY": True,
                "config": json.loads(json.dumps(asdict(config), default=str)),
                "normalization": normalization}
    return exercise(module, lambda: ACTPolicy(config), lambda model: model(batch)[0],
                    predict, identity, out)


class MaskedResNet(nn.Module):
    """TEST_ONLY shared image backbone with actual masked pooling."""

    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, 1)

    def forward(self, images, mask):
        if not mask.any(dim=1).all():
            raise ValueError("A pair without an image cannot be classified")
        valid = self.backbone(images[mask])
        features = valid.new_full((*mask.shape, valid.shape[-1]), -torch.inf)
        features[mask] = valid
        return self.classifier(features.amax(dim=1))


def test_resnet(versions, out, *, actual_images=None, actual_label=None, input_hashes=None):
    image = (torch.rand(1, 2, 3, 256, 256, device="cuda") if actual_images is None
             else torch.from_numpy(actual_images).permute(0, 3, 1, 2).unsqueeze(0).float().cuda().div_(255))
    full = torch.tensor([[True, True]], device="cuda")
    partial = torch.tensor([[True, False]], device="cuda")
    target = torch.full((1, 1), 1.0 if actual_label is None else float(actual_label), device="cuda")
    fixture = hashlib.sha256(image.cpu().numpy().tobytes()).hexdigest()

    @torch.inference_mode()
    def predict(model):
        model.eval()
        one = model(image, partial)
        two = model(image, full)
        altered = image.clone()
        altered[:, 1].zero_()
        torch.testing.assert_close(one, model(altered, partial), rtol=0, atol=0)
        if one.shape != (1, 1) or not torch.isfinite(two).all():
            raise ValueError("Unexpected ResNet evaluation shapes or values")
        return torch.cat((one, two)).cpu()

    def loss(model):
        return sum(nn.functional.binary_cross_entropy_with_logits(model(image, mask), target)
                   for mask in (full, partial)) / 2

    return exercise("B", MaskedResNet, loss, predict,
                    {"versions": versions, "inputs": input_hashes or {"TEST_ONLY fixture": fixture},
                     "TEST_ONLY": True, "config": {"resnet18_weights": None}}, out)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(device, out, attempt=DEV):
    out.mkdir(parents=True, exist_ok=True)
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A real CUDA device is required")
    versions = {
        "torch": str(torch.__version__), "torchvision": version("torchvision"),
        "lerobot": version("lerobot"), "python": sys.version, "numpy": np.__version__,
        "platform": platform.platform(), "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "python_executable": sys.executable,
    }
    if (versions["torch"], versions["torchvision"], versions["lerobot"], versions["cuda"]) != (
            "2.8.0+cu128", "0.23.0+cu128", "0.4.4", "12.8"):
        raise RuntimeError(f"Unexpected installed CUDA software: {versions}")
    architecture = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    arches = torch.cuda.get_arch_list()
    if f"sm_{architecture[0]}{architecture[1]}" not in arches:
        raise RuntimeError(f"Device architecture {architecture} missing from torch build {arches}")
    write_json(out / "environment.json", {**versions, "device": name,
                                         "capability": architecture, "arch_list": arches,
                                         **free_memory()})
    random.seed(310000)
    np.random.seed(310000)
    torch.manual_seed(310000)
    batch, _ = development_batch(attempt, "A")
    rgb = batch["observation.images.work"]
    kernel = torch.arange(54, dtype=torch.float32).view(2, 3, 3, 3) / 54
    torch.testing.assert_close(rgb.square().sum(), rgb.cuda().square().sum().cpu(), rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(nn.functional.conv2d(rgb, kernel),
                               nn.functional.conv2d(rgb.cuda(), kernel.cuda()).cpu(),
                               rtol=1e-5, atol=1e-5)
    torch.cuda.synchronize()
    del batch, rgb, kernel
    results = []
    for module in ("A", "C", "B"):
        print(f"Running real CUDA TEST_ONLY module {module}", flush=True)
        if module == "B":
            result = test_resnet(versions, out)
        else:
            batch, inputs = development_batch(attempt, module)
            result = test_act(module, batch, inputs, versions, out)
        write_json(out / f"{module}.json", result)
        print(json.dumps(result), flush=True)
        results.append(result)
    write_json(out / "result.json", {"test_only": True, "cuda_conv_vs_cpu": True,
                                     "cuda_tensor_vs_cpu": True, "modules": results})
