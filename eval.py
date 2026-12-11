"""Generate and evaluate class-balanced IRD ImageNet images from YAML configs."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import fcntl
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import yaml
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_isc import isc_features_to_metric
from torch_fidelity.metric_prc import prc_features_to_metric
from torch_fidelity.utils import create_feature_extractor, extract_featuresdict_from_input_id

from inference import LATENTS_STATS, load_models
from eval_config import MODEL_NAMES, load_configs, write_config


def batches(config, rank, workers):
    sample = config["sample"]
    count, size = sample["fid_num"], sample["per_proc_batch_size"]
    shards = sample["sampling_shards"]
    for batch in range(rank, (count + size - 1) // size, workers):
        step, shard = divmod(batch, shards)
        start = batch * size
        ids = np.arange(start, start + size)
        labels = np.where(ids < count, ids // (count // 1000), 0)
        yield start, labels, sample["seed"] + 1009 * step + shard


@torch.inference_mode()
def render_batch(model, decoder, labels, sample, seed):
    with torch.autocast("cuda", dtype=torch.float16):
        tokens = model.sample(labels, sample["num_sampling_steps"], seed,
                              cfg=sample["cfg_scale"], temperature=sample["temperature"])
    rgb = decoder(tokens / 1.0)
    return rgb.permute(0, 2, 3, 1).mul(255).round().byte().cpu().numpy()


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def asset(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepare_run(directory, config):
    images = directory / "images"
    images.mkdir(exist_ok=True)
    path = directory / "run.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"Sampling configuration changed. Choose a new output directory: {directory}")
    elif any(images.iterdir()):
        raise ValueError(f"Found images without a run manifest in {directory}")
    else:
        write_json(path, config)


def sampling_config(config):
    name = config["model"]["name"]
    sample = config["sample"]
    # Keep the original manifest schema so unchanged runs can resume.
    return {
        "model": name,
        "num_images": sample["fid_num"],
        "seed": sample["seed"],
        "cfg": sample["cfg_scale"],
        "temperature": sample["temperature"],
        "steps": sample["num_sampling_steps"],
        "shards": sample["sampling_shards"],
        "batch_size": sample["per_proc_batch_size"],
        "generator": asset(Path(config["model"]["weights_dir"]) / f"{name}.safetensors"),
        "vae": asset(Path(config["vae"]["ckpt_path"])),
        "texture_stats": asset(LATENTS_STATS),
    }


def valid_image(path):
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (256, 256):
                return False
            image.load()
            return True
    except (OSError, ValueError):
        return False


class GenerationProgress:
    """Report global completion and ETA, including resumed images."""

    def __init__(self, name, total_images, rounds):
        self.name = name
        self.total_images = total_images
        self.rounds = rounds
        self.generated = 0
        self.reused = 0
        self.generated_rounds = 0
        self.measured_images = 0
        self.measured_seconds = 0.0

    @property
    def speed(self):
        if self.measured_seconds > 0:
            return self.measured_images / self.measured_seconds
        return 0.0

    def update(self, step, generated, reused, seconds):
        self.generated += generated
        self.reused += reused
        # Exclude the first generated round from ETA timing, as before.
        if generated:
            if self.generated_rounds:
                self.measured_images += generated
                self.measured_seconds += seconds
            self.generated_rounds += 1
        completed = self.generated + self.reused
        remaining = max(0, self.total_images - completed)
        eta = "--"
        if remaining == 0:
            eta = "0:00:00"
        elif self.speed:
            eta = str(timedelta(seconds=math.ceil(remaining / self.speed)))
        print(
            f"Generation step {step}/{self.rounds} [{self.name}] | "
            f"images: {completed}/{self.total_images} ({100 * completed / self.total_images:.1f}%) | "
            f"ETA: {eta}",
            flush=True,
        )


def generate(config, device, images, rank, workers):
    name, sample = config["model"]["name"], config["sample"]
    model, decoder = load_models(name, Path(config["model"]["weights_dir"]),
                                 Path(config["vae"]["ckpt_path"]), device)
    size = sample["per_proc_batch_size"]
    num_batches = (sample["fid_num"] + size - 1) // size
    rounds = (num_batches + workers - 1) // workers
    progress = GenerationProgress(name, sample["fid_num"], rounds)
    local_batches = iter(batches(config, rank, workers))
    for step in range(rounds):
        started = time.perf_counter()
        generated, reused = 0, 0
        batch = next(local_batches, None)
        if batch is not None:
            start, labels, seed = batch
            count = min(len(labels), sample["fid_num"] - start)
            missing = [i for i in range(count) if not valid_image(images / f"{start + i:05d}.png")]
            generated, reused = len(missing), count - len(missing)
            if missing:
                # Keep the padded final batch to preserve the reference RNG sequence.
                pixels = render_batch(model, decoder, torch.from_numpy(labels).to(device), sample, seed)
                for i in missing:
                    path = images / f"{start + i:05d}.png"
                    tmp = path.with_suffix(".png.tmp")
                    Image.fromarray(pixels[i]).save(tmp, format="PNG")
                    tmp.replace(path)
        # Every rank participates, even if its last batch is absent or already complete.
        # The existing Gloo process group reduces CPU counters without using GPU memory.
        counts = torch.tensor([generated, reused], dtype=torch.int64)
        if dist.is_initialized():
            dist.all_reduce(counts)
        if rank == 0:
            progress.update(step + 1, *counts.tolist(), time.perf_counter() - started)


def check_ids(images, num_images):
    actual = {p.name for p in images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    expected = {f"{i:05d}.png" for i in range(num_images)}
    if actual != expected:
        raise ValueError(f"{images}: {len(expected - actual)} missing images, {len(actual - expected)} unexpected")


class NumberedImages(torch.utils.data.Dataset):
    """Load PNGs in the lexicographic order used by the original evaluator."""

    def __init__(self, directory, num_images):
        self.directory = directory
        self.num_images = num_images

    def __len__(self):
        return self.num_images

    def __getitem__(self, index):
        path = self.directory / f"{index:05d}.png"
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (256, 256):
                raise ValueError(f"Expected a 256x256 RGB PNG: {path}")
            return torch.from_numpy(np.array(image)).permute(2, 0, 1)


def load_reference(fid_stats, prc_reference):
    with np.load(fid_stats) as stats:
        moments = {"mu": stats["mu"], "sigma": stats["sigma"]}
    if (moments["mu"].shape != (2048,) or moments["mu"].dtype != np.float32
            or moments["sigma"].shape != (2048, 2048) or moments["sigma"].dtype != np.float64):
        raise ValueError("Expected ADM ImageNet-256 FID statistics; see README for their preparation")
    with np.load(prc_reference) as data:
        real = data["arr_0"]
    if real.shape != (10000, 256, 256, 3) or real.dtype != np.uint8:
        raise ValueError("Expected the official 10,000-image ADM uint8 RGB reference in arr_0")
    dataset = torch.utils.data.Subset(torch.from_numpy(real).permute(0, 3, 1, 2), range(len(real)))
    extractor = create_feature_extractor("inception-v3-compat", ["2048", "logits_unbiased"],
                                         cuda=True, verbose=False)
    real_features = extract_featuresdict_from_input_id(1, extractor, input1=dataset, cuda=True, verbose=False)
    return extractor, moments, real_features["2048"]


def scores(images, extractor, moments, real_features, num_images):
    # Share the generated feature pass across FID, IS and PRC, retaining the
    # directory ordering used by CubiD's torch-fidelity calls.
    print(f"Scoring {num_images} generated images: extracting Inception features from {images}", flush=True)
    fake = extract_featuresdict_from_input_id(1, extractor, input1=NumberedImages(images, num_images), cuda=True, verbose=False)
    print("Computing FID, Inception Score, Precision and Recall", flush=True)
    fid = fid_statistics_to_metric(fid_features_to_statistics(fake["2048"]), moments, False)
    isc = isc_features_to_metric(fake["logits_unbiased"])
    prc = prc_features_to_metric(real_features, fake["2048"], prc_neighborhood=3,
                                 prc_batch_size=1024, save_cpu_ram=True, verbose=False)
    return {
        "fid": float(fid["frechet_inception_distance"]),
        "inception_score": float(isc["inception_score_mean"]),
        "precision": float(prc["precision"]),
        "recall": float(prc["recall"]),
    }


def prepare_reference(config):
    """Prepare official ADM assets on rank 0 only, using atomic replacements."""
    reference = Path(config["data"]["prc_reference"])
    stats = Path(config["data"]["fid_stats"])
    if not reference.is_file():
        reference.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=reference.parent, prefix=reference.name,
                                         suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            subprocess.run([
                "curl", "-fsSL", "--retry", "3", "-o", str(tmp),
                "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/"
                "ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz",
            ], check=True)
            tmp.replace(reference)
        finally:
            tmp.unlink(missing_ok=True)
    if not stats.is_file():
        stats.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=stats.parent, prefix=stats.name,
                                         suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with np.load(reference) as ref, tmp.open("wb") as stream:
                np.savez(stream, mu=ref["mu"].astype(np.float32), sigma=ref["sigma"])
            tmp.replace(stats)
        finally:
            tmp.unlink(missing_ok=True)


def on_rank_zero(action, rank):
    """Propagate setup/scoring errors so the other ranks do not wait at a barrier."""
    result, error = None, None
    if rank == 0:
        try:
            result = action()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    status = [error]
    if dist.is_initialized():
        dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(status[0])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Complete model-specific inference YAML")
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"],
                        help="Select default YAML preset(s); defaults to all without --config")
    parser.add_argument("--weights-dir", type=Path, help="Override model.weights_dir")
    parser.add_argument("--vae-ckpt", type=Path, help="Override vae.ckpt_path")
    parser.add_argument("--fid-stats", type=Path, help="Override data.fid_stats")
    parser.add_argument("--prc-reference", type=Path, help="Override data.prc_reference")
    parser.add_argument("--output-dir", type=Path, help="Override output_dir")
    parser.add_argument("--prepare-reference", action="store_true",
                        help="Download missing official ADM reference and extract missing FID statistics")
    parser.add_argument("--score-only", action="store_true", help="Score existing output directories")
    parser.add_argument("--images-dir", type=Path, help="External numbered PNGs for one model in --score-only mode")
    args = parser.parse_args()
    try:
        configs = load_configs(args.model, args.config, vars(args))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.images_dir and (not args.score_only or len(configs) != 1):
        parser.error("--images-dir requires --score-only and a single model")
    # Every rank validates before starting CUDA or entering distributed collectives.
    if not args.prepare_reference:
        for config in configs:
            for path in config["data"].values():
                if not Path(path).is_file():
                    parser.error(f"missing reference file: {path}; prepare it or use --prepare-reference")

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    rank, workers = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if workers > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=24))
    try:
        manifests = on_rank_zero(
            lambda: {} if args.score_only else {
                c["model"]["name"]: sampling_config(c) for c in configs
            }, rank)
        reference, reference_key = None, None
        for config in configs:
            name, sample = config["model"]["name"], config["sample"]
            num_images = sample["fid_num"]
            directory = Path(config["output_dir"]) / name
            images = args.images_dir or directory / "images"
            with ExitStack() as stack:
                def setup():
                    nonlocal reference, reference_key
                    directory.mkdir(parents=True, exist_ok=True)
                    lock = stack.enter_context((directory / ".lock").open("a"))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if not args.score_only:
                        prepare_run(directory, manifests[name])
                        write_config(directory / "config.yaml", config)
                    if args.prepare_reference:
                        prepare_reference(config)
                    key = (config["data"]["fid_stats"], config["data"]["prc_reference"])
                    if key != reference_key:
                        reference = load_reference(*key)
                        reference_key = key

                on_rank_zero(setup, rank)
                if not args.score_only:
                    generate(config, device, images, rank, workers)
                    torch.cuda.empty_cache()
                if dist.is_initialized():
                    dist.barrier()

                def score():
                    check_ids(images, num_images)
                    result = scores(images, *reference, num_images)
                    result.update(model=name, num_images=num_images, images=str(images.resolve()),
                                  fid_stats=config["data"]["fid_stats"],
                                  prc_reference=config["data"]["prc_reference"])
                    write_json(directory / "metrics.json", result)
                    print(json.dumps(result, indent=2), flush=True)
                    print(f"Metrics saved to: {directory / 'metrics.json'}", flush=True)

                on_rank_zero(score, rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
