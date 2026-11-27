#!/usr/bin/env python3
r"""Real / Replay 图像比较入口，默认使用当前 replay 的 Firm Task 0/2/4。

按 manifest → assembled HDF5 → raw HDF5 配对，并用相机时间戳还原 5 Hz。
视觉：CLIP/DINOv2 余弦距离、LPIPS、FID/KID；触觉：SSIM/MAE。
每个 Task 将 third + wrist 合并统计；输出 task 1/2/3 firm 三行表。

在仓库根目录运行（本机环境 ~/.cache/taberox-image-metrics-venv）：
  python scripts/tools/evaluation/compare_real_replay_images.py \
    --device cuda --batch-size 16 \
    --output-dir benchmarks/datasets/realworld/image_similarity_results/firm_replay

默认比较完整轨迹；--max-frames 80 可限制每条轨迹前 80 帧。
仅输出任务表、轨迹明细、参数 JSON 和简短报告；--preflight-only 只检查输入。
--action-mae 可传入三项已有动作误差，明确标注为外部提供值。
--diagnose 在同一入口运行时间错配/亮度对照，可加 --include-self-controls。
输出写入 --output-dir；已有文件需 --overwrite 才覆盖。

依赖已有 torch/torchvision、numpy、scipy、opencv-python、h5py、Pillow；新增依赖：
  python -m pip install transformers==5.3.0 lpips==0.1.4 pytorch-fid==0.3.0 threadpoolctl==3.6.0
模型权重齐备后可设 HF_HUB_OFFLINE=1。完整参数见 --help。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import cv2
import h5py
import numpy as np


SSIM_WINDOW_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03

VISUAL_PAIR_METRICS = ("clip_cosine_distance", "dino_cosine_distance", "lpips")

TASK_SUMMARY_FIELDS = (
    "task", "task_id", "clip_cosine_similarity", "dino_cosine_similarity",
    "clip_cosine_distance", "dino_cosine_distance", "lpips", "fid", "kid", "kid_std",
    "tactile_ssim", "tactile_mae", "action_mae", "visual_frame_count", "tactile_frame_count",
)
OUTPUT_FILES = ("task_summary.csv", "episode_summary.csv", "dataset_summary.json", "experiment_results.txt")


CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DINO_MODEL_ID = "facebook/dinov2-small"


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _checkpoint_revision(model: object, model_id: str) -> str | None:
    revision = getattr(model.config, "_commit_hash", None)
    if revision:
        return revision
    # Transformers 5 can omit _commit_hash from the loaded config. The Hub
    # cache filename still identifies the resolved immutable snapshot.
    from huggingface_hub import try_to_load_from_cache

    cached_config = try_to_load_from_cache(model_id, "config.json")
    if isinstance(cached_config, str):
        parts = Path(cached_config).parts
        if "snapshots" in parts:
            return parts[parts.index("snapshots") + 1]
    return None


def _rgb_images(rgbs: Sequence[np.ndarray] | np.ndarray) -> list[np.ndarray]:
    """Reject ambiguous ranges/channel layouts instead of silently changing data."""
    if isinstance(rgbs, np.ndarray) and rgbs.ndim == 3:
        rgbs = [rgbs]
    images = []
    for index, image in enumerate(rgbs):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError(f"RGB image {index} must have nonempty HWC shape, got {image.shape}")
        if image.dtype != np.uint8:
            raise TypeError(f"RGB image {index} must be uint8 [0, 255], got {image.dtype}")
        images.append(image)
    return images


class VisualPairMetrics:
    """Compute one CLIP/DINO cosine distance and LPIPS value per image pair.

    Dependencies: torch, torchvision, transformers, Pillow, and lpips==0.1.4.
    All networks use official pretrained weights, float32, eval mode and no
    gradients. ``device`` is a PyTorch device string such as ``cuda:0`` or ``cpu``.
    Inputs are a sequence of uint8 HWC RGB images or a uint8 NHWC batch. Paired
    images must have equal spatial sizes for LPIPS; batch sizes may vary.
    All three returned distances are lower-is-better.
    """

    def __init__(self, device: str = "cpu") -> None:
        import lpips
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection

        self._torch = torch
        self.device = torch.device(device)
        self.clip_model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_ID)
        self.dino_model = AutoModel.from_pretrained(DINO_MODEL_ID)
        # Load processor configs from the exact resolved model revision, when
        # available, rather than resolving a potentially moving main twice.
        clip_revision = _checkpoint_revision(self.clip_model, CLIP_MODEL_ID)
        dino_revision = _checkpoint_revision(self.dino_model, DINO_MODEL_ID)
        self.clip_processor = AutoImageProcessor.from_pretrained(
            CLIP_MODEL_ID, revision=clip_revision or "main", use_fast=False
        )
        self.dino_processor = AutoImageProcessor.from_pretrained(
            DINO_MODEL_ID, revision=dino_revision or "main", use_fast=False
        )
        self.lpips_model = lpips.LPIPS(
            net="alex", version="0.1", lpips=True, pretrained=True,
            pnet_rand=False, pnet_tune=False, spatial=False, eval_mode=True,
            verbose=False,
        )
        for model in (self.clip_model, self.dino_model, self.lpips_model):
            model.float().eval().requires_grad_(False).to(self.device)

        self._dimensions = {
            "clip": int(self.clip_model.config.projection_dim),
            "dino": int(self.dino_model.config.hidden_size),
        }
        self._metadata = {
            "device": str(self.device),
            "dtype": "float32",
            "direction": "lower_is_better",
            "input": "uint8 HWC RGB; comparison crop and frame pairing supplied by caller",
            "clip_cosine_distance": {
                "model": CLIP_MODEL_ID,
                "revision": clip_revision,
                "feature": "projected image_embeds, L2 normalized",
                "dimension": self._dimensions["clip"],
                "formula": "1 - dot(l2_normalize(real), l2_normalize(replay))",
                "processor_class": type(self.clip_processor).__name__,
                "processor": self.clip_processor.to_dict(),
                "processor_backend": "PIL / use_fast=False",
            },
            "dino_cosine_distance": {
                "model": DINO_MODEL_ID,
                "revision": dino_revision,
                "feature": "last_hidden_state[:, 0, :] CLS, L2 normalized",
                "dimension": self._dimensions["dino"],
                "formula": "1 - dot(l2_normalize(real), l2_normalize(replay))",
                "processor_class": type(self.dino_processor).__name__,
                "processor": self.dino_processor.to_dict(),
                "processor_backend": "PIL / use_fast=False",
            },
            "lpips": {
                "model": "AlexNet ImageNet backbone + learned LPIPS linear calibration",
                "metric_version": "0.1",
                "net": "alex",
                "pretrained": True,
                "pnet_rand": False,
                "spatial": False,
                "preprocess": "original supplied RGB size; float32 NHWC->NCHW; x/127.5-1",
            },
            "packages": {name: _package_version(name) for name in (
                "torch", "torchvision", "transformers", "huggingface-hub", "lpips", "Pillow", "numpy"
            )},
        }

    @property
    def metadata(self) -> dict:
        """Return JSON-serializable model, preprocessing and runtime provenance."""
        return deepcopy(self._metadata)

    def encode(self, rgbs: Sequence[np.ndarray] | np.ndarray) -> dict[str, np.ndarray]:
        """Return normalized CLIP/DINO embeddings for optional pairing diagnostics.

        Output keys are ``clip`` (N x 512) and ``dino`` (N x 384). This method
        has no LPIPS computation and retains the input image ordering.
        """
        from PIL import Image

        images = _rgb_images(rgbs)
        if not images:
            return {key: np.empty((0, dim), dtype=np.float32) for key, dim in self._dimensions.items()}
        pil_images = [Image.fromarray(image) for image in images]
        embeddings = {}
        with self._torch.inference_mode():
            for name, processor, model in (
                ("clip", self.clip_processor, self.clip_model),
                ("dino", self.dino_processor, self.dino_model),
            ):
                inputs = processor(images=pil_images, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                output = model(**inputs)
                features = output.image_embeds if name == "clip" else output.last_hidden_state[:, 0, :]
                features = features.float()
                norms = features.norm(dim=-1, keepdim=True)
                if not self._torch.isfinite(features).all() or (norms <= 0).any():
                    raise ValueError(f"{name} produced nonfinite or zero-length image embeddings")
                embeddings[name] = (features / norms).cpu().numpy()
        return embeddings

    def compute(
        self,
        real_rgbs: Sequence[np.ndarray] | np.ndarray,
        replay_rgbs: Sequence[np.ndarray] | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return arrays of length N under the three names in ``VISUAL_PAIR_METRICS``."""
        real_images, replay_images = _rgb_images(real_rgbs), _rgb_images(replay_rgbs)
        if len(real_images) != len(replay_images):
            raise ValueError("real and replay batches must contain the same number of images")
        count = len(real_images)
        if not count:
            return {key: np.empty(0, dtype=np.float32) for key in VISUAL_PAIR_METRICS}
        groups = defaultdict(list)
        for index, (real, replay) in enumerate(zip(real_images, replay_images)):
            if real.shape != replay.shape:
                raise ValueError(f"Pair {index} has unequal shapes for native-size LPIPS: {real.shape} vs {replay.shape}")
            groups[real.shape].append(index)

        features = self.encode(real_images + replay_images)
        distances = {}
        for name in ("clip", "dino"):
            real_features, replay_features = features[name][:count], features[name][count:]
            distances[f"{name}_cosine_distance"] = np.clip(
                1.0 - np.sum(real_features * replay_features, axis=1), 0.0, 2.0
            ).astype(np.float32)

        lpips_values = np.empty(count, dtype=np.float32)
        with self._torch.inference_mode():
            for indices in groups.values():
                tensors = []
                for images in (real_images, replay_images):
                    array = np.stack([images[index] for index in indices])
                    tensor = self._torch.from_numpy(array).permute(0, 3, 1, 2)
                    tensors.append(tensor.to(device=self.device, dtype=self._torch.float32) / 127.5 - 1.0)
                values = self.lpips_model(*tensors, normalize=False).reshape(-1)
                if len(values) != len(indices) or not self._torch.isfinite(values).all():
                    raise ValueError("LPIPS returned an invalid number of values or nonfinite distances")
                lpips_values[indices] = values.cpu().numpy()
        distances["lpips"] = lpips_values
        return distances

    __call__ = compute


def _blas_threads():
    """Avoid excessive BLAS oversubscription during 2048-dimensional FID."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=4, user_api="blas")


def _validate_features(real: np.ndarray, replay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(real, dtype=np.float64)
    replay = np.asarray(replay, dtype=np.float64)
    if real.ndim != 2 or replay.ndim != 2 or real.shape[1] != replay.shape[1]:
        raise ValueError("Real/replay features must be matrices with the same feature dimension")
    if real.shape[1] < 1 or not np.isfinite(real).all() or not np.isfinite(replay).all():
        raise ValueError("Features must have a positive dimension and contain only finite values")
    return real, replay


def _clip_psd_eigenvalues(values: np.ndarray, context: str) -> np.ndarray:
    """Clip roundoff-scale PSD errors, rejecting materially negative values."""
    tolerance = 32 * np.finfo(np.float64).eps * len(values) * max(1.0, float(np.max(np.abs(values))))
    if float(values.min()) < -tolerance:
        raise ValueError(f"{context} is not positive semidefinite: minimum eigenvalue {values.min():.6g}")
    return np.maximum(values, 0.0)


def _symmetric_frechet_distance(
    real_mean: np.ndarray, real_cov: np.ndarray, replay_mean: np.ndarray, replay_cov: np.ndarray
) -> float:
    """Evaluate tr(sqrt(C_real**.5 @ C_replay @ C_real**.5)) symmetrically.

    The sandwich matrix is represented in C_real's eigenbasis, avoiding
    nonsymmetric Schur decomposition and extra dense matrix multiplications.
    Both input covariances are sample covariances of finite feature matrices.
    """
    from scipy import linalg

    real_cov = (real_cov + real_cov.T) * 0.5
    replay_cov = (replay_cov + replay_cov.T) * 0.5
    real_values, real_vectors = linalg.eigh(real_cov, check_finite=False)
    roots = np.sqrt(_clip_psd_eigenvalues(real_values, "Real covariance"))
    projected = real_vectors.T @ replay_cov @ real_vectors
    # A sample covariance is PSD; detect substantial numerical violations
    # even in directions erased by a singular real covariance.
    minimum_replay = linalg.eigvalsh(replay_cov, subset_by_index=[0, 0], check_finite=False)[0]
    replay_scale = max(1.0, float(np.linalg.norm(replay_cov, ord=np.inf)))
    replay_tolerance = 32 * np.finfo(np.float64).eps * len(real_values) * replay_scale
    if minimum_replay < -replay_tolerance:
        raise ValueError(f"Replay covariance is not positive semidefinite: minimum eigenvalue {minimum_replay:.6g}")
    sandwich = projected * roots[:, None] * roots[None, :]
    sandwich_values = linalg.eigvalsh((sandwich + sandwich.T) * 0.5, check_finite=False)
    root_trace = np.sqrt(_clip_psd_eigenvalues(sandwich_values, "Covariance sandwich")).sum()
    difference = real_mean - replay_mean
    return float(difference @ difference + np.trace(real_cov) + np.trace(replay_cov) - 2 * root_trace)


def calculate_fid(real: np.ndarray, replay: np.ndarray, backend: str = "symmetric") -> dict[str, Any]:
    """Compute FID using float64 means and unbiased sample covariances."""
    if backend not in ("symmetric", "scipy"):
        raise ValueError("FID backend must be 'symmetric' or 'scipy'")
    real, replay = _validate_features(real, replay)
    result: dict[str, Any] = {"value": None, "real_count": len(real), "replay_count": len(replay)}
    if min(len(real), len(replay)) < 2:
        return {**result, "status": "insufficient_samples"}
    if backend == "scipy":
        try:
            from pytorch_fid.fid_score import calculate_frechet_distance
        except ImportError as exc:
            raise RuntimeError("The reference FID backend requires pytorch-fid==0.3.0") from exc
    else:
        calculate_frechet_distance = _symmetric_frechet_distance
    with _blas_threads():
        value = calculate_frechet_distance(
            real.mean(axis=0),
            np.atleast_2d(np.cov(real, rowvar=False)),
            replay.mean(axis=0),
            np.atleast_2d(np.cov(replay, rowvar=False)),
        )
    if not np.isfinite(value):
        raise RuntimeError("FID calculation returned a non-finite value")
    return {**result, "value": float(value)}


def polynomial_mmd2(real: np.ndarray, replay: np.ndarray) -> float:
    """Unbiased cubic-kernel MMD2, excluding each within-domain diagonal."""
    real, replay = _validate_features(real, replay)
    if min(len(real), len(replay)) < 2:
        raise ValueError("Unbiased MMD2 requires at least two samples in each domain")
    dimension = real.shape[1]
    k_real = (real @ real.T / dimension + 1.0) ** 3
    k_replay = (replay @ replay.T / dimension + 1.0) ** 3
    k_cross = (real @ replay.T / dimension + 1.0) ** 3
    return _mmd2_from_kernels(k_real, k_replay, k_cross)


def _mmd2_from_kernels(k_real: np.ndarray, k_replay: np.ndarray, k_cross: np.ndarray) -> float:
    nr, np_ = k_cross.shape
    return float(
        (k_real.sum(dtype=np.float64) - np.trace(k_real)) / (nr * (nr - 1))
        + (k_replay.sum(dtype=np.float64) - np.trace(k_replay)) / (np_ * (np_ - 1))
        - 2.0 * k_cross.mean(dtype=np.float64)
    )


def calculate_kid(
    real: np.ndarray,
    replay: np.ndarray,
    subset_size: int = 1000,
    subsets: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Return mean and population standard deviation of subset MMD2 values."""
    if subset_size < 2 or subsets < 1:
        raise ValueError("KID requires subset_size >= 2 and subsets >= 1")
    real, replay = _validate_features(real, replay)
    effective_size = min(subset_size, len(real), len(replay))
    result: dict[str, Any] = {
        "value": None,
        "std": None,
        "real_count": len(real),
        "replay_count": len(replay),
        "subset_size": int(effective_size),
        "subsets": int(subsets),
        "seed": int(seed),
    }
    if effective_size < 2:
        return {**result, "status": "insufficient_samples"}
    rng = np.random.default_rng(seed)
    estimates = np.empty(subsets, dtype=np.float64)
    with _blas_threads():
        # Reusing small group kernels avoids repeating the expensive matrix
        # products. The cap keeps peak cached-kernel memory below about 400 MB.
        cached = max(len(real), len(replay)) <= 4096
        if cached:
            dimension = real.shape[1]
            k_real = (real @ real.T / dimension + 1.0) ** 3
            k_replay = (replay @ replay.T / dimension + 1.0) ** 3
            k_cross = (real @ replay.T / dimension + 1.0) ** 3
        for index in range(subsets):
            real_indices = rng.choice(len(real), size=effective_size, replace=False)
            replay_indices = rng.choice(len(replay), size=effective_size, replace=False)
            if cached:
                estimates[index] = _mmd2_from_kernels(
                    k_real[np.ix_(real_indices, real_indices)],
                    k_replay[np.ix_(replay_indices, replay_indices)],
                    k_cross[np.ix_(real_indices, replay_indices)],
                )
            else:
                estimates[index] = polynomial_mmd2(real[real_indices], replay[replay_indices])
    if not np.isfinite(estimates).all():
        raise RuntimeError("KID calculation returned non-finite values")
    return {**result, "value": float(estimates.mean()), "std": float(estimates.std(ddof=0))}


class DistributionFeatureCollector:
    """Collect RGB-image Inception2048 features by task and camera stream.

    Images must be uint8 NHWC RGB batches. The pretrained pytorch-fid Inception
    model performs its own bilinear resize to 299x299 and [0, 1] -> [-1, 1]
    normalization. It uses the TensorFlow-FID-compatible weights, not the
    torchvision ImageNet classifier weights.
    """

    FEATURE_MODEL = "pytorch-fid/InceptionV3-pool3-2048"

    def __init__(
        self, device: str, kid_subset_size: int = 1000, kid_subsets: int = 50,
        seed: int = 0, fid_backend: str = "symmetric",
    ):
        if kid_subset_size < 2 or kid_subsets < 1:
            raise ValueError("KID requires kid_subset_size >= 2 and kid_subsets >= 1")
        if fid_backend not in ("symmetric", "scipy"):
            raise ValueError("FID backend must be 'symmetric' or 'scipy'")
        self.device = device
        self.fid_backend = fid_backend
        self.kid_subset_size = int(kid_subset_size)
        self.kid_subsets = int(kid_subsets)
        self.seed = int(seed)
        self._features: dict[tuple[int, str], dict[str, list[np.ndarray]]] = defaultdict(
            lambda: {"real": [], "replay": []}
        )
        # Load lazily: archived features can be re-scored without a GPU,
        # downloading weights, or constructing the network.
        self.model = None
        self._torch = None

    def _load_model(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from pytorch_fid.inception import InceptionV3
        except ImportError as exc:
            raise RuntimeError("FID/KID feature extraction requires torch and pytorch-fid==0.3.0") from exc
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA features requested, but torch.cuda.is_available() is false")
        self._torch = torch
        self.model = InceptionV3(
            [InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
            resize_input=True,
            normalize_input=True,
            use_fid_inception=True,
        ).eval().to(self.device)

    def add_batch(
        self, task_id: int, real_rgbs: np.ndarray, replay_rgbs: np.ndarray, stream: str = "third"
    ) -> None:
        real, replay = np.asarray(real_rgbs), np.asarray(replay_rgbs)
        if real.ndim != 4 or replay.shape != real.shape or real.shape[-1] != 3:
            raise ValueError("Real/replay RGB batches must have the same NHWC shape with three channels")
        if real.dtype != np.uint8 or replay.dtype != np.uint8:
            raise ValueError("Real/replay RGB images must have dtype uint8")
        if not str(stream):
            raise ValueError("Camera stream name must be nonempty")
        if not len(real):
            return
        self._load_model()
        combined = np.concatenate((real, replay), axis=0)
        tensor = self._torch.from_numpy(np.ascontiguousarray(combined)).to(self.device)
        tensor = tensor.permute(0, 3, 1, 2).float() / 255.0
        with self._torch.inference_mode():
            features = self.model(tensor)[0]
            if features.shape[2:] != (1, 1):
                features = self._torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
            activations = features.flatten(1).cpu().numpy().astype(np.float32)
        if activations.shape != (2 * len(real), 2048) or not np.isfinite(activations).all():
            raise RuntimeError("Inception returned invalid pool3 activations")
        entry = self._features[(int(task_id), str(stream))]
        entry["real"].append(activations[: len(real)])
        entry["replay"].append(activations[len(real) :])

    def save_features(self, path: str | Path) -> None:
        """Atomically save reusable float32 features before expensive scoring."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata: dict[str, Any] = {"version": 1, "model": self.FEATURE_MODEL, "groups": []}
        arrays: dict[str, np.ndarray] = {}
        for index, ((task_id, stream), domains) in enumerate(sorted(self._features.items())):
            metadata["groups"].append({"index": index, "task_id": task_id, "stream": stream})
            for domain in ("real", "replay"):
                arrays[f"{index}_{domain}"] = np.concatenate(domains[domain], axis=0).astype(np.float32)
        arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
        handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
        try:
            with os.fdopen(handle, "wb") as archive:
                np.savez(archive, **arrays)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def load_features(self, path: str | Path) -> None:
        """Replace collected features with a previously saved archive."""
        loaded: dict[tuple[int, str], dict[str, list[np.ndarray]]] = {}
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("version") != 1 or metadata.get("model") != self.FEATURE_MODEL:
                raise ValueError("Unsupported Inception feature archive format/model")
            for group in metadata["groups"]:
                key = (int(group["task_id"]), str(group["stream"]))
                if key in loaded:
                    raise ValueError("Duplicate task/stream in feature archive")
                pair = [np.asarray(archive[f"{group['index']}_{domain}"], dtype=np.float32) for domain in ("real", "replay")]
                _validate_features(*pair)
                if pair[0].shape[1] != 2048:
                    raise ValueError("Archived Inception features must be 2048-dimensional")
                loaded[key] = {domain: [values] for domain, values in zip(("real", "replay"), pair)}
        self._features.clear()
        self._features.update(loaded)

    def calculate(self, *, per_camera: bool = True) -> dict[str, Any]:
        """Pool both cameras per task; optionally add camera-specific distributions."""
        groups = {
            key: {domain: np.concatenate(chunks[domain], axis=0) for domain in ("real", "replay")}
            for key, chunks in sorted(self._features.items())
        }
        cached: dict[tuple[tuple[int, str], ...], dict[str, Any]] = {}

        def score(keys: tuple[tuple[int, str], ...]) -> dict[str, Any]:
            if keys not in cached:
                arrays = [
                    np.concatenate([groups[key][domain] for key in keys], axis=0)
                    if keys else np.empty((0, 2048), dtype=np.float32)
                    for domain in ("real", "replay")
                ]
                cached[keys] = {
                    "fid": calculate_fid(*arrays, backend=self.fid_backend),
                    "kid": calculate_kid(*arrays, subset_size=self.kid_subset_size, subsets=self.kid_subsets, seed=self.seed),
                }
            return cached[keys]

        keys = tuple(groups)
        tasks = sorted({task for task, _ in keys})
        streams = sorted({stream for _, stream in keys})
        result = {
            "overall": score(keys),
            "by_task": {str(task): score(tuple(key for key in keys if key[0] == task)) for task in tasks},
        }
        if per_camera:
            result["by_stream"] = {stream: score(tuple(key for key in keys if key[1] == stream)) for stream in streams}
            result["by_task_stream"] = {
                str(task): {stream: score(((task, stream),)) for stream in streams if (task, stream) in groups}
                for task in tasks
            }
        return result


class DemoPair(NamedTuple):
    output_demo: str
    merged_demo: str
    source_file: str
    source_demo: str


class EpisodeSpec(NamedTuple):
    task_suite: str
    task_id: int
    output_demo: str
    merged_demo: str
    assembled_hdf5: Path
    raw_hdf5: Path
    target_hz: float
    action_count: int
    real_paths: dict[str, Path]
    replay_paths: dict[str, Path]


class SequentialVideoReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        self.next_index = 0
        self.cached_index = -1
        self.cached_frame: np.ndarray | None = None

    @property
    def frame_count(self) -> int:
        return int(round(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    def read_at(self, index: int) -> np.ndarray:
        if index < self.cached_index:
            raise ValueError(f"non-monotonic frame request for {self.path}: {index} < {self.cached_index}")
        if index == self.cached_index and self.cached_frame is not None:
            return self.cached_frame.copy()

        frame = None
        while self.next_index <= index:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"decode failed at frame {self.next_index}: {self.path}")
            self.cached_index = self.next_index
            self.next_index += 1
        self.cached_frame = frame
        return frame.copy()

    def close(self) -> None:
        self.capture.release()


def fixed_target_timestamps(source_ts: np.ndarray, hz: float) -> np.ndarray:
    """Build the same fixed-rate timeline used by the assembled converter."""

    timestamps = np.asarray(source_ts, dtype=np.float64).reshape(-1)
    if timestamps.size == 0:
        raise ValueError("source timestamps are empty")
    if hz <= 0:
        raise ValueError("timeline rate must be positive")
    if float(timestamps[-1]) < float(timestamps[0]):
        raise ValueError("source timestamps must be ordered")

    period = 1.0 / float(hz)
    count = int(np.floor((timestamps[-1] - timestamps[0]) / period + 1e-9)) + 1
    return float(timestamps[0]) + np.arange(count, dtype=np.float64) * period


def nearest_indices(source_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    """Return nearest source indices, preferring the earlier sample on ties."""

    source = np.asarray(source_ts, dtype=np.float64).reshape(-1)
    target = np.asarray(target_ts, dtype=np.float64).reshape(-1)
    if source.size == 0:
        raise ValueError("source timestamps are empty")
    if target.size == 0:
        return np.zeros((0,), dtype=np.int64)

    sort_indices = np.argsort(source, kind="stable")
    sorted_ts = source[sort_indices]
    insertion = np.searchsorted(sorted_ts, target, side="left")
    right = np.clip(insertion, 0, sorted_ts.size - 1)
    left = np.clip(insertion - 1, 0, sorted_ts.size - 1)
    left_distance = np.abs(target - sorted_ts[left])
    right_distance = np.abs(sorted_ts[right] - target)
    nearest_sorted = np.where(left_distance <= right_distance, left, right)
    return sort_indices[nearest_sorted]


def _validate_rgb_pair(real_rgb: np.ndarray, replay_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(real_rgb)
    replay = np.asarray(replay_rgb)
    if real.shape != replay.shape:
        raise ValueError(f"image shapes differ: Real={real.shape}, Replay={replay.shape}")
    if real.ndim != 3 or real.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB images, got {real.shape}")
    if min(real.shape[:2]) < SSIM_WINDOW_SIZE:
        raise ValueError(f"images must be at least {SSIM_WINDOW_SIZE}x{SSIM_WINDOW_SIZE}, got {real.shape[:2]}")
    return real, replay


def _compute_ssim(real_f: np.ndarray, replay_f: np.ndarray) -> float:
    """Compute SSIM for same-shaped float images using the configured window."""

    kernel = (SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE)

    mu_real = cv2.GaussianBlur(real_f, kernel, SSIM_SIGMA)
    mu_replay = cv2.GaussianBlur(replay_f, kernel, SSIM_SIGMA)
    mu_real_sq = mu_real * mu_real
    mu_replay_sq = mu_replay * mu_replay
    mu_product = mu_real * mu_replay

    variance_real = cv2.GaussianBlur(real_f * real_f, kernel, SSIM_SIGMA) - mu_real_sq
    variance_replay = cv2.GaussianBlur(replay_f * replay_f, kernel, SSIM_SIGMA) - mu_replay_sq
    covariance = cv2.GaussianBlur(real_f * replay_f, kernel, SSIM_SIGMA) - mu_product

    c1 = (SSIM_K1 * 255.0) ** 2
    c2 = (SSIM_K2 * 255.0) ** 2
    numerator = (2.0 * mu_product + c1) * (2.0 * covariance + c2)
    denominator = (mu_real_sq + mu_replay_sq + c1) * (variance_real + variance_replay + c2)
    ssim_map = numerator / denominator

    pad = (SSIM_WINDOW_SIZE - 1) // 2
    valid = ssim_map[pad:-pad, pad:-pad, ...]
    return float(np.mean(valid))


def compute_rgb_ssim(real_rgb: np.ndarray, replay_rgb: np.ndarray) -> float:
    """Compute RGB SSIM with the approved 11x11 Gaussian window."""

    real, replay = _validate_rgb_pair(real_rgb, replay_rgb)
    return _compute_ssim(real.astype(np.float64), replay.astype(np.float64))


def compute_luma_normalized_ssim(
    real_rgb: np.ndarray,
    replay_rgb: np.ndarray,
) -> tuple[float, float, float, float]:
    """Match Replay mean luma to Real, then return grayscale SSIM and luma statistics."""

    real, replay = _validate_rgb_pair(real_rgb, replay_rgb)
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    real_luma = real.astype(np.float64) @ weights
    replay_luma = replay.astype(np.float64) @ weights
    real_mean = float(np.mean(real_luma))
    replay_mean = float(np.mean(replay_luma))
    mean_delta = real_mean - replay_mean
    replay_luma_normalized = np.clip(replay_luma + mean_delta, 0.0, 255.0)
    normalized_ssim = _compute_ssim(real_luma, replay_luma_normalized)
    return normalized_ssim, real_mean, replay_mean, mean_delta


def compute_rgb_mae(real_rgb: np.ndarray, replay_rgb: np.ndarray) -> tuple[float, float]:
    """Return RGB MAE in both 0-255 and normalized 0-1 scales."""

    real, replay = _validate_rgb_pair(real_rgb, replay_rgb)
    mae_255 = float(np.mean(np.abs(real.astype(np.float32) - replay.astype(np.float32))))
    return mae_255, mae_255 / 255.0


def _validate_rgb_batches(
    real_rgbs: np.ndarray,
    replay_rgbs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(real_rgbs)
    replay = np.asarray(replay_rgbs)
    if real.shape != replay.shape:
        raise ValueError(f"image batch shapes differ: Real={real.shape}, Replay={replay.shape}")
    if real.ndim != 4 or real.shape[3] != 3:
        raise ValueError(f"expected NxHxWx3 RGB image batches, got {real.shape}")
    if real.shape[0] == 0:
        raise ValueError("image batches are empty")
    if min(real.shape[1:3]) < SSIM_WINDOW_SIZE:
        raise ValueError(
            f"images must be at least {SSIM_WINDOW_SIZE}x{SSIM_WINDOW_SIZE}, got {real.shape[1:3]}"
        )
    return real, replay


def _compute_torch_ssim(real: Any, replay: Any, kernel: Any) -> Any:
    import torch.nn.functional as torch_functional

    channels = int(real.shape[1])
    channel_kernel = kernel.expand(channels, 1, SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE)

    def blur(image: Any) -> Any:
        return torch_functional.conv2d(image, channel_kernel, groups=channels)

    mu_real = blur(real)
    mu_replay = blur(replay)
    mu_real_sq = mu_real * mu_real
    mu_replay_sq = mu_replay * mu_replay
    mu_product = mu_real * mu_replay
    variance_real = blur(real * real) - mu_real_sq
    variance_replay = blur(replay * replay) - mu_replay_sq
    covariance = blur(real * replay) - mu_product

    c1 = (SSIM_K1 * 255.0) ** 2
    c2 = (SSIM_K2 * 255.0) ** 2
    numerator = (2.0 * mu_product + c1) * (2.0 * covariance + c2)
    denominator = (mu_real_sq + mu_replay_sq + c1) * (
        variance_real + variance_replay + c2
    )
    return (numerator / denominator).mean(dim=(1, 2, 3))


def compute_image_metrics_batch(
    real_rgbs: np.ndarray,
    replay_rgbs: np.ndarray,
    device: str,
) -> dict[str, np.ndarray]:
    """Compute all per-image metrics on CPU or as one CUDA batch."""

    real, replay = _validate_rgb_batches(real_rgbs, replay_rgbs)
    if device == "cpu":
        values: dict[str, list[float]] = defaultdict(list)
        for real_rgb, replay_rgb in zip(real, replay, strict=True):
            normalized_ssim, real_mean, replay_mean, mean_delta = (
                compute_luma_normalized_ssim(real_rgb, replay_rgb)
            )
            mae_255, mae_01 = compute_rgb_mae(real_rgb, replay_rgb)
            values["ssim_rgb"].append(compute_rgb_ssim(real_rgb, replay_rgb))
            values["ssim_luma_normalized"].append(normalized_ssim)
            values["real_luma_mean"].append(real_mean)
            values["replay_luma_mean"].append(replay_mean)
            values["luma_mean_delta"].append(mean_delta)
            values["mae_255"].append(mae_255)
            values["mae_01"].append(mae_01)
        return {name: np.asarray(metric_values, dtype=np.float64) for name, metric_values in values.items()}
    if device != "cuda":
        raise ValueError(f"unsupported metric device: {device}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("CUDA metrics require PyTorch") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is false")

    real_tensor = torch.from_numpy(np.ascontiguousarray(real)).to("cuda").permute(0, 3, 1, 2).float()
    replay_tensor = (
        torch.from_numpy(np.ascontiguousarray(replay)).to("cuda").permute(0, 3, 1, 2).float()
    )
    gaussian_1d = cv2.getGaussianKernel(SSIM_WINDOW_SIZE, SSIM_SIGMA, cv2.CV_64F)
    gaussian_2d = (gaussian_1d @ gaussian_1d.T).astype(np.float32)
    kernel = torch.from_numpy(gaussian_2d).to("cuda").reshape(1, 1, SSIM_WINDOW_SIZE, SSIM_WINDOW_SIZE)
    luma_weights = torch.tensor(
        [0.2126, 0.7152, 0.0722],
        dtype=torch.float32,
        device="cuda",
    ).reshape(1, 3, 1, 1)

    with torch.inference_mode():
        ssim_rgb = _compute_torch_ssim(real_tensor, replay_tensor, kernel)
        real_luma = (real_tensor * luma_weights).sum(dim=1, keepdim=True)
        replay_luma = (replay_tensor * luma_weights).sum(dim=1, keepdim=True)
        real_mean = real_luma.mean(dim=(1, 2, 3))
        replay_mean = replay_luma.mean(dim=(1, 2, 3))
        mean_delta = real_mean - replay_mean
        replay_luma_normalized = torch.clamp(
            replay_luma + mean_delta.reshape(-1, 1, 1, 1),
            0.0,
            255.0,
        )
        ssim_luma = _compute_torch_ssim(real_luma, replay_luma_normalized, kernel)
        mae_255 = torch.abs(real_tensor - replay_tensor).mean(dim=(1, 2, 3))
        packed = torch.stack(
            (
                ssim_rgb,
                ssim_luma,
                real_mean,
                replay_mean,
                mean_delta,
                mae_255,
                mae_255 / 255.0,
            ),
            dim=1,
        ).cpu().numpy()

    names = (
        "ssim_rgb",
        "ssim_luma_normalized",
        "real_luma_mean",
        "replay_luma_mean",
        "luma_mean_delta",
        "mae_255",
        "mae_01",
    )
    return {name: packed[:, index].astype(np.float64) for index, name in enumerate(names)}


def compute_rgb_zncc_batch(
    real_rgbs: np.ndarray,
    replay_rgbs: np.ndarray,
    device: str,
) -> np.ndarray:
    """Compute one global RGB ZNCC score per aligned image pair."""

    real, replay = _validate_rgb_batches(real_rgbs, replay_rgbs)
    epsilon = 1e-12
    if device == "cpu":
        real_flat = real.astype(np.float64).reshape(real.shape[0], -1)
        replay_flat = replay.astype(np.float64).reshape(replay.shape[0], -1)
        real_centered = real_flat - real_flat.mean(axis=1, keepdims=True)
        replay_centered = replay_flat - replay_flat.mean(axis=1, keepdims=True)
        numerator = np.sum(real_centered * replay_centered, axis=1)
        real_energy = np.sum(real_centered * real_centered, axis=1)
        replay_energy = np.sum(replay_centered * replay_centered, axis=1)
        denominator = np.sqrt(real_energy * replay_energy)
        scores = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > epsilon,
        )
        both_flat = (real_energy <= epsilon) & (replay_energy <= epsilon)
        scores[both_flat] = np.all(real_flat[both_flat] == replay_flat[both_flat], axis=1)
        return np.clip(scores, -1.0, 1.0)
    if device != "cuda":
        raise ValueError(f"unsupported metric device: {device}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("CUDA metrics require PyTorch") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is false")

    real_tensor = (
        torch.from_numpy(np.ascontiguousarray(real))
        .to("cuda")
        .reshape(real.shape[0], -1)
        .float()
    )
    replay_tensor = (
        torch.from_numpy(np.ascontiguousarray(replay))
        .to("cuda")
        .reshape(replay.shape[0], -1)
        .float()
    )
    with torch.inference_mode():
        real_centered = real_tensor - real_tensor.mean(dim=1, keepdim=True)
        replay_centered = replay_tensor - replay_tensor.mean(dim=1, keepdim=True)
        numerator = (real_centered * replay_centered).sum(dim=1)
        real_energy = (real_centered * real_centered).sum(dim=1)
        replay_energy = (replay_centered * replay_centered).sum(dim=1)
        denominator = torch.sqrt(real_energy * replay_energy)
        scores = torch.where(
            denominator > epsilon,
            numerator / torch.clamp_min(denominator, epsilon),
            torch.zeros_like(numerator),
        )
        both_flat = (real_energy <= epsilon) & (replay_energy <= epsilon)
        identical = torch.all(real_tensor == replay_tensor, dim=1)
        scores = torch.where(both_flat & identical, torch.ones_like(scores), scores)
        return torch.clamp(scores, -1.0, 1.0).cpu().numpy().astype(np.float64)


def _demo_index(name: str) -> int:
    match = re.fullmatch(r"demo_(\d+)", str(name))
    if match is None:
        raise ValueError(f"invalid demo name: {name}")
    return int(match.group(1))


def load_failure_indices(path: Path) -> set[int]:
    """Read merged-demo indices that failed during replay."""

    if not path.is_file():
        return set()
    failed: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            for values in record.values():
                failed.update(int(value) for value in values)
    return failed


def build_demo_pairs(manifest_rows: list[dict[str, Any]], failed_indices: set[int]) -> list[DemoPair]:
    """Map compact successful Replay IDs back to merged/source demo identities."""

    ordered = sorted(manifest_rows, key=lambda row: _demo_index(str(row["merged_demo"])))
    successful = [row for row in ordered if _demo_index(str(row["merged_demo"])) not in failed_indices]
    has_output_demo = ["output_demo" in row for row in successful]
    if any(has_output_demo) and not all(has_output_demo):
        missing = [str(row["merged_demo"]) for row in successful if "output_demo" not in row]
        raise ValueError(f"Manifest has an incomplete output_demo mapping; missing: {missing}")

    pairs = [
        DemoPair(
            output_demo=(
                str(row["output_demo"])
                if all(has_output_demo)
                else f"demo_{output_index}"
            ),
            merged_demo=str(row["merged_demo"]),
            source_file=str(row["source_file"]),
            source_demo=str(row.get("source_demo", "demo_0")),
        )
        for output_index, row in enumerate(successful)
    ]
    for pair in pairs:
        _demo_index(pair.output_demo)
    output_names = [pair.output_demo for pair in pairs]
    if len(output_names) != len(set(output_names)):
        raise ValueError(f"Manifest has duplicate output_demo values: {output_names}")
    return sorted(pairs, key=lambda pair: _demo_index(pair.output_demo))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _resolve_recorded_path(recorded_path: str, fallback_root: Path) -> Path:
    recorded = Path(recorded_path).expanduser()
    if recorded.is_file():
        return recorded.resolve()

    # Keep the episode hierarchy when the dataset was copied to another machine.
    parts = recorded.parts
    if fallback_root.name in parts:
        relative = Path(*parts[parts.index(fallback_root.name) + 1 :])
        relocated = fallback_root / relative
        if relocated.is_file():
            return relocated.resolve()

    # Raw recordings keep <task>/<episode>/episode_0000.hdf5 under the dataset root.
    if recorded.name == "episode_0000.hdf5" and recorded.parent.parent.name.startswith("task"):
        relocated = fallback_root / recorded.parent.parent.name / recorded.parent.name / recorded.name
        if relocated.is_file():
            return relocated.resolve()

    direct = fallback_root / recorded.name
    if direct.is_file():
        return direct.resolve()

    raise FileNotFoundError(f"recorded path is unavailable: {recorded_path} (searched {fallback_root})")


def _assert_files(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing input files:\n" + "\n".join(str(path) for path in missing))


def discover_episode_specs(
    *,
    raw_root: Path,
    assembled_root: Path,
    replayed_root: Path,
    video_root: Path,
    task_suite: str,
    task_ids: list[int],
) -> list[EpisodeSpec]:
    """Resolve compact Replay demos to their assembled and raw media inputs."""

    specs: list[EpisodeSpec] = []
    for task_id in task_ids:
        manifest_path = replayed_root / "batch_manifests" / f"{task_suite}_task{task_id}_manifest.jsonl"
        failure_path = replayed_root / "failure_records" / f"{task_suite}_task{task_id}_failures.jsonl"
        replayed_hdf5 = replayed_root / f"{task_suite}_task{task_id}_replayed_demo.hdf5"
        _assert_files([manifest_path, replayed_hdf5])

        pairs = build_demo_pairs(_load_jsonl(manifest_path), load_failure_indices(failure_path))
        with h5py.File(replayed_hdf5, "r") as replayed_file:
            replay_names = sorted(replayed_file["data"].keys(), key=_demo_index)
            expected_names = [pair.output_demo for pair in pairs]
            if replay_names != expected_names:
                raise ValueError(
                    f"Replay HDF5 demo names do not match compact manifest mapping for task {task_id}: "
                    f"expected {expected_names}, got {replay_names}"
                )

            for pair in pairs:
                assembled_hdf5 = _resolve_recorded_path(pair.source_file, assembled_root)
                with h5py.File(assembled_hdf5, "r") as assembled_file:
                    actions = assembled_file[f"data/{pair.source_demo}/actions"]
                    action_count = int(actions.shape[0])
                    target_hz = float(actions.attrs["target_hz"])
                    raw_hdf5 = _resolve_recorded_path(str(actions.attrs["source_hdf5"]), raw_root)
                    master_samples = int(actions.attrs.get("master_samples", action_count))
                if master_samples != action_count:
                    raise ValueError(
                        f"assembled master/action length mismatch for {assembled_hdf5}: "
                        f"{master_samples} vs {action_count}"
                    )

                replay_action_count = int(replayed_file[f"data/{pair.output_demo}/actions"].shape[0])
                if replay_action_count != action_count:
                    raise ValueError(
                        f"Real/Replay action length mismatch for task {task_id}/{pair.output_demo}: "
                        f"{action_count} vs {replay_action_count}"
                    )

                raw_stem = raw_hdf5.with_suffix("")
                real_paths = {
                    "third": Path(f"{raw_stem}_third_camera.mp4"),
                    "wrist": Path(f"{raw_stem}_wrist_camera.mp4"),
                    "tactile_left": Path(f"{raw_stem}_tactile_left_rectify.mp4"),
                    "tactile_right": Path(f"{raw_stem}_tactile_right_rectify.mp4"),
                }
                replay_task_root = video_root / f"{task_suite}_task{task_id}"
                replay_paths = {
                    "third": replay_task_root / "videos" / f"{pair.output_demo}_agentview_rgb.mp4",
                    "wrist": replay_task_root / "videos" / f"{pair.output_demo}_eye_in_hand_rgb.mp4",
                    "tactile_left": replay_task_root
                    / "tactile_outputs"
                    / f"{pair.output_demo}_xense_left_tactile_rgb.mp4",
                    "tactile_right": replay_task_root
                    / "tactile_outputs"
                    / f"{pair.output_demo}_xense_right_tactile_rgb.mp4",
                }
                _assert_files([raw_hdf5, *real_paths.values(), *replay_paths.values()])
                specs.append(
                    EpisodeSpec(
                        task_suite=task_suite,
                        task_id=int(task_id),
                        output_demo=pair.output_demo,
                        merged_demo=pair.merged_demo,
                        assembled_hdf5=assembled_hdf5,
                        raw_hdf5=raw_hdf5,
                        target_hz=target_hz,
                        action_count=action_count,
                        real_paths=real_paths,
                        replay_paths=replay_paths,
                    )
                )
    return specs


def compare_episode(
    spec: EpisodeSpec,
    *,
    max_frames: int | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    fid_collector: Any = None,
    visual_metrics: Any = None,
) -> list[dict[str, Any]]:
    """Compute aligned per-frame metrics for one compact Replay episode."""

    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    timestamp_keys = {
        "third": "timestamps/images/third_camera",
        "wrist": "timestamps/images/wrist_camera",
        "tactile_left": "timestamps/tactile_images/left",
        "tactile_right": "timestamps/tactile_images/right",
    }
    with h5py.File(spec.raw_hdf5, "r") as raw_file:
        timestamps_by_stream = {
            stream: np.asarray(raw_file[key][()], dtype=np.float64).reshape(-1)
            for stream, key in timestamp_keys.items()
        }

    master_ts = fixed_target_timestamps(timestamps_by_stream["third"], spec.target_hz)
    if master_ts.size != spec.action_count:
        raise ValueError(
            f"reconstructed master/action length mismatch for {spec.raw_hdf5}: "
            f"{master_ts.size} vs {spec.action_count}"
        )
    comparison_ts = master_ts if max_frames is None else master_ts[:max_frames]

    rows: list[dict[str, Any]] = []
    for stream in timestamp_keys:
        source_ts = timestamps_by_stream[stream]
        if np.any(np.diff(source_ts) < 0):
            raise ValueError(f"timestamps are not monotonic for {spec.raw_hdf5}:{timestamp_keys[stream]}")
        real_indices = nearest_indices(source_ts, comparison_ts)
        valid_targets = (comparison_ts >= source_ts[0]) & (comparison_ts <= source_ts[-1])

        real_reader = SequentialVideoReader(spec.real_paths[stream])
        replay_reader = SequentialVideoReader(spec.replay_paths[stream])
        try:
            if real_reader.frame_count != source_ts.size:
                raise ValueError(
                    f"Real frame/timestamp mismatch for {spec.real_paths[stream]}: "
                    f"{real_reader.frame_count} vs {source_ts.size}"
                )
            if replay_reader.frame_count != spec.action_count:
                raise ValueError(
                    f"Replay frame/action mismatch for {spec.replay_paths[stream]}: "
                    f"{replay_reader.frame_count} vs {spec.action_count}"
                )

            pending_rows: list[dict[str, Any]] = []
            pending_real: list[np.ndarray] = []
            pending_replay: list[np.ndarray] = []

            def flush_pending() -> None:
                if not pending_rows:
                    return
                real_batch = np.stack(pending_real)
                replay_batch = np.stack(pending_replay)
                if stream.startswith("tactile_"):
                    metrics = compute_image_metrics_batch(
                        real_batch,
                        replay_batch,
                        device=device,
                    )
                else:
                    metrics = {
                        "zncc": compute_rgb_zncc_batch(
                            real_batch,
                            replay_batch,
                            device=device,
                        )
                    }
                    if visual_metrics is not None:
                        metrics.update(visual_metrics.compute(real_batch, replay_batch))
                    if fid_collector is not None:
                        fid_collector.add_batch(
                            spec.task_id,
                            real_batch,
                            replay_batch,
                            stream=stream,
                        )
                for pending_index, row in enumerate(pending_rows):
                    row.update({name: float(values[pending_index]) for name, values in metrics.items()})
                    rows.append(row)
                pending_rows.clear()
                pending_real.clear()
                pending_replay.clear()

            for frame_index, target_timestamp in enumerate(comparison_ts):
                replay_bgr = replay_reader.read_at(frame_index)
                if not bool(valid_targets[frame_index]):
                    continue
                real_frame_index = int(real_indices[frame_index])
                real_bgr = real_reader.read_at(real_frame_index)
                if real_bgr.shape != replay_bgr.shape:
                    raise ValueError(
                        f"native image shapes differ for {stream}: "
                        f"Real={real_bgr.shape}, Replay={replay_bgr.shape}"
                    )

                real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
                replay_rgb = cv2.cvtColor(replay_bgr, cv2.COLOR_BGR2RGB)
                real_timestamp = float(source_ts[real_frame_index])
                pending_rows.append(
                    {
                        "task_suite": spec.task_suite,
                        "task_id": spec.task_id,
                        "output_demo": spec.output_demo,
                        "merged_demo": spec.merged_demo,
                        "source_hdf5": str(spec.raw_hdf5),
                        "frame_index": frame_index,
                        "stream": stream,
                        "real_frame_index": real_frame_index,
                        "real_timestamp": real_timestamp,
                        "target_timestamp": float(target_timestamp),
                        "timestamp_error_ms": abs(real_timestamp - float(target_timestamp)) * 1000.0,
                    }
                )
                pending_real.append(real_rgb)
                pending_replay.append(replay_rgb)
                if len(pending_rows) == batch_size:
                    flush_pending()
            flush_pending()
        finally:
            real_reader.close()
            replay_reader.close()
    return rows


def validate_episode_media(spec: EpisodeSpec) -> None:
    """Validate timeline, frame counts, and native image sizes without decoding all frames."""

    timestamp_keys = {
        "third": "timestamps/images/third_camera",
        "wrist": "timestamps/images/wrist_camera",
        "tactile_left": "timestamps/tactile_images/left",
        "tactile_right": "timestamps/tactile_images/right",
    }
    with h5py.File(spec.raw_hdf5, "r") as raw_file:
        timestamps_by_stream = {
            stream: np.asarray(raw_file[key][()], dtype=np.float64).reshape(-1)
            for stream, key in timestamp_keys.items()
        }
    master_ts = fixed_target_timestamps(timestamps_by_stream["third"], spec.target_hz)
    if master_ts.size != spec.action_count:
        raise ValueError(
            f"reconstructed master/action length mismatch for {spec.raw_hdf5}: "
            f"{master_ts.size} vs {spec.action_count}"
        )

    for stream, source_ts in timestamps_by_stream.items():
        real_reader = SequentialVideoReader(spec.real_paths[stream])
        replay_reader = SequentialVideoReader(spec.replay_paths[stream])
        try:
            if real_reader.frame_count != source_ts.size:
                raise ValueError(
                    f"Real frame/timestamp mismatch for {spec.real_paths[stream]}: "
                    f"{real_reader.frame_count} vs {source_ts.size}"
                )
            if replay_reader.frame_count != spec.action_count:
                raise ValueError(
                    f"Replay frame/action mismatch for {spec.replay_paths[stream]}: "
                    f"{replay_reader.frame_count} vs {spec.action_count}"
                )
            real_width = int(round(real_reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            real_height = int(round(real_reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            replay_width = int(round(replay_reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            replay_height = int(round(replay_reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if (real_width, real_height) != (replay_width, replay_height):
                raise ValueError(
                    f"native image sizes differ for {stream}: "
                    f"Real={(real_width, real_height)}, Replay={(replay_width, replay_height)}"
                )
        finally:
            real_reader.close()
            replay_reader.close()


def _metric_stats(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "p05": float(np.percentile(array, 5)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def _aggregate_modalities(rows: list[dict[str, Any]]) -> dict[str, Any]:
    visual_rows = [row for row in rows if row["stream"] in ("third", "wrist")]
    tactile_rows = [row for row in rows if str(row["stream"]).startswith("tactile_")]
    return {
        "visual": {
            "streams": ["third", "wrist"],
            **{metric: _metric_stats([float(row[metric]) for row in visual_rows
                                     if row.get(metric) is not None])
               for metric in VISUAL_PAIR_METRICS},
            "zncc": _metric_stats(
                [float(row["zncc"]) for row in visual_rows if row.get("zncc") is not None]
            ),
        },
        "tactile": {
            "streams": ["tactile_left", "tactile_right"],
            "ssim_rgb": _metric_stats(
                [float(row["ssim_rgb"]) for row in tactile_rows if row.get("ssim_rgb") is not None]
            ),
            "mae_255": _metric_stats(
                [float(row["mae_255"]) for row in tactile_rows if row.get("mae_255") is not None]
            ),
            "mae_01": _metric_stats(
                [float(row["mae_01"]) for row in tactile_rows if row.get("mae_01") is not None]
            ),
        },
    }


def _task_summary_row(
    task_id: int, aggregate: dict[str, Any], action_mae: dict[str, float],
) -> dict[str, Any]:
    """One Firm task: pool both visual cameras and preserve tactile averaging."""
    visual, tactile = aggregate["visual"], aggregate["tactile"]
    clip_distance = visual["clip_cosine_distance"].get("mean")
    dino_distance = visual["dino_cosine_distance"].get("mean")
    return {
        "task": f"task {task_id // 2 + 1} firm",
        "task_id": task_id,
        "clip_cosine_similarity": None if clip_distance is None else 1.0 - clip_distance,
        "dino_cosine_similarity": None if dino_distance is None else 1.0 - dino_distance,
        "clip_cosine_distance": clip_distance,
        "dino_cosine_distance": dino_distance,
        "lpips": visual["lpips"].get("mean"),
        "fid": visual["fid"].get("value"),
        "kid": visual["kid"].get("value"),
        "kid_std": visual["kid"].get("std"),
        "tactile_ssim": tactile["ssim_rgb"].get("mean"),
        "tactile_mae": tactile["mae_01"].get("mean"),
        "action_mae": action_mae.get(str(task_id)),
        "visual_frame_count": visual["clip_cosine_distance"].get("count", 0),
        "tactile_frame_count": tactile["ssim_rgb"].get("count", 0),
    }


def _episode_summary_rows(per_frame_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact per-episode/camera means with source paths for locating outliers."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    identity_fields = ("task_id", "output_demo", "merged_demo", "source_hdf5", "stream")
    for row in per_frame_rows:
        groups[tuple(row[field] for field in identity_fields)].append(row)
    summaries = []
    for key in sorted(groups, key=lambda item: (int(item[0]), _demo_index(str(item[1])), str(item[4]))):
        rows = groups[key]
        summary = dict(zip(identity_fields, key, strict=True))
        summary.update(
            frame_count=len(rows),
            first_frame=min(row["frame_index"] for row in rows),
            last_frame=max(row["frame_index"] for row in rows),
            timestamp_error_ms_max=max((row.get("timestamp_error_ms", 0.0) for row in rows), default=0.0),
        )
        for metric in (*VISUAL_PAIR_METRICS, "ssim_rgb", "mae_01"):
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            summary[metric] = float(np.mean(values)) if values else None
        summaries.append(summary)
    return summaries


def _dataset_summary(per_frame_rows: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    by_task: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_frame_rows:
        by_task[int(row["task_id"])].append(row)
    return {
        "metadata": metadata,
        "frame_row_count": len(per_frame_rows),
        "episode_stream_count": len({(row["task_id"], row["output_demo"], row["stream"]) for row in per_frame_rows}),
        "aggregate_overall": _aggregate_modalities(per_frame_rows),
        "aggregate_by_task": {str(task): _aggregate_modalities(rows) for task, rows in sorted(by_task.items())},
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_experiment_results(summary: dict[str, Any]) -> str:
    """Render one table with explicit metric directions and action-value provenance."""
    metadata = summary.get("metadata", {})
    limit = metadata.get("max_frames_per_episode")
    frame_scope = "全部有效对齐帧" if limit is None else f"每条轨迹前 {limit} 个对齐帧"
    columns = (
        ("Task", "task"), ("CLIP cosine ↑", "clip_cosine_similarity"),
        ("DINOv2 cosine ↑", "dino_cosine_similarity"), ("LPIPS ↓", "lpips"),
        ("FID ↓", "fid"), ("KID ↓", "kid"),
        ("SSIM tactile ↑", "tactile_ssim"), ("MAE tactile ↓", "tactile_mae"),
        ("MAE action ↓", "action_mae"),
    )
    def number(value: Any) -> str:
        return "—" if value is None else f"{value:.6f}"
    lines = [
        "Firm Real / Replay 图像比较",
        f"源任务 0/2/4 → task 1/2/3 firm；{metadata.get('episode_count', '—')} 条轨迹；5 Hz；{frame_scope}。",
        "视觉 = third + wrist 的全部有效帧合并；触觉沿用左右传感器有效帧均值，MAE 范围为 [0,1]。",
        "", "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in summary["task_rows"]:
        lines.append("| " + " | ".join(str(row[key]) if key == "task" else number(row.get(key))
                                        for _, key in columns) + " |")
    lines.extend([
        "| 理想参考值 | 1 | 1 | 0 | 0 | 0（总体值） | 1 | 0 | 0 |",
        "| 较好的判断依据 | 无通用阈值，需同模型对照 | 无通用阈值，需同模型对照 | 同设置下越低越好 | 同数据/样本量下越低越好 | 同设置下接近 0，结合估计波动 | 同尺寸/对齐下接近 1 | 按像素误差容许范围 | 按动作单位与归一化 |",
    ])
    visual = summary["aggregate_overall"]["visual"]
    lines.extend([
        "",
        "理想参考值不是合格线；上述指标没有适用于本批 Real/Replay 图像的统一优秀阈值。",
        "具体阈值应由本项目人工确认的匹配/错配样本确定，不能仅因 CLIP 超过 0.7 或 SSIM 超过 0.9 就断言匹配很好。",
        "触觉 MAE(0-1) × 255 为平均每通道像素误差；例如 0.02 对应 5.1/255，仅是量纲换算。",
        "CLIP/DINOv2 显示余弦相似度 = 1 - 余弦距离；原始距离保留在 CSV/JSON。",
        "各指标尺度不同，不能跨列按数值大小排名；不把 LPIPS/FID/KID 强行换算成百分比。",
        "这些指标描述特征/外观/分布接近程度，本次数值本身不是匹配准确率或成功率。",
        "FID/KID 在每个 Task 的两路视觉特征集合上重新计算，不是逐帧分数平均。",
    ])
    kid = metadata.get("kid", {})
    lines.append(f"KID 为未乘 1000 的无偏估计；子集 {kid.get('subset_size', '—')}，重复 {kid.get('subsets', '—')}，"
                 f"seed={kid.get('seed', '—')}；CSV 中 kid_std 为子集标准差。")
    lines.append("KID 的有限样本无偏估计可为负，理想总体值 0 不意味着每次估计都恰好为 0。")
    action = metadata.get("action_mae", {})
    if action.get("values"):
        lines.append("MAE action 沿用用户提供的值，本次未重新计算；不与视觉/触觉统计混算。")
    else:
        lines.append("MAE action 未提供，表中留空；可用 --action-mae 按 --task-ids 顺序传入已有结果。")
    for key, label in (("clip_cosine_distance", "CLIP cosine"), ("dino_cosine_distance", "DINOv2 cosine")):
        distance = visual[key].get("mean")
        lines.append(f"Firm 总体 {label} = {number(None if distance is None else 1.0 - distance)}。")
    lines.extend([
        "",
        "定位异常轨迹：查看 episode_summary.csv 的 task_id、output_demo、stream、source_hdf5。",
        f"Real: {metadata.get('raw_root', '—')}",
        f"Replay: {metadata.get('replayed_root', '—')}",
        f"Replay videos: {metadata.get('video_root', '—')}",
        f"计算用时: {metadata.get('elapsed_seconds', '—')} 秒；模型与参数详见 dataset_summary.json。",
    ])
    return "\n".join(lines) + "\n"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def write_outputs(
    per_frame_rows: list[dict[str, Any]],
    output_dir: Path,
    metadata: dict[str, Any],
    fid_summary: dict[str, Any],
) -> None:
    """Write just the task table, episode details, parameter record and short report."""
    if not per_frame_rows:
        raise ValueError("no valid frame comparisons were produced")
    if any(int(row["task_id"]) not in (0, 2, 4) for row in per_frame_rows):
        raise ValueError("This comparison table includes only Firm source tasks 0, 2, 4")
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_rows = _episode_summary_rows(per_frame_rows)
    _write_csv(output_dir / "episode_summary.csv", episode_rows, list(episode_rows[0]))
    summary = _dataset_summary(per_frame_rows, metadata)
    summary["aggregate_overall"]["visual"].update(fid_summary["overall"])
    action_values = metadata.get("action_mae", {}).get("values", {})
    for task_id, aggregate in summary["aggregate_by_task"].items():
        aggregate["visual"].update(fid_summary["by_task"][task_id])
    summary["task_rows"] = [
        _task_summary_row(int(task_id), aggregate, action_values)
        for task_id, aggregate in sorted(summary["aggregate_by_task"].items(), key=lambda item: int(item[0]))
    ]
    _write_csv(output_dir / "task_summary.csv", summary["task_rows"], TASK_SUMMARY_FIELDS)
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    (output_dir / "experiment_results.txt").write_text(format_experiment_results(summary), encoding="utf-8")


DIAGNOSTIC_FRAME_INDICES = (1, 11, 21, 31, 41, 51)
DIAGNOSTIC_FRAME_SHIFT = 20
DIAGNOSTIC_MAX_FRAMES = 80
DIAGNOSTIC_BRIGHTNESS_OFFSET = 30.0
DIAGNOSTIC_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
DIAGNOSTIC_CONDITIONS = ("aligned", "shifted", "plus30", "minus30", "mean_matched")
DIAGNOSTIC_SELF_CONDITIONS = ("self_shifted", "self_plus30", "self_minus30")


def diagnostic_select_episodes(specs: list[EpisodeSpec]) -> list[EpisodeSpec]:
    """Select first, middle and last compact successful episode of each task."""
    by_task: dict[int, list[EpisodeSpec]] = defaultdict(list)
    for spec in specs:
        by_task[spec.task_id].append(spec)
    selected = []
    for task_id in sorted(by_task):
        ordered = sorted(by_task[task_id], key=lambda spec: int(spec.output_demo.split("_")[-1]))
        selected.extend(ordered[index] for index in sorted({0, len(ordered) // 2, len(ordered) - 1}))
    return selected


def diagnostic_adjust_brightness(rgb: np.ndarray, offset: float) -> np.ndarray:
    """Apply a shared RGB offset, rounding and saturating rather than wrapping."""
    return np.rint(np.clip(rgb.astype(np.float32) + offset, 0.0, 255.0)).astype(np.uint8)


def diagnostic_mean_luma(rgb: np.ndarray) -> float:
    return float(np.mean(rgb.astype(np.float64) @ DIAGNOSTIC_LUMA_WEIGHTS))


def diagnostic_image_mae(real: np.ndarray, replay: np.ndarray) -> float:
    return float(np.mean(np.abs(real.astype(np.float32) - replay.astype(np.float32))))


def diagnostic_read_selected_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    reader = SequentialVideoReader(path)
    try:
        return {
            index: cv2.cvtColor(reader.read_at(index), cv2.COLOR_BGR2RGB)
            for index in sorted(set(indices))
        }
    finally:
        reader.close()


def diagnostic_compare_sampled_episode(
    spec: EpisodeSpec,
    metric: Any,
    *,
    batch_size: int,
    include_self_controls: bool,
    motion_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    with h5py.File(spec.raw_hdf5, "r") as raw:
        timestamps = {
            stream: np.asarray(raw[f"timestamps/images/{stream}_camera"][()], dtype=np.float64).reshape(-1)
            for stream in ("third", "wrist")
        }
    master = fixed_target_timestamps(timestamps["third"], spec.target_hz)
    if len(master) != spec.action_count or not np.isclose(spec.target_hz, 5.0):
        raise ValueError(f"Expected matching 5 Hz action timeline for {spec.raw_hdf5}")

    for stream, source_ts in timestamps.items():
        if np.any(np.diff(source_ts) < 0):
            raise ValueError(f"Nonmonotonic {stream} timestamps: {spec.raw_hdf5}")
        anchors = []
        for frame in DIAGNOSTIC_FRAME_INDICES:
            shifted = frame + DIAGNOSTIC_FRAME_SHIFT
            valid = shifted < min(len(master), DIAGNOSTIC_MAX_FRAMES)
            valid = valid and source_ts[0] <= master[frame] <= master[shifted] <= source_ts[-1]
            if valid:
                anchors.append(frame)
            else:
                skipped.append({"task_id": spec.task_id, "output_demo": spec.output_demo,
                                "stream": stream, "frame_index": frame,
                                "reason": "anchor or shifted time outside available first80 timestamps"})
        if not anchors:
            continue
        replay_indices = sorted(set(anchors + [frame + DIAGNOSTIC_FRAME_SHIFT for frame in anchors]))
        real_indices = dict(zip(replay_indices, nearest_indices(source_ts, master[replay_indices]).tolist()))
        real_frames = diagnostic_read_selected_frames(spec.real_paths[stream], list(real_indices.values()))
        replay_frames = diagnostic_read_selected_frames(spec.replay_paths[stream], replay_indices)
        pending: list[tuple[dict[str, Any], str, np.ndarray, np.ndarray]] = []

        def flush() -> None:
            if not pending:
                return
            values = metric.compute([item[2] for item in pending], [item[3] for item in pending])
            for name in VISUAL_PAIR_METRICS:
                if len(values[name]) != len(pending) or not np.isfinite(values[name]).all():
                    raise ValueError(f"Invalid {name} diagnostic result")
            for index, (row, condition, _, _) in enumerate(pending):
                for name in VISUAL_PAIR_METRICS:
                    row[f"{condition}_{name}"] = float(values[name][index])
            pending.clear()

        for frame in anchors:
            shifted = frame + DIAGNOSTIC_FRAME_SHIFT
            real = real_frames[real_indices[frame]]
            real_shifted = real_frames[real_indices[shifted]]
            replay, replay_shifted = replay_frames[frame], replay_frames[shifted]
            if not (real.shape == real_shifted.shape == replay.shape == replay_shifted.shape):
                raise ValueError(f"Native image sizes differ: task {spec.task_id}/{spec.output_demo}/{stream}")
            luma_delta = diagnostic_mean_luma(real) - diagnostic_mean_luma(replay)
            replay_motion, real_motion = diagnostic_image_mae(replay, replay_shifted), diagnostic_image_mae(real, real_shifted)
            row = {
                "task_id": spec.task_id, "output_demo": spec.output_demo, "merged_demo": spec.merged_demo,
                "source_hdf5": str(spec.raw_hdf5), "stream": stream, "frame_index": frame,
                "shifted_frame_index": shifted, "real_frame_index": real_indices[frame],
                "shifted_real_frame_index": real_indices[shifted], "target_timestamp": float(master[frame]),
                "shifted_target_timestamp": float(master[shifted]),
                "timestamp_error_ms": abs(float(source_ts[real_indices[frame]] - master[frame])) * 1000,
                "replay_temporal_mae_255": replay_motion, "real_temporal_mae_255": real_motion,
                "replay_motion_above_threshold": replay_motion >= motion_threshold,
                "real_motion_above_threshold": real_motion >= motion_threshold,
                "mean_match_rgb_offset": luma_delta,
            }
            rows.append(row)
            pairs = {
                "aligned": (real, replay), "shifted": (real, replay_shifted),
                "plus30": (real, diagnostic_adjust_brightness(replay, DIAGNOSTIC_BRIGHTNESS_OFFSET)),
                "minus30": (real, diagnostic_adjust_brightness(replay, -DIAGNOSTIC_BRIGHTNESS_OFFSET)),
                "mean_matched": (real, diagnostic_adjust_brightness(replay, luma_delta)),
            }
            if include_self_controls:
                pairs.update({
                    "self_shifted": (real, real_shifted),
                    "self_plus30": (real, diagnostic_adjust_brightness(real, DIAGNOSTIC_BRIGHTNESS_OFFSET)),
                    "self_minus30": (real, diagnostic_adjust_brightness(real, -DIAGNOSTIC_BRIGHTNESS_OFFSET)),
                })
            for condition, (reference, candidate) in pairs.items():
                pending.append((row, condition, reference, candidate))
                if len(pending) >= batch_size:
                    flush()
        flush()
    return rows, skipped


def diagnostic_safe_ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if abs(denominator) > 1e-12 else None


def diagnostic_summarize_metric(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    if not rows:
        return {"sample_count": 0}
    values = lambda condition: np.asarray([row[f"{condition}_{name}"] for row in rows], dtype=np.float64)
    aligned, shifted = values("aligned"), values("shifted")
    delta = shifted - aligned
    brightness_effect = (np.abs(values("plus30") - aligned) + np.abs(values("minus30") - aligned)) / 2
    temporal_effect = float(np.mean(np.abs(delta)))
    episode_deltas: dict[str, list[float]] = defaultdict(list)
    for row, difference in zip(rows, delta):
        episode_deltas[f"task{row['task_id']}/{row['output_demo']}"].append(float(difference))
    episode_means = {key: float(np.mean(value)) for key, value in sorted(episode_deltas.items())}
    result = {
        "sample_count": len(rows), "episode_count": len(episode_means),
        "aligned_mean": float(np.mean(aligned)), "shifted_mean": float(np.mean(shifted)),
        "shift_minus_aligned_mean": float(np.mean(delta)),
        "shift_minus_aligned_median": float(np.median(delta)),
        "shift_worse_fraction": float(np.mean(delta > 0)),
        "shift_tie_fraction": float(np.mean(delta == 0)),
        "paired_standardized_difference": diagnostic_safe_ratio(float(np.mean(delta)), float(np.std(delta, ddof=1)))
            if len(delta) > 1 else None,
        "episode_mean_shift_deltas": episode_means,
        "episode_macro_shift_delta": float(np.mean(list(episode_means.values()))),
        "episode_positive_shift_delta_fraction": float(np.mean(np.asarray(list(episode_means.values())) > 0)),
        "temporal_absolute_effect_mean": temporal_effect,
        "brightness_absolute_effect_mean": float(np.mean(brightness_effect)),
        "brightness_to_temporal_sensitivity_ratio": diagnostic_safe_ratio(float(np.mean(brightness_effect)), temporal_effect),
        "mean_matched_mean": float(np.mean(values("mean_matched"))),
        "mean_matched_minus_aligned_mean": float(np.mean(values("mean_matched") - aligned)),
    }
    if f"self_shifted_{name}" in rows[0]:
        self_temporal = values("self_shifted")
        self_brightness = (values("self_plus30") + values("self_minus30")) / 2
        result["same_domain_controls"] = {
            "self_temporal_mean": float(np.mean(self_temporal)),
            "self_brightness_mean": float(np.mean(self_brightness)),
            "brightness_to_temporal_ratio": diagnostic_safe_ratio(float(np.mean(self_brightness)), float(np.mean(self_temporal))),
            "temporal_greater_than_brightness_fraction": float(np.mean(self_temporal > self_brightness)),
            "reference": "same real anchor; self comparison has theoretical distance zero",
        }
    return result


def diagnostic_summarize_rows(rows: list[dict[str, Any]], motion_threshold: float) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for group in ("overall", row["stream"], f"task{row['task_id']}", f"task{row['task_id']}/{row['stream']}"):
            groups[group].append(row)
    summary = {}
    for group, group_rows in sorted(groups.items()):
        subsets = {
            "all": group_rows,
            "replay_motion_ge_threshold": [row for row in group_rows if row["replay_temporal_mae_255"] >= motion_threshold],
            "real_motion_ge_threshold": [row for row in group_rows if row["real_temporal_mae_255"] >= motion_threshold],
            "both_motion_ge_threshold": [row for row in group_rows
                                         if min(row["replay_temporal_mae_255"], row["real_temporal_mae_255"]) >= motion_threshold],
        }
        summary[group] = {subset: {name: diagnostic_summarize_metric(selected, name) for name in VISUAL_PAIR_METRICS}
                          for subset, selected in subsets.items()}
    return summary


def diagnostic_format_report(summary: dict[str, Any]) -> str:
    lines = [
        "Firm visual metric sensitivity diagnostic",
        f"Samples: {summary['sample_count']}; episodes: {summary['metadata']['sampled_episode_count']}",
        "Distances have different scales: do not compare their raw magnitudes to choose a metric.",
        "shift_worse: fraction where a +20-frame (4 s) Replay mismatch has higher distance than the aligned pair.",
        "paired_effect: mean(shifted-aligned) / sample_std(shifted-aligned); undefined values are null.",
        "brightness/temporal: mean absolute distance change for RGB offsets +/-30 divided by temporal change.",
        "This ratio tests nuisance sensitivity only when brightness is considered a nuisance for the task.",
        f"Motion subsets use native RGB temporal MAE >= {summary['metadata']['motion_mae_threshold_255']:g}/255.",
        "No static samples are silently discarded. Global MAE is a motion proxy, not a state ground-truth label.",
        "Correlated frames and only three sampled episodes/task make these exploratory diagnostics, not human preference validation.",
        "FID/KID compare unordered image distributions and cannot detect a permutation of temporal pairs.",
    ]
    for group in ("overall", "third", "wrist"):
        if group not in summary["groups"]:
            continue
        for subset in ("all", "replay_motion_ge_threshold", "both_motion_ge_threshold"):
            lines.append(f"\n{group} / {subset}")
            for name, stats in summary["groups"][group][subset].items():
                if not stats["sample_count"]:
                    lines.append(f"  {name}: n=0")
                    continue
                fmt = lambda value: "null" if value is None else f"{value:.4f}"
                lines.append(f"  {name}: n={stats['sample_count']} shift_worse={stats['shift_worse_fraction']:.3f} "
                             f"paired_effect={fmt(stats['paired_standardized_difference'])} "
                             f"brightness/temporal={fmt(stats['brightness_to_temporal_sensitivity_ratio'])} "
                             f"mean_match_delta={stats['mean_matched_minus_aligned_mean']:.6f}")
                if "same_domain_controls" in stats:
                    control = stats["same_domain_controls"]
                    lines.append(f"    Real-only control: brightness/temporal={fmt(control['brightness_to_temporal_ratio'])}; "
                                 f"temporal>brightness fraction={control['temporal_greater_than_brightness_fraction']:.3f}")
    return "\n".join(lines) + "\n"


def run_visual_diagnostic(args: argparse.Namespace) -> int:
    if args.batch_size < 1 or not np.isfinite(args.motion_mae_threshold) or args.motion_mae_threshold < 0:
        raise ValueError("batch-size must be positive and motion threshold finite/nonnegative")
    if set(args.task_ids) != {0, 2, 4} or args.task_suite != "pick_and_place":
        raise ValueError("Diagnostics require Firm tasks 0, 2, 4 in pick_and_place")
    if args.max_frames not in (None, DIAGNOSTIC_MAX_FRAMES):
        raise ValueError("Diagnostics use the first 80 aligned frames")
    roots = {name: getattr(args, name).expanduser().resolve()
             for name in ("raw_root", "assembled_root", "replayed_root", "video_root")}
    output_dir = args.output_dir.expanduser().resolve()
    paths = [output_dir / name for name in ("visual_metric_diagnostic_samples.csv", "visual_metric_diagnostic.json",
                                           "visual_metric_diagnostic.txt")]
    if not args.overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Diagnostic files already exist; use --overwrite to replace them")
    full_summary_path = output_dir / "dataset_summary.json"
    if full_summary_path.is_file():
        with full_summary_path.open(encoding="utf-8") as handle:
            full_metadata = json.load(handle)["metadata"]
        for name, root in roots.items():
            if name in full_metadata and Path(full_metadata[name]).expanduser().resolve() != root:
                raise ValueError(f"Diagnostic {name} differs from the complete evaluation in {full_summary_path}")
        if set(full_metadata.get("task_ids", [])) != {0, 2, 4}:
            raise ValueError("The existing evaluation must contain only Firm tasks 0, 2, 4")
        if full_metadata.get("max_frames_per_episode") not in (None, DIAGNOSTIC_MAX_FRAMES):
            raise ValueError("The existing evaluation must cover full trajectories or the first 80 frames")
    specs = discover_episode_specs(**roots, task_suite="pick_and_place", task_ids=[0, 2, 4])
    selected = diagnostic_select_episodes(specs)
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    metric = VisualPairMetrics(args.device)
    rows, skipped = [], []
    for index, spec in enumerate(selected, start=1):
        episode_rows, episode_skipped = diagnostic_compare_sampled_episode(
            spec, metric, batch_size=args.batch_size, include_self_controls=args.include_self_controls,
            motion_threshold=args.motion_mae_threshold,
        )
        rows.extend(episode_rows)
        skipped.extend(episode_skipped)
        print(f"[diagnostic {index}/{len(selected)}] task={spec.task_id} {spec.output_demo} anchors={len(episode_rows)}", flush=True)
    if not rows:
        raise ValueError("No valid diagnostic samples")
    summary = {
        "metadata": {
            **{name: str(root) for name, root in roots.items()},
            "task_ids": [0, 2, 4], "sampled_episode_count": len(selected),
            "selection": "first/middle/last compact successful episode per task",
            "sampled_episodes": [{"task_id": spec.task_id, "output_demo": spec.output_demo,
                                  "merged_demo": spec.merged_demo, "source_hdf5": str(spec.raw_hdf5)} for spec in selected],
            "frame_indices": DIAGNOSTIC_FRAME_INDICES, "max_frames_per_episode": DIAGNOSTIC_MAX_FRAMES,
            "target_hz": 5.0, "shift_frames": DIAGNOSTIC_FRAME_SHIFT, "shift_seconds": DIAGNOSTIC_FRAME_SHIFT / 5.0,
            "brightness_offset_255": DIAGNOSTIC_BRIGHTNESS_OFFSET,
            "mean_match": "Shared RGB offset = mean Real luma - mean Replay luma; round, clip to [0,255]",
            "motion_mae_threshold_255": args.motion_mae_threshold,
            "conditions": list(DIAGNOSTIC_CONDITIONS + (DIAGNOSTIC_SELF_CONDITIONS if args.include_self_controls else ())),
            "batch_size": args.batch_size, "visual_pair_metrics": metric.metadata,
            "interpretation": "Controlled temporal/brightness sensitivity; no human perceptual best is established",
        },
        "sample_count": len(rows), "skipped_samples": skipped,
        "groups": diagnostic_summarize_rows(rows, args.motion_mae_threshold),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with paths[1].open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    report = diagnostic_format_report(summary)
    paths[2].write_text(report, encoding="utf-8")
    print(report)
    return 0


def build_arg_parser(repo_root: Path) -> argparse.ArgumentParser:
    data_root = repo_root / "benchmarks/datasets/realworld"
    replay_root = repo_root / "benchmarks/datasets/replay/replay"
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
        description=(
            "Compare 5 Hz timestamp-aligned Real images with same-index Replay images "
            "using visual CLIP/DINOv2/LPIPS/FID/KID and tactile SSIM/MAE."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=data_root / "pick_and_place",
                        help="Raw captures (default: %(default)s).")
    parser.add_argument("--assembled-root", type=Path, default=data_root / "assembled_hdf5")
    parser.add_argument(
        "--replayed-root",
        type=Path,
        default=replay_root / "replayed_demos",
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=replay_root / "video_datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "image_similarity_results/firm_replay",
    )
    parser.add_argument("--task-suite", default="pick_and_place")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 2, 4],
                        help="Semantic Replay tasks; default: Firm tasks 0 2 4.")
    parser.add_argument("--action-mae", type=float, nargs="+",
                        help="Existing action MAE values in --task-ids order; recorded as user-provided.")
    parser.add_argument("--kid-subset-size", type=_positive_int, default=1000)
    parser.add_argument("--kid-subsets", type=_positive_int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Metric compute device. CUDA uses batched PyTorch operations.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=4,
        help="Number of aligned image pairs per metric batch (default: 4).",
    )
    parser.add_argument(
        "--max-frames",
        type=_positive_int,
        default=None,
        help="Compare only the first N aligned 5 Hz frames of every episode.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate identity, timestamps, frame counts, and image sizes without computing metrics.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing result files in --output-dir.",
    )
    diagnostic = parser.add_argument_group("Optional metric sensitivity diagnostic")
    diagnostic.add_argument("--diagnose", action="store_true",
                            help="Run Firm first80 temporal/brightness controls instead of the full comparison.")
    diagnostic.add_argument("--motion-mae-threshold", type=float, default=5.0,
                            help="Diagnostic RGB motion threshold on the 0-255 scale (default: 5).")
    diagnostic.add_argument("--include-self-controls", action="store_true",
                            help="Include Real-only controls when using --diagnose.")
    return parser


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = build_arg_parser(repo_root)
    args = parser.parse_args()
    if not args.task_ids or len(set(args.task_ids)) != len(args.task_ids) or any(task not in (0, 2, 4) for task in args.task_ids):
        parser.error("--task-ids must be distinct Firm source tasks from 0, 2, 4")
    if args.action_mae is not None and (
        len(args.action_mae) != len(args.task_ids) or not np.isfinite(args.action_mae).all() or min(args.action_mae) < 0
    ):
        parser.error("--action-mae requires one finite nonnegative value per --task-ids entry")
    if args.diagnose:
        if args.preflight_only:
            parser.error("--diagnose cannot be combined with --preflight-only")
        return run_visual_diagnostic(args)
    raw_root = args.raw_root.expanduser().resolve()
    assembled_root = args.assembled_root.expanduser().resolve()
    replayed_root = args.replayed_root.expanduser().resolve()
    video_root = args.video_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    specs = discover_episode_specs(
        raw_root=raw_root,
        assembled_root=assembled_root,
        replayed_root=replayed_root,
        video_root=video_root,
        task_suite=args.task_suite,
        task_ids=list(args.task_ids),
    )
    print(f"[preflight] resolved {len(specs)} successful Replay episodes")
    for index, spec in enumerate(specs, start=1):
        validate_episode_media(spec)
        print(
            f"[preflight {index}/{len(specs)}] task={spec.task_id} "
            f"output={spec.output_demo} merged={spec.merged_demo} "
            f"source={spec.raw_hdf5.parent.name} frames={spec.action_count} hz={spec.target_hz:g}"
        )
    if args.preflight_only:
        print("[preflight] validation complete; no metrics or output files were written")
        return 0

    result_paths = [output_dir / name for name in OUTPUT_FILES]
    existing = [path for path in result_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "result files already exist; pass --overwrite to replace them:\n"
            + "\n".join(str(path) for path in existing)
        )

    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    fid_collector = DistributionFeatureCollector(
        args.device, kid_subset_size=args.kid_subset_size, kid_subsets=args.kid_subsets, seed=args.seed,
    )
    visual_metrics = VisualPairMetrics(args.device)
    metrics_start = time.monotonic()
    per_frame_rows: list[dict[str, Any]] = []
    for index, spec in enumerate(specs, start=1):
        episode_rows = compare_episode(
            spec,
            max_frames=args.max_frames,
            device=args.device,
            batch_size=args.batch_size,
            fid_collector=fid_collector,
            visual_metrics=visual_metrics,
        )
        per_frame_rows.extend(episode_rows)
        elapsed = time.monotonic() - metrics_start
        eta = elapsed / index * (len(specs) - index)
        progress_line = (
            f"[metrics {index}/{len(specs)}] task={spec.task_id} {spec.output_demo}: "
            f"{len(episode_rows)} valid stream-frames "
            f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}"
        )
        print(progress_line)

    fid_start = time.monotonic()
    fid_line = "[fid/kid] calculating per-task and overall distributions, third + wrist pooled"
    print(fid_line)
    fid_summary = fid_collector.calculate(per_camera=False)
    fid_done_line = f"[fid] complete elapsed={_format_duration(time.monotonic() - fid_start)}"
    print(fid_done_line)

    metadata = {
        "elapsed_seconds": round(time.monotonic() - metrics_start, 2),
        "action_mae": {
            "source": "user-provided; not recomputed" if args.action_mae is not None else "not provided",
            "values": {} if args.action_mae is None else dict(zip(map(str, args.task_ids), args.action_mae, strict=True)),
        },
        "visual_aggregation": "pool all valid third + wrist frame pairs, frame-weighted means; FID/KID re-estimated per pooled set",
        "task_labels": {str(task): f"task {task // 2 + 1} firm" for task in args.task_ids},
        "task_suite": args.task_suite,
        "task_ids": list(args.task_ids),
        "episode_count": len(specs),
        "target_hz_values": sorted({spec.target_hz for spec in specs}),
        "max_frames_per_episode": args.max_frames,
        "metric_device": args.device,
        "metric_batch_size": args.batch_size,
        "raw_root": str(raw_root),
        "assembled_root": str(assembled_root),
        "replayed_root": str(replayed_root),
        "video_root": str(video_root),
        "visual_pair_metrics": visual_metrics.metadata,
        "kid": {"kernel": "(x@y/2048 + 1)^3", "estimator": "unbiased MMD squared",
                "subset_size": args.kid_subset_size, "subsets": args.kid_subsets,
                "seed": args.seed, "scale": 1, "std": "subset standard deviation, not confidence interval"},
        "zncc": {
            "streams": ["third", "wrist"],
            "colorspace": "RGB",
            "aggregation": "global per image over all HxWx3 values",
            "centering": "subtract each image's own global RGB mean",
            "range": [-1, 1],
        },
        "fid": {
            "streams": ["third", "wrist"],
            "package": "pytorch-fid==0.3.0",
            "feature_extractor": "FID InceptionV3 pool3",
            "dimensions": 2048,
            "preprocess": "uint8 RGB / 255; bilinear resize 299x299; [0,1] -> [-1,1]",
            "numerical_backend": fid_collector.fid_backend,
            "precision": "float64 covariance and symmetric eigendecomposition",
            "aggregation": "per task with third+wrist pooled; additional pooled overall",
        },
        "ssim": {
            "streams": ["tactile_left", "tactile_right"],
            "colorspace": "RGB",
            "data_range": 255,
            "window_size": SSIM_WINDOW_SIZE,
            "gaussian_sigma": SSIM_SIGMA,
            "K1": SSIM_K1,
            "K2": SSIM_K2,
        },
        "luma_normalized_ssim": {
            "streams": ["tactile_left", "tactile_right"],
            "colorspace": "Y",
            "rgb_weights": [0.2126, 0.7152, 0.0722],
            "normalization": "Replay Y += mean(Real Y) - mean(Replay Y), then clip to 0-255",
            "data_range": 255,
            "window_size": SSIM_WINDOW_SIZE,
            "gaussian_sigma": SSIM_SIGMA,
            "K1": SSIM_K1,
            "K2": SSIM_K2,
        },
        "mae": {"streams": ["tactile_left", "tactile_right"], "scales": ["0-255", "0-1"]},
    }
    write_outputs(per_frame_rows, output_dir, metadata, fid_summary)
    done_line = f"[done] episodes={len(specs)} rows={len(per_frame_rows)} elapsed={_format_duration(time.monotonic() - metrics_start)}"
    print(f"{done_line} output={output_dir}")
    print((output_dir / "experiment_results.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
