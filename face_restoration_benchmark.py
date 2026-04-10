"""
benchmarks_relight_facehallucination.py
========================================

Benchmarking suite for two related face restoration tasks:

  1. **Face Relighting** — recovering a well-lit, clean face image from a
     low-light, low-resolution capture produced by the physics-based
     degradation pipeline.

  2. **Face Hallucination / Super-Resolution** — taking the relighted
     face and restoring fine structural and texture detail at 4–8× upscale
     using a cascade of face-specific restoration networks.

Pipeline components
-------------------
  * **DegradationPipeline** — physics simulation of sensor noise, CRF
    nonlinearity, exposure loss, colour cast, downsampling, and JPEG
    compression (§ SECTION 1).
  * **FFHQDegradationDataset / LOLDataset** — paired data loaders for
    FFHQ-256 (synthetic) and LOL-v1 (real) low-light datasets (§ SECTION 2).
  * **MetricsComputer** — PSNR, SSIM, LPIPS, and ArcFace identity
    similarity evaluation (§ SECTION 3).
  * **EnhancementFrontEnd (EFE)** — Restormer-based U-Net with Retinex
    decomposition heads (§ SECTION 4).
  * **EFELoss / EFETrainer** — training infrastructure with multi-task
    loss (§ SECTION 5).
  * **run_codeformer / run_gfpgan / run_realesrgan** — subprocess wrappers
    for external pre-trained face restoration models (§ SECTION 6).
  * **Benchmark loop** — head-to-head comparison of
    ZeroDCE+{Bicubic, RealESRGAN, GFPGAN, PureSUPIR} baselines vs the
    proposed EFE+SUPIR pipeline (§ SECTION 7).

Usage
-----
  1. Set all path constants in SECTION 0 to match your local environment.
  2. Make sure the external repos (CodeFormer, GFPGAN, Real-ESRGAN, SUPIR,
     Zero-DCE) are cloned and their model weights are downloaded.
  3. Run:  python benchmarks_relight_facehallucination.py

Key references
--------------
  * Foi et al., "Practical Poissonian-Gaussian Noise Modeling…", TIP 2008
  * Grossberg & Nayar, "Modeling the Space of Camera Response Functions",
    TPAMI 2004
  * Brooks et al., "Unprocessing Images for Learned Raw Denoising",
    CVPR 2019
  * Zamir et al., "Restormer: Efficient Transformer for High-Resolution
    Image Restoration", CVPR 2022
  * Chen et al., "Zero-Reference Deep Curve Estimation for Low-Light Image
    Enhancement", CVPR 2020
"""

# ============================================================
# IMPORTS
# ============================================================

# Standard library
import io
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
import warnings
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Third-party
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

# PyTorch utilities
try:
    from pytorch_msssim import ssim as compute_ssim_torch
except ImportError:
    compute_ssim_torch = None

# Research / ML
try:
    import lpips
except ImportError:
    lpips = None

try:
    import piq
except ImportError:
    piq = None

try:
    import kornia
except ImportError:
    kornia = None

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

warnings.filterwarnings('ignore')


# ============================================================
# SECTION 0: CONFIGURATION
# ============================================================

# ---------------------------------------------------------------------------
# Directory layout — adjust these before running
# ---------------------------------------------------------------------------

#: Root directory that contains all project subdirectories.
WORK_DIR = Path('./project')

#: FFHQ-256 dataset root (PNG images expected at this path or one level deep).
FFHQ_PATH = WORK_DIR / 'data' / 'raw' / 'ffhq256'

#: LOL-v1 dataset root (contains "our485" paired low/high subdirs).
LOL_PATH = WORK_DIR / 'data' / 'raw' / 'lol_v1'

#: Directory with high-resolution ground-truth face images used at benchmark.
INPUT_DIR = WORK_DIR / 'data' / 'hr_corpus'

#: Directory where all benchmark outputs are written.
OUTPUT_DIR = WORK_DIR / 'outputs' / 'benchmark'

#: Directory where model checkpoints are stored.
CKPT_DIR = WORK_DIR / 'checkpoints'

#: Path to the trained EFE checkpoint file.
EFE_CKPT_PATH = CKPT_DIR / 'efe_latest.pt'

# External model script paths (must be cloned first)
CODEFORMER_SCRIPT = Path('/opt/CodeFormer/inference_codeformer.py')
GFPGAN_SCRIPT     = Path('/opt/GFPGAN/inference_gfpgan.py')
REALESRGAN_SCRIPT = Path('/opt/Real-ESRGAN/inference_realesrgan.py')
ZERODCE_MODEL_DIR = Path('/opt/Zero-DCE/Zero-DCE_code')
ZERODCE_CKPT      = ZERODCE_MODEL_DIR / 'snapshots' / 'Epoch99.pth'

# ---------------------------------------------------------------------------
# Benchmark hyper-parameters
# ---------------------------------------------------------------------------

#: Number of test images to sample for each benchmark experiment.
N_BENCHMARK_IMAGES = 50

#: Integer downscale factor applied to produce the low-resolution degradation.
BENCHMARK_SCALE_FACTOR = 4

#: Low-light attenuation factors to sweep over in the benchmark.
BENCHMARK_LL_FACTORS = [0.3]

#: SUPIR positive / negative conditioning prompts.
SUPIR_POS_PROMPT = "real human face, natural rough texture, pores, wrinkles, refined"
SUPIR_NEG_PROMPT = "plastic skin, waxy face, fake texture, noisy, messy"

#: Native resolution of FFHQ images used during EFE pre-training.
FFHQ_RES = 256

#: Training batch size — reduce if GPU VRAM < 16 GB.
TRAIN_BATCH_SIZE = 4

#: Number of EFE pre-training epochs.
TRAIN_EPOCHS = 50

#: Initial learning rate for AdamW.
TRAIN_LR = 2e-4


# ============================================================
# SECTION 1: DEGRADATION PIPELINE
# ============================================================

@dataclass
class DegradationConfig:
    """Configuration for a single degradation run.

    All numeric ranges are (min, max) tuples sampled uniformly at runtime.

    Attributes:
        exposure_range: Multiplicative exposure reduction applied in the
            linear (scene-irradiance) domain.
        shot_noise_factor: Scaling multiplier for Poisson (signal-dependent)
            shot noise.
        read_noise_range: Standard deviation range of Gaussian read noise
            added after sensor amplification.
        crf_type: Camera response function family — ``'parametric'``,
            ``'gamma'``, or ``'linear'``.
        gamma_range: Gamma exponent range when ``crf_type='gamma'``.
        color_temp_shift: Maximum per-channel gain deviation from 1.0,
            simulating white-balance failure.
        scale_factors: Integer downscale factors to choose from.
        jpeg_prob: Probability of applying JPEG compression after downsampling.
        jpeg_quality_range: JPEG quality integer range (0–100).
        target_resolution: Spatial size of the clean (ground-truth) image
            before downsampling begins.

    Example:
        config = DegradationConfig(exposure_range=(0.05, 0.2), scale_factors=[4])
    """

    exposure_range: Tuple[float, float] = (0.05, 0.5)
    shot_noise_factor: float = 1.0
    read_noise_range: Tuple[float, float] = (0.001, 0.02)
    crf_type: str = 'parametric'
    gamma_range: Tuple[float, float] = (1.8, 2.8)
    color_temp_shift: float = 0.15
    scale_factors: List[int] = field(default_factory=lambda: [2, 4])
    jpeg_prob: float = 0.5
    jpeg_quality_range: Tuple[int, int] = (30, 80)
    target_resolution: int = 512


@dataclass
class DegradationMetadata:
    """Records the exact parameters used for one degradation (for reproducibility).

    Attributes:
        exposure_factor: Actual exposure multiplier that was applied.
        read_noise_sigma: Actual Gaussian read-noise standard deviation.
        gamma_forward: Gamma value used in the forward CRF step.
        gamma_inverse: Gamma value used in the inverse CRF step.
        color_gains: Per-channel (R, G, B) multiplicative gains applied.
        scale_factor: Integer downscale factor that was chosen.
        jpeg_quality: JPEG quality used, or ``None`` if JPEG was skipped.
        seed: The random seed passed to the pipeline call.

    Example:
        meta = DegradationMetadata(exposure_factor=0.2, scale_factor=4)
    """

    exposure_factor: float = 1.0
    read_noise_sigma: float = 0.0
    gamma_forward: float = 2.2
    gamma_inverse: float = 1 / 2.2
    color_gains: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    scale_factor: int = 1
    jpeg_quality: Optional[int] = None
    seed: Optional[int] = None


class CRFModel:
    """Camera Response Function (CRF) modeling utilities.

    We provide parametric CRFs based on the empirical observation that most
    real camera response functions can be well-approximated by:

    1. Simple gamma curves: ``f(x) = x^gamma``
    2. S-curves: sigmoid-based with adjustable contrast and brightness
    3. Linear (identity, for testing or sensor-linear pipelines)

    For research-grade realism you should eventually use the DoRF database
    (201 real measured CRFs). This parametric version covers the essential
    nonlinearity for prototyping.

    Example:
        crf_type, params = CRFModel.sample_random_crf(rng)
        linear = CRFModel.apply_inverse(srgb, crf_type, params)
    """

    @staticmethod
    def gamma_forward(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
        """Apply forward CRF (scene irradiance → display-ready pixel value).

        Args:
            x: Input tensor in [0, 1].
            gamma: CRF gamma exponent (typically 2.2 for sRGB).

        Returns:
            Gamma-corrected tensor in [0, 1].
        """
        return torch.clamp(x, 0, 1).pow(1.0 / gamma)

    @staticmethod
    def gamma_inverse(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
        """Apply inverse CRF (pixel value → linear scene irradiance).

        Args:
            x: Input tensor in [0, 1].
            gamma: CRF gamma exponent (typically 2.2 for sRGB).

        Returns:
            Linearised tensor in [0, 1].
        """
        return torch.clamp(x, 0, 1).pow(gamma)

    @staticmethod
    def s_curve_forward(
        x: torch.Tensor, contrast: float = 5.0, brightness: float = 0.5
    ) -> torch.Tensor:
        """S-curve CRF based on a normalised sigmoid.

        Args:
            x: Input tensor in [0, 1].
            contrast: Steepness of the S-curve (range 3–10 is typical).
            brightness: Midpoint shift (0.5 = symmetric around 0.5).

        Returns:
            Tone-mapped tensor normalised to [0, 1].
        """
        x = torch.clamp(x, 1e-6, 1.0)
        s = torch.sigmoid(contrast * (x - brightness))
        s_min = torch.sigmoid(torch.tensor(contrast * (0.0 - brightness)))
        s_max = torch.sigmoid(torch.tensor(contrast * (1.0 - brightness)))
        return (s - s_min) / (s_max - s_min + 1e-8)

    @staticmethod
    def s_curve_inverse(
        y: torch.Tensor, contrast: float = 5.0, brightness: float = 0.5
    ) -> torch.Tensor:
        """Analytical inverse of :meth:`s_curve_forward`.

        Args:
            y: Tone-mapped tensor in [0, 1].
            contrast: Steepness parameter (must match the forward call).
            brightness: Midpoint shift (must match the forward call).

        Returns:
            Linearised tensor in [0, 1].
        """
        y = torch.clamp(y, 1e-6, 1 - 1e-6)
        s_min = torch.sigmoid(torch.tensor(contrast * (0.0 - brightness)))
        s_max = torch.sigmoid(torch.tensor(contrast * (1.0 - brightness)))
        s = y * (s_max - s_min) + s_min
        x = torch.log(s / (1 - s + 1e-8)) / contrast + brightness
        return torch.clamp(x, 0, 1)

    @staticmethod
    def sample_random_crf(
        rng: np.random.RandomState = None,
    ) -> Tuple[str, dict]:
        """Sample a random CRF parameterisation from a fixed prior.

        Args:
            rng: NumPy RandomState for reproducibility (new state if None).

        Returns:
            Tuple of ``(crf_type, params_dict)`` suitable for passing to
            :meth:`apply_forward` or :meth:`apply_inverse`.
        """
        if rng is None:
            rng = np.random.RandomState()
        crf_type = rng.choice(['gamma', 's_curve'], p=[0.6, 0.4])
        if crf_type == 'gamma':
            gamma = rng.uniform(1.8, 2.8)
            return crf_type, {'gamma': gamma}
        contrast = rng.uniform(3.0, 8.0)
        brightness = rng.uniform(0.4, 0.6)
        return crf_type, {'contrast': contrast, 'brightness': brightness}

    @staticmethod
    def apply_forward(
        x: torch.Tensor, crf_type: str, params: dict
    ) -> torch.Tensor:
        """Apply forward CRF with the given type and parameters.

        Args:
            x: Linear-domain tensor in [0, 1].
            crf_type: One of ``'gamma'``, ``'s_curve'``, ``'linear'``.
            params: Parameter dict as returned by :meth:`sample_random_crf`.

        Returns:
            Display-domain tensor in [0, 1].

        Raises:
            ValueError: If *crf_type* is not recognised.
        """
        if crf_type == 'gamma':
            return CRFModel.gamma_forward(x, params['gamma'])
        if crf_type == 's_curve':
            return CRFModel.s_curve_forward(x, params['contrast'], params['brightness'])
        if crf_type == 'linear':
            return torch.clamp(x, 0, 1)
        raise ValueError(f"Unknown CRF type: {crf_type}")

    @staticmethod
    def apply_inverse(
        x: torch.Tensor, crf_type: str, params: dict
    ) -> torch.Tensor:
        """Apply inverse CRF with the given type and parameters.

        Args:
            x: Display-domain tensor in [0, 1].
            crf_type: One of ``'gamma'``, ``'s_curve'``, ``'linear'``.
            params: Parameter dict as returned by :meth:`sample_random_crf`.

        Returns:
            Linear-domain tensor in [0, 1].

        Raises:
            ValueError: If *crf_type* is not recognised.
        """
        if crf_type == 'gamma':
            return CRFModel.gamma_inverse(x, params['gamma'])
        if crf_type == 's_curve':
            return CRFModel.s_curve_inverse(x, params['contrast'], params['brightness'])
        if crf_type == 'linear':
            return torch.clamp(x, 0, 1)
        raise ValueError(f"Unknown CRF type: {crf_type}")


class NoiseModel:
    """Poisson-Gaussian heteroscedastic noise model for digital camera sensors.

    Physical model (Foi et al., TIP 2008)::

        y = Poisson(x * K) / K + N(0, sigma_read²)

    Simplified per-pixel form used here::

        y = x + sqrt(x) * N(0, sigma_shot²) + N(0, sigma_read²)

    where *x* is the clean signal in linear (scene-irradiance) domain.
    The signal-dependent ``sqrt(x)`` term models photon shot noise (Poisson),
    while the signal-independent term models read/thermal noise (Gaussian).

    Example:
        noisy = NoiseModel.poisson_gaussian(clean_linear, sigma_shot=0.02)
    """

    @staticmethod
    def poisson_gaussian(
        x: torch.Tensor,
        sigma_shot: float = 0.01,
        sigma_read: float = 0.005,
    ) -> torch.Tensor:
        """Apply Poisson-Gaussian noise to a linear-domain image.

        Args:
            x: Clean image in linear domain, range [0, 1].
            sigma_shot: Shot-noise strength; scales signal-dependent noise.
            sigma_read: Read-noise strength; signal-independent Gaussian std.

        Returns:
            Noisy image tensor (values may exceed [0, 1] — clamp after CRF).
        """
        # Signal-dependent (shot) noise: variance proportional to signal strength
        shot_noise = (
            torch.randn_like(x) * torch.sqrt(torch.clamp(x, min=1e-8)) * sigma_shot
        )
        # Signal-independent (read) noise
        read_noise = torch.randn_like(x) * sigma_read
        return x + shot_noise + read_noise

    @staticmethod
    def sample_noise_params(
        rng: np.random.RandomState,
        config: DegradationConfig,
    ) -> Tuple[float, float]:
        """Sample random (sigma_shot, sigma_read) pair from config ranges.

        Args:
            rng: NumPy RandomState.
            config: Degradation configuration supplying ``read_noise_range``.

        Returns:
            ``(sigma_shot, sigma_read)`` floats.
        """
        sigma_read = rng.uniform(*config.read_noise_range)
        sigma_shot = sigma_read * rng.uniform(0.5, 2.0)
        return sigma_shot, sigma_read


class ColorModel:
    """Simulates colour temperature shifts and white-balance errors.

    In low-light photography auto white balance often fails, producing:

    * Warm casts (tungsten): boosted R, reduced B
    * Cool casts (fluorescent): boosted B/G, reduced R
    * Random noise-induced casts at very low light

    Example:
        gains = ColorModel.random_color_gains(rng, max_shift=0.15)
        colored = ColorModel.apply_color_gains(image_tensor, gains)
    """

    @staticmethod
    def random_color_gains(
        rng: np.random.RandomState,
        max_shift: float = 0.15,
    ) -> Tuple[float, float, float]:
        """Sample random per-channel gains to simulate colour cast.

        Green is kept closer to 1.0 because the human visual system is most
        sensitive to green luminance errors.

        Args:
            rng: NumPy RandomState for reproducibility.
            max_shift: Maximum absolute deviation of R and B gains from 1.0.

        Returns:
            ``(r_gain, g_gain, b_gain)`` floats.
        """
        r_gain = 1.0 + rng.uniform(-max_shift, max_shift)
        g_gain = 1.0 + rng.uniform(-max_shift * 0.5, max_shift * 0.5)
        b_gain = 1.0 + rng.uniform(-max_shift, max_shift)
        return (r_gain, g_gain, b_gain)

    @staticmethod
    def apply_color_gains(
        x: torch.Tensor,
        gains: Tuple[float, float, float],
    ) -> torch.Tensor:
        """Apply per-channel multiplicative gains to an image tensor.

        Args:
            x: Image tensor with shape ``(3, H, W)`` or ``(B, 3, H, W)``.
            gains: ``(r_gain, g_gain, b_gain)`` floats.

        Returns:
            Tensor with the same shape as *x*, gains applied per channel.
        """
        if x.dim() == 3:
            gains_tensor = torch.tensor(gains, device=x.device).view(3, 1, 1)
        else:
            gains_tensor = torch.tensor(gains, device=x.device).view(1, 3, 1, 1)
        return x * gains_tensor


class DownsampleModel:
    """Realistic anti-aliased downsampling.

    Applies a mild Gaussian blur prior to bicubic interpolation to suppress
    aliasing.  The blur kernel size scales with the downscale factor.

    Example:
        lr = DownsampleModel.bicubic_downsample(hr_tensor, scale=4)
    """

    @staticmethod
    def bicubic_downsample(x: torch.Tensor, scale: int) -> torch.Tensor:
        """Downsample by an integer factor using anti-aliased bicubic.

        Args:
            x: Image tensor with shape ``(3, H, W)`` or ``(B, 3, H, W)``.
            scale: Integer downscale factor (1 = identity).

        Returns:
            Downsampled tensor.
        """
        if scale == 1:
            return x

        # Choose anti-aliasing blur parameters proportional to the scale
        if scale >= 4:
            kernel_size, sigma = 5, 0.8 * scale / 4
        elif scale >= 2:
            kernel_size, sigma = 3, 0.5
        else:
            kernel_size, sigma = 1, 0.0

        was_3d = x.dim() == 3
        if was_3d:
            x = x.unsqueeze(0)

        if kernel_size > 1 and kornia is not None:
            x = kornia.filters.gaussian_blur2d(
                x, (kernel_size, kernel_size), (sigma, sigma)
            )

        h, w = x.shape[-2], x.shape[-1]
        x = F.interpolate(
            x,
            size=(h // scale, w // scale),
            mode='bicubic',
            align_corners=False,
        )

        if was_3d:
            x = x.squeeze(0)
        return x


class JPEGModel:
    """Simulates JPEG compression artifacts via actual PIL encode/decode.

    Using real JPEG encode (rather than differentiable approximations) is the
    most faithful way to introduce the blocking, ringing, and chroma-subsampling
    artefacts seen in real captured images.

    Example:
        compressed = JPEGModel.compress(tensor, quality=50)
    """

    @staticmethod
    def compress(x: torch.Tensor, quality: int = 50) -> torch.Tensor:
        """Encode and decode a tensor through JPEG at the given quality.

        Args:
            x: Image tensor with shape ``(3, H, W)`` or ``(B, 3, H, W)``
               in [0, 1].
            quality: JPEG quality factor (1–100; lower = more artefacts).

        Returns:
            JPEG-compressed tensor with the same shape and range as *x*.
        """
        if x.dim() == 4:
            return torch.stack([JPEGModel.compress(xi, quality) for xi in x])

        img_np = (x.detach().cpu().clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        pil_img = Image.fromarray(img_np)

        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        compressed = Image.open(buffer)

        compressed_np = np.array(compressed).astype(np.float32) / 255.0
        return torch.from_numpy(compressed_np).permute(2, 0, 1).to(x.device)


class DegradationPipeline:
    """Complete low-light + low-resolution degradation pipeline.

    Applies the following sequence of steps to simulate a realistic mobile
    or surveillance camera capture in poor lighting conditions:

    1. **Inverse CRF** — linearise the sRGB image to scene irradiance.
    2. **Exposure reduction** — multiply by a random factor < 1.
    3. **Sensor noise** — Poisson shot noise + Gaussian read noise.
    4. **Forward CRF** — map linear irradiance back to a display-ready value.
    5. **Colour cast** — apply random per-channel white-balance error.
    6. **Downsampling** — anti-aliased bicubic at the chosen scale factor.
    7. **JPEG compression** — optional, applied with the chosen probability.

    Attributes:
        PRESETS: Class-level dict mapping severity name → DegradationConfig.
        severity: The severity name this instance was created with (or
            ``'custom'`` if a config was supplied directly).
        config: Active :class:`DegradationConfig`.

    Example:
        pipeline = DegradationPipeline(severity='moderate')
        degraded, metadata = pipeline(clean_image, seed=42)
    """

    PRESETS: Dict[str, DegradationConfig] = {
        'mild': DegradationConfig(
            exposure_range=(0.3, 0.6),
            read_noise_range=(0.001, 0.005),
            scale_factors=[2],
            jpeg_prob=0.3,
            jpeg_quality_range=(50, 90),
            color_temp_shift=0.08,
        ),
        'moderate': DegradationConfig(
            exposure_range=(0.1, 0.3),
            read_noise_range=(0.005, 0.015),
            scale_factors=[4],
            jpeg_prob=0.5,
            jpeg_quality_range=(30, 70),
            color_temp_shift=0.12,
        ),
        'severe': DegradationConfig(
            exposure_range=(0.08, 0.18),
            read_noise_range=(0.012, 0.022),
            scale_factors=[8],
            jpeg_prob=0.6,
            jpeg_quality_range=(20, 50),
            color_temp_shift=0.18,
        ),
        'extreme': DegradationConfig(
            exposure_range=(0.01, 0.05),
            read_noise_range=(0.015, 0.04),
            scale_factors=[8],
            jpeg_prob=0.7,
            jpeg_quality_range=(10, 30),
            color_temp_shift=0.25,
        ),
    }

    def __init__(
        self,
        severity: str = 'moderate',
        config: Optional[DegradationConfig] = None,
    ):
        """Initialise the pipeline.

        Args:
            severity: Preset name — one of ``'mild'``, ``'moderate'``,
                ``'severe'``, ``'extreme'``.  Ignored when *config* is given.
            config: Custom :class:`DegradationConfig`.  When supplied,
                *severity* is used only as a label.

        Raises:
            ValueError: If *severity* is not a recognised preset and *config*
                is ``None``.
        """
        if config is not None:
            self.config = config
            self.severity = 'custom'
        else:
            if severity not in self.PRESETS:
                raise ValueError(
                    f"Unknown severity '{severity}'. "
                    f"Choose from {list(self.PRESETS.keys())}."
                )
            self.config = self.PRESETS[severity]
            self.severity = severity

    def __call__(
        self,
        I_clean: torch.Tensor,
        seed: Optional[int] = None,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, DegradationMetadata]:
        """Degrade a clean image through the full pipeline.

        Args:
            I_clean: Clean image tensor, shape ``(3, H, W)`` or
                ``(B, 3, H, W)``, range [0, 1].
            seed: Random seed for reproducibility (``None`` = fully random).
            return_intermediates: When ``True``, also return a dict of
                intermediate-stage images for debugging.

        Returns:
            A ``(I_degraded, metadata)`` pair.  When *return_intermediates*
            is ``True``, a third element — the intermediates dict — is
            appended to the tuple.
        """
        cfg = self.config
        rng = np.random.RandomState(seed)

        was_batched = I_clean.dim() == 4
        if not was_batched:
            I_clean = I_clean.unsqueeze(0)

        device = I_clean.device
        intermediates = {}

        # ── Step 1: Sample all random parameters upfront ────────────────
        exposure_factor = rng.uniform(*cfg.exposure_range)
        sigma_shot, sigma_read = NoiseModel.sample_noise_params(rng, cfg)
        crf_type, crf_params = CRFModel.sample_random_crf(rng)
        color_gains = ColorModel.random_color_gains(rng, cfg.color_temp_shift)
        scale_factor = int(rng.choice(cfg.scale_factors))
        apply_jpeg = rng.random() < cfg.jpeg_prob
        jpeg_quality = int(rng.randint(*cfg.jpeg_quality_range)) if apply_jpeg else None

        meta = DegradationMetadata(
            exposure_factor=exposure_factor,
            read_noise_sigma=sigma_read,
            gamma_forward=crf_params.get('gamma', 2.2),
            color_gains=color_gains,
            scale_factor=scale_factor,
            jpeg_quality=jpeg_quality,
            seed=seed,
        )

        # ── Step 2: Inverse CRF (sRGB → linear) ─────────────────────────
        I_linear = CRFModel.apply_inverse(I_clean, crf_type, crf_params)
        if return_intermediates:
            intermediates['linearized'] = I_linear.clone()

        # ── Step 3: Reduce exposure ──────────────────────────────────────
        I_dark = I_linear * exposure_factor
        if return_intermediates:
            intermediates['darkened'] = CRFModel.apply_forward(
                I_dark.clamp(0, 1), 'gamma', {'gamma': 2.2}
            )

        # ── Step 4: Add sensor noise (must be in linear domain) ──────────
        if seed is not None:
            torch.manual_seed(seed + 1000)
        I_noisy = NoiseModel.poisson_gaussian(I_dark, sigma_shot, sigma_read)
        if return_intermediates:
            intermediates['noisy_linear'] = I_noisy.clone()

        # ── Step 5: Forward CRF (linear → sRGB-like) ────────────────────
        I_srgb = CRFModel.apply_forward(I_noisy.clamp(0, 1), crf_type, crf_params)
        if return_intermediates:
            intermediates['after_crf'] = I_srgb.clone()

        # ── Step 6: Colour cast / white-balance error ────────────────────
        I_colored = ColorModel.apply_color_gains(I_srgb, color_gains).clamp(0, 1)
        if return_intermediates:
            intermediates['color_cast'] = I_colored.clone()

        # ── Step 7: Downsample ───────────────────────────────────────────
        I_lr = DownsampleModel.bicubic_downsample(I_colored, scale_factor)
        if return_intermediates:
            intermediates['downsampled'] = I_lr.clone()

        # ── Step 8: JPEG compression (optional) ─────────────────────────
        I_degraded = JPEGModel.compress(I_lr, jpeg_quality) if apply_jpeg else I_lr
        I_degraded = I_degraded.clamp(0, 1)

        if not was_batched:
            I_degraded = I_degraded.squeeze(0)

        if return_intermediates:
            return I_degraded, meta, intermediates
        return I_degraded, meta

    def __repr__(self) -> str:
        return f"DegradationPipeline(severity='{self.severity}', config={self.config})"


def create_severity_comparison(
    I_clean: torch.Tensor,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Create degraded versions at all four severity levels for visualisation.

    Args:
        I_clean: Clean image tensor with shape ``(3, H, W)``.
        seed: Random seed passed to each pipeline call.

    Returns:
        Dict mapping severity name (and ``'clean'``) to degraded tensors.
        Each ``'<severity>_meta'`` key holds the corresponding metadata.
    """
    results: Dict[str, object] = {'clean': I_clean}
    for severity in ('mild', 'moderate', 'severe', 'extreme'):
        pipeline = DegradationPipeline(severity=severity)
        degraded, meta = pipeline(I_clean, seed=seed)
        results[severity] = degraded
        results[f'{severity}_meta'] = meta
    return results


def batch_degrade(
    images: List[torch.Tensor],
    severity: str = 'moderate',
    seeds: Optional[List[int]] = None,
) -> List[Tuple[torch.Tensor, DegradationMetadata]]:
    """Apply degradation to a list of images.

    Args:
        images: List of ``(3, H, W)`` tensors.
        severity: Degradation preset name.
        seeds: Optional list of per-image random seeds.

    Returns:
        List of ``(degraded_tensor, metadata)`` tuples.
    """
    pipeline = DegradationPipeline(severity=severity)
    results = []
    for i, img in enumerate(images):
        seed = seeds[i] if seeds is not None else None
        degraded, meta = pipeline(img, seed=seed)
        results.append((degraded, meta))
    return results


# ============================================================
# SECTION 2: DATASETS
# ============================================================

def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert a ``(3, H, W)`` or ``(B, 3, H, W)`` tensor to a NumPy image.

    Args:
        t: Float tensor in [0, 1].

    Returns:
        ``(H, W, 3)`` ``float32`` NumPy array.
    """
    if t.dim() == 4:
        t = t[0]
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def load_ffhq_images(root: Path, max_images: Optional[int] = None) -> List[Path]:
    """Collect all JPEG/PNG image paths under *root* (recursive).

    Args:
        root: Directory to search.
        max_images: Optional cap on the number of paths returned.

    Returns:
        Sorted list of :class:`~pathlib.Path` objects.
    """
    exts = {'.jpg', '.jpeg', '.png'}
    paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in exts)
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def create_data_splits(
    paths: List[Path],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[Path]]:
    """Randomly split a list of paths into train / val / test sets.

    Args:
        paths: Full list of image paths.
        train_frac: Fraction for training (must sum to ≤ 1 with *val_frac*).
        val_frac: Fraction for validation.
        seed: NumPy random seed for the shuffle.

    Returns:
        Dict with keys ``'train'``, ``'val'``, ``'test'``.
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(paths)).tolist()
    n = len(paths)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return {
        'train': [paths[i] for i in indices[:n_train]],
        'val':   [paths[i] for i in indices[n_train:n_train + n_val]],
        'test':  [paths[i] for i in indices[n_train + n_val:]],
    }


class FFHQDegradationDataset(Dataset):
    """On-the-fly degradation dataset wrapping FFHQ-256 images.

    For each sample the dataset:

    1. Loads a clean 256×256 FFHQ image.
    2. Applies random degradation from the configured severity preset.
    3. Returns the clean image, the upsampled (bicubic) degraded image
       at 256×256, and the native-resolution degraded image.

    Attributes:
        image_paths: List of paths to clean images.
        pipeline: :class:`DegradationPipeline` used for augmentation.
        transform: torchvision transform applied to the raw PIL image.
        target_size: Height/width of the clean image after loading.

    Example:
        ds = FFHQDegradationDataset(paths, severity='moderate')
        sample = ds[0]
        # sample['clean'], sample['degraded_up'], sample['degraded_native']
    """

    def __init__(
        self,
        image_paths: List[Path],
        severity: str = 'moderate',
        target_size: int = 256,
        augment: bool = True,
    ):
        """Initialise the dataset.

        Args:
            image_paths: List of paths to clean HR images.
            severity: Degradation preset name.
            target_size: Load images at this spatial size.
            augment: When ``True``, apply random horizontal flip.
        """
        self.image_paths = image_paths
        self.pipeline = DegradationPipeline(severity=severity)
        self.target_size = target_size
        self.augment = augment

        transforms = [T.Resize((target_size, target_size)), T.ToTensor()]
        if augment:
            transforms.insert(1, T.RandomHorizontalFlip())
        self.transform = T.Compose(transforms)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        """Return one (clean, degraded) pair.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys:

            * ``'clean'`` — ``(3, 256, 256)`` float tensor.
            * ``'degraded_up'`` — bicubic-upsampled degraded image at
              256×256.
            * ``'degraded_native'`` — degraded image at its native (lower)
              resolution.
            * ``'severity'``, ``'scale_factor'``, ``'exposure'``,
              ``'idx'`` — metadata fields.
        """
        img_path = self.image_paths[idx]
        try:
            pil_img = Image.open(img_path).convert('RGB')
        except (OSError, IOError) as exc:
            raise RuntimeError(f"Failed to open image {img_path}: {exc}") from exc

        clean = self.transform(pil_img)
        degraded_native, meta = self.pipeline(clean, seed=idx)

        # Upsample degraded image back to the clean resolution for network input
        degraded_up = F.interpolate(
            degraded_native.unsqueeze(0),
            size=(self.target_size, self.target_size),
            mode='bicubic',
            align_corners=False,
        ).squeeze(0).clamp(0, 1)

        return {
            'clean':           clean,
            'degraded_up':     degraded_up,
            'degraded_native': degraded_native,
            'severity':        self.pipeline.severity,
            'scale_factor':    meta.scale_factor,
            'exposure':        meta.exposure_factor,
            'idx':             idx,
        }

    @staticmethod
    def collate_fn(batch: list) -> dict:
        """Custom collate function for DataLoader.

        Args:
            batch: List of sample dicts from :meth:`__getitem__`.

        Returns:
            Batched dict with stacked tensors.
        """
        return {
            'clean':           torch.stack([b['clean'] for b in batch]),
            'degraded_up':     torch.stack([b['degraded_up'] for b in batch]),
            'degraded_native': [b['degraded_native'] for b in batch],
            'severity':        [b['severity'] for b in batch],
            'scale_factor':    [b['scale_factor'] for b in batch],
            'exposure':        [b['exposure'] for b in batch],
            'idx':             [b['idx'] for b in batch],
        }


class LOLDataset(Dataset):
    """Loader for the real LOL-v1 low-light paired dataset.

    LOL-v1 contains 485 training and 15 test pairs.  The directory layout
    expected is::

        <root>/
            our485/
                low/     # low-light input images
                high/    # corresponding ground-truth images

    Attributes:
        low_paths: Sorted list of paths to low-light images.
        high_paths: Sorted list of paths to corresponding ground-truth images.
        transform: Transform applied to both images.

    Example:
        ds = LOLDataset(lol_root)
        low, high = ds[0]
    """

    def __init__(self, root: Path, split: str = 'train', size: int = 256):
        """Initialise the LOL dataset.

        Args:
            root: Root directory of LOL-v1.
            split: ``'train'`` (our485) or ``'test'``.
            size: Spatial size to resize images to.

        Raises:
            FileNotFoundError: If the expected subdirectory is not found.
        """
        subdir = 'our485' if split == 'train' else 'eval15'
        low_dir = root / subdir / 'low'
        high_dir = root / subdir / 'high'

        if not low_dir.exists():
            raise FileNotFoundError(f"LOL low-light directory not found: {low_dir}")

        self.low_paths = sorted(low_dir.glob('*.png')) + sorted(low_dir.glob('*.jpg'))
        self.high_paths = sorted(high_dir.glob('*.png')) + sorted(high_dir.glob('*.jpg'))
        assert len(self.low_paths) == len(self.high_paths), (
            "Mismatch between low and high image counts in LOL dataset."
        )

        self.transform = T.Compose([T.Resize((size, size)), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.low_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return one (low, high) pair.

        Args:
            idx: Sample index.

        Returns:
            ``(low_tensor, high_tensor)`` pair, each shape ``(3, H, W)``
            in [0, 1].
        """
        low = self.transform(Image.open(self.low_paths[idx]).convert('RGB'))
        high = self.transform(Image.open(self.high_paths[idx]).convert('RGB'))
        return low, high


# ============================================================
# SECTION 3: METRICS
# ============================================================

class MetricsComputer:
    """Computes standard image quality and identity-preservation metrics.

    Wraps:

    * PSNR via ``piq``
    * SSIM via ``piq``
    * LPIPS (AlexNet backbone) via the ``lpips`` package
    * ArcFace identity cosine similarity via ``insightface``

    Attributes:
        device: Torch device string used for metric computation.
        lpips_fn: Loaded LPIPS model (or ``None`` if unavailable).
        face_app: Loaded InsightFace application (or ``None`` if unavailable).

    Example:
        mc = MetricsComputer(device='cuda')
        scores = mc.compute(pred_tensor, gt_tensor)
    """

    def __init__(self, device: str = 'cuda'):
        """Initialise metric models.

        Args:
            device: Torch device string (``'cuda'`` or ``'cpu'``).
        """
        self.device = device

        self.lpips_fn = None
        if lpips is not None:
            self.lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
            for p in self.lpips_fn.parameters():
                p.requires_grad_(False)

        self.face_app = None
        if FaceAnalysis is not None:
            try:
                self.face_app = FaceAnalysis(
                    name='buffalo_l', providers=['CUDAExecutionProvider']
                )
                self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            except Exception as exc:
                warnings.warn(f"ArcFace setup failed: {exc}")

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute all available metrics between *pred* and *target*.

        Args:
            pred: Predicted image tensor ``(1, 3, H, W)`` or ``(3, H, W)``
                in [0, 1].
            target: Ground-truth image tensor, same shape as *pred*.

        Returns:
            Dict with keys ``'psnr'``, ``'ssim'``, ``'lpips'``,
            ``'identity'``.  Missing metrics are ``float('nan')``.
        """
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(0)

        pred = pred.to(self.device)
        target = target.to(self.device)

        scores: Dict[str, float] = {}

        if piq is not None:
            scores['psnr'] = piq.psnr(pred, target, data_range=1.0).item()
            scores['ssim'] = piq.ssim(pred, target, data_range=1.0).item()
        else:
            scores['psnr'] = float('nan')
            scores['ssim'] = float('nan')

        if self.lpips_fn is not None:
            with torch.no_grad():
                scores['lpips'] = self.lpips_fn(
                    pred * 2 - 1, target * 2 - 1
                ).item()
        else:
            scores['lpips'] = float('nan')

        scores['identity'] = self._compute_identity_similarity(pred, target)
        return scores

    def _compute_identity_similarity(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> float:
        """Compute ArcFace cosine identity similarity between two face images.

        Args:
            pred: Predicted face tensor ``(1, 3, H, W)`` in [0, 1].
            target: Ground-truth face tensor ``(1, 3, H, W)`` in [0, 1].

        Returns:
            Cosine similarity in [-1, 1], or ``float('nan')`` if face
            detection fails or InsightFace is unavailable.
        """
        if self.face_app is None:
            return float('nan')

        def _to_bgr(t: torch.Tensor) -> np.ndarray:
            arr = (t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        try:
            faces_pred = self.face_app.get(_to_bgr(pred))
            faces_target = self.face_app.get(_to_bgr(target))
            if not faces_pred or not faces_target:
                return float('nan')
            emb_pred = faces_pred[0].normed_embedding
            emb_target = faces_target[0].normed_embedding
            return float(np.dot(emb_pred, emb_target))
        except Exception:
            return float('nan')


def calculate_metrics_1024(
    pred_pil: Image.Image,
    gt_pil: Image.Image,
    device: torch.device,
    lpips_vgg,
    dists_metric,
) -> Dict[str, float]:
    """Compute PSNR, FSIM, DISTS, and LPIPS at 1024×1024.

    Both images are resized to 1024×1024 before metric computation to ensure
    a fair, resolution-agnostic comparison across methods.

    Args:
        pred_pil: Predicted PIL image.
        gt_pil: Ground-truth PIL image.
        device: Torch device for computation.
        lpips_vgg: Pre-loaded VGG-backbone LPIPS model.
        dists_metric: Pre-loaded ``piq.DISTS`` instance.

    Returns:
        Dict with keys ``'psnr'``, ``'fsim'``, ``'dists'``, ``'lpips'``.
    """
    pred_resized = pred_pil.resize((1024, 1024), Image.LANCZOS)
    gt_resized = gt_pil.resize((1024, 1024), Image.LANCZOS)
    pred_t = T.ToTensor()(pred_resized).unsqueeze(0).to(device)
    gt_t = T.ToTensor()(gt_resized).unsqueeze(0).to(device)

    psnr_val = piq.psnr(pred_t, gt_t, data_range=1.0).item()
    fsim_val = piq.fsim(pred_t, gt_t, data_range=1.0, chromatic=True).item()
    with torch.no_grad():
        dists_val = dists_metric(pred_t, gt_t).item()
        lpips_val = lpips_vgg(pred_t * 2.0 - 1.0, gt_t * 2.0 - 1.0).item()

    return {
        'psnr':  psnr_val,
        'fsim':  fsim_val,
        'dists': dists_val,
        'lpips': lpips_val,
    }


# ============================================================
# SECTION 4: MODEL ARCHITECTURES
# ============================================================

class LayerNorm2d(nn.Module):
    """Channel-wise Layer Normalisation for ``(B, C, H, W)`` tensors.

    Standard PyTorch ``LayerNorm`` normalises over the last dimension(s).
    This variant operates over the channel dimension only, which is more
    appropriate for convolutional feature maps in image restoration tasks.

    Attributes:
        weight: Learnable scale parameter, shape ``(C,)``.
        bias: Learnable shift parameter, shape ``(C,)``.
        eps: Numerical stability constant.

    Example:
        norm = LayerNorm2d(48)
        y = norm(x)  # x: (B, 48, H, W)
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        """Initialise LayerNorm2d.

        Args:
            num_channels: Number of feature channels ``C``.
            eps: Small constant for numerical stability.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise *x* over the channel dimension.

        Args:
            x: Feature map of shape ``(B, C, H, W)``.

        Returns:
            Normalised feature map of the same shape.
        """
        mu = x.mean(1, keepdim=True)
        sigma = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(sigma + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class TransposedAttention(nn.Module):
    """Multi-DConv Head Transposed Attention (MDTA) from Restormer.

    Standard self-attention computes tokens over spatial positions, giving
    ``O(H²W²·C)`` complexity — prohibitive for high-resolution images.
    MDTA instead computes attention over *channels*, yielding
    ``O(C²·HW)`` complexity, which is tractable for 256×256 feature maps.

    The depth-wise conv before the QKV projection adds local spatial context
    that pure dot-product attention over channels would otherwise miss.

    Reference: Zamir et al., "Restormer", CVPR 2022.

    Attributes:
        num_heads: Number of attention heads.
        temperature: Learnable per-head scale applied before softmax.

    Example:
        attn = TransposedAttention(dim=48, num_heads=1)
        y = attn(x)  # x: (B, 48, H, W)
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = True):
        """Initialise MDTA.

        Args:
            dim: Channel dimension of the input feature map.
            num_heads: Number of attention heads (``dim`` must be divisible).
            bias: Whether to use bias in the linear projections.
        """
        super().__init__()
        self.num_heads = num_heads
        # Learnable per-head temperature controls sharpness of the distribution
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # 1×1 conv to project input to 3×channels (Q, K, V)
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        # Depth-wise 3×3 conv over Q+K+V to inject local context
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, stride=1, padding=1,
            groups=dim * 3, bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply transposed self-attention.

        Args:
            x: Feature map of shape ``(B, C, H, W)``.

        Returns:
            Attended feature map of the same shape.
        """
        B, C, H, W = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape: (B, C, H, W) → (B, heads, C/heads, H*W)
        q = q.reshape(B, self.num_heads, -1, H * W)
        k = k.reshape(B, self.num_heads, -1, H * W)
        v = v.reshape(B, self.num_heads, -1, H * W)

        # L2-normalise along spatial dim (makes dot-product equivalent to cosine)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed attention: (C/heads × C/heads) instead of (HW × HW)
        # Temperature scales the logits to prevent attention collapse
        attn = (q @ k.transpose(-2, -1)) * self.temperature  # (B, heads, C/h, C/h)
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(B, C, H, W)
        return self.project_out(out)


# Keep the public alias used throughout the original code
MDTA = TransposedAttention


class GatedFeedForward(nn.Module):
    """Gated-DConv Feed-Forward Network (GDFN) from Restormer.

    Replaces the standard FFN with a gated variant::

        output = Conv( GELU(DWConv(Proj_in(x))_1) ⊙ DWConv(Proj_in(x))_2 )

    The element-wise gating provides a more flexible, learnable non-linearity
    compared to a plain GELU/ReLU activation.

    Reference: Zamir et al., "Restormer", CVPR 2022.

    Example:
        ffn = GatedFeedForward(dim=48)
        y = ffn(x)  # x: (B, 48, H, W)
    """

    def __init__(
        self,
        dim: int,
        ffn_expansion_factor: float = 2.66,
        bias: bool = True,
    ):
        """Initialise GDFN.

        Args:
            dim: Input / output channel dimension.
            ffn_expansion_factor: Hidden-dimension multiplier.  Default 2.66
                matches the Restormer paper setting.
            bias: Whether to use bias in the convolutions.
        """
        super().__init__()
        hidden_dim = int(dim * ffn_expansion_factor)

        # Projects from ``dim`` to ``2 * hidden_dim`` (one path per gate branch)
        self.project_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_dim * 2, hidden_dim * 2,
            kernel_size=3, stride=1, padding=1,
            groups=hidden_dim * 2, bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated feed-forward.

        Args:
            x: Feature map of shape ``(B, C, H, W)``.

        Returns:
            Transformed feature map of the same shape.
        """
        x = self.dwconv(self.project_in(x))
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2  # Gating: activated branch × linear gate
        return self.project_out(x)


# Keep the public alias
GDFN = GatedFeedForward


class TransformerBlock(nn.Module):
    """Single Restormer-style transformer block.

    Structure::

        x → LayerNorm → MDTA → + residual → LayerNorm → GDFN → + residual

    Example:
        block = TransformerBlock(dim=48, num_heads=1)
        y = block(x)  # x: (B, 48, H, W)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_expansion_factor: float = 2.66,
        bias: bool = True,
    ):
        """Initialise a TransformerBlock.

        Args:
            dim: Channel dimension.
            num_heads: Number of attention heads for MDTA.
            ffn_expansion_factor: Hidden-dim multiplier for GDFN.
            bias: Whether to use bias terms.
        """
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = TransposedAttention(dim, num_heads, bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GatedFeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one transformer block with residual connections.

        Args:
            x: Feature map of shape ``(B, C, H, W)``.

        Returns:
            Feature map of the same shape.
        """
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    """Spatial 2× downsampling with 2× channel expansion via PixelUnshuffle.

    Example:
        down = Downsample(in_channels=48)
        y = down(x)  # x: (B, 48, H, W) → y: (B, 96, H/2, W/2)
    """

    def __init__(self, in_channels: int):
        """Initialise.

        Args:
            in_channels: Number of input channels.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(in_channels * 4, in_channels * 2, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    """Spatial 2× upsampling with 0.5× channel reduction via PixelShuffle.

    Example:
        up = Upsample(in_channels=96)
        y = up(x)  # x: (B, 96, H, W) → y: (B, 48, 2H, 2W)
    """

    def __init__(self, in_channels: int):
        """Initialise.

        Args:
            in_channels: Number of input channels.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class EnhancementFrontEnd(nn.Module):
    """Restormer-based Enhancement Front-End (EFE) with Retinex decomposition.

    Takes a degraded (low-light, low-resolution) face image and produces:

    * ``I_enh`` — enhanced image (main output).
    * ``R`` — reflectance map (lighting-invariant surface appearance).
    * ``L`` — illumination map (lighting component).
    * ``C`` — confidence map (where the enhancement is reliable).
    * ``encoder_features`` — multi-scale features for future FiLM injection.

    Architecture overview::

        Input (3, 256, 256)
         → Encoder (4 levels with transformer blocks + PixelUnshuffle downs)
         → Bottleneck
         → Decoder (4 levels with skip connections + PixelShuffle ups)
         → Task-specific heads (R, L, C) + residual head
         → I_enh = alpha * R * clip(L, 0, 2) + (1-alpha) * residual

    Feature-map sizes at each level (dim=48 default)::

        Level 0: (48,  256, 256)
        Level 1: (96,  128, 128)
        Level 2: (192,  64,  64)
        Level 3: (384,  32,  32)   ← aligns with EG3D triplane resolution
        Bottleneck: (384, 32, 32)

    Example:
        efe = EnhancementFrontEnd().to('cuda')
        I_enh, R, L, C, feats = efe(degraded_input)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: List[int] = None,
        num_heads: List[int] = None,
        ffn_expansion_factor: float = 2.66,
        bias: bool = True,
    ):
        """Initialise EFE.

        Args:
            in_channels: Input image channels (3 for RGB).
            out_channels: Output image channels (3 for RGB).
            dim: Base channel dimension, doubled at each encoder level.
            num_blocks: Transformer blocks per encoder level.
            num_heads: Attention heads per encoder level.
            ffn_expansion_factor: FFN hidden-dim multiplier.
            bias: Whether to use bias in convolutions.
        """
        super().__init__()

        if num_blocks is None:
            num_blocks = [2, 3, 3, 4]
        if num_heads is None:
            num_heads = [1, 2, 4, 8]

        self.dim = dim
        self.num_levels = len(num_blocks)

        # ── Input projection ────────────────────────────────────────────
        self.input_proj = nn.Conv2d(in_channels, dim, 3, 1, 1, bias=bias)

        # ── Encoder ─────────────────────────────────────────────────────
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        current_dim = dim
        for i in range(self.num_levels):
            self.encoders.append(nn.Sequential(*[
                TransformerBlock(
                    dim=current_dim,
                    num_heads=num_heads[i],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                ) for _ in range(num_blocks[i])
            ]))
            if i < self.num_levels - 1:
                self.downs.append(Downsample(current_dim))
                current_dim *= 2

        # ── Bottleneck ───────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(*[
            TransformerBlock(
                dim=current_dim,
                num_heads=num_heads[-1],
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
            ) for _ in range(num_blocks[-1])
        ])

        # ── Decoder ─────────────────────────────────────────────────────
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.skip_convs = nn.ModuleList()

        for i in range(self.num_levels - 1, 0, -1):
            self.ups.append(Upsample(current_dim))
            current_dim //= 2
            # 1×1 conv to fuse skip + upsampled feature maps
            self.skip_convs.append(
                nn.Conv2d(current_dim * 2, current_dim, kernel_size=1, bias=bias)
            )
            self.decoders.append(nn.Sequential(*[
                TransformerBlock(
                    dim=current_dim,
                    num_heads=num_heads[i - 1],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                ) for _ in range(num_blocks[i - 1])
            ]))

        # ── Task-specific output heads ───────────────────────────────────
        # Reflectance map: pixel-wise albedo, should be in [0, 1]
        self.reflectance_head = nn.Sequential(
            nn.Conv2d(current_dim, current_dim // 2, 3, 1, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(current_dim // 2, out_channels, 1, bias=True),
            nn.Sigmoid(),
        )

        # Illumination map: scalar per-pixel light estimate, positive
        self.illumination_head = nn.Sequential(
            nn.Conv2d(current_dim, current_dim // 4, 3, 1, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(current_dim // 4, 1, 1, bias=True),
            nn.Softplus(),  # Ensures positivity without clamping
        )

        # Confidence map: where to trust the enhancement (Sigmoid → [0, 1])
        self.confidence_head = nn.Sequential(
            nn.Conv2d(current_dim, current_dim // 4, 3, 1, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(current_dim // 4, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # Residual head: direct additive correction, useful for fine details
        self.residual_head = nn.Sequential(
            nn.Conv2d(current_dim, current_dim // 2, 3, 1, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(current_dim // 2, out_channels, 1, bias=True),
            nn.Tanh(),
        )

        # Learnable blend weight: trades off Retinex path vs residual path
        self.blend_alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Run the enhancement network.

        Args:
            x: Degraded image tensor of shape ``(B, 3, H, W)`` in [0, 1].

        Returns:
            Tuple ``(I_enh, R, L, C, encoder_features)`` where each tensor
            has the same spatial size as *x* except ``L`` and ``C`` which
            have one channel.
        """
        # ── Input projection ────────────────────────────────────────────
        feat = self.input_proj(x)

        # ── Encoder (storing skip connections) ───────────────────────────
        encoder_features = []
        for i in range(self.num_levels):
            feat = self.encoders[i](feat)
            encoder_features.append(feat)
            if i < self.num_levels - 1:
                feat = self.downs[i](feat)

        # ── Bottleneck ───────────────────────────────────────────────────
        feat = self.bottleneck(feat)

        # ── Decoder (skip connections merged via 1×1 conv) ───────────────
        for i in range(self.num_levels - 1):
            feat = self.ups[i](feat)
            skip = encoder_features[self.num_levels - 2 - i]
            feat = self.skip_convs[i](torch.cat([feat, skip], dim=1))
            feat = self.decoders[i](feat)

        # ── Task-specific heads ──────────────────────────────────────────
        R = self.reflectance_head(feat)           # (B, 3, H, W) in [0, 1]
        L = self.illumination_head(feat)          # (B, 1, H, W) > 0
        C = self.confidence_head(feat)            # (B, 1, H, W) in [0, 1]
        residual = self.residual_head(feat)       # (B, 3, H, W) in [-1, 1]

        # Retinex reconstruction: R * clipped(L) blended with direct residual
        alpha = torch.sigmoid(self.blend_alpha)
        retinex = R * L.clamp(0, 2)
        I_enh = (alpha * retinex + (1 - alpha) * (x + residual)).clamp(0, 1)

        return I_enh, R, L, C, encoder_features

    def feature_info(self) -> Dict[str, dict]:
        """Return a summary of encoder feature-map shapes.

        Returns:
            Dict mapping ``'level_i'`` to ``{'channels': int, 'spatial_factor': int}``.
        """
        dims = [self.dim * (2 ** i) for i in range(self.num_levels)]
        return {
            f'level_{i}': {
                'channels': dims[i],
                'spatial_factor': 2 ** i,
            }
            for i in range(self.num_levels)
        }


# Keep the alias used in the benchmark loops
EFENet = EnhancementFrontEnd


# ============================================================
# SECTION 5: TRAINING
# ============================================================

class EFELoss(nn.Module):
    """Multi-task loss for Enhancement Front-End training.

    Combines four complementary loss components:

    1. ``L_enhance`` — L1 + (1 - SSIM) between ``I_enh`` and ``I_clean``.
    2. ``L_retinex`` — Retinex decomposition regularisation (illumination
       smoothness + edge-aware reflectance).
    3. ``L_confidence`` — Teaches ``C`` to be high where the enhancement
       error is small, via soft binary cross-entropy.
    4. ``L_perceptual`` — VGG LPIPS loss for perceptual image quality.

    Total loss::

        L = w_enhance * L_enhance
          + w_retinex * L_retinex
          + w_confidence * L_confidence
          + w_perceptual * L_perceptual

    Example:
        loss_fn = EFELoss(device='cuda')
        total, info = loss_fn(I_enh, R, L, C, I_clean, I_degraded_up)
    """

    def __init__(
        self,
        w_enhance: float = 1.0,
        w_retinex: float = 0.1,
        w_confidence: float = 0.05,
        w_perceptual: float = 0.1,
        use_perceptual: bool = True,
        device: str = 'cuda',
    ):
        """Initialise the loss.

        Args:
            w_enhance: Weight on the enhancement loss term.
            w_retinex: Weight on the Retinex regularisation term.
            w_confidence: Weight on the confidence map loss term.
            w_perceptual: Weight on the LPIPS perceptual loss term.
            use_perceptual: If ``False``, the perceptual term is skipped.
            device: Torch device for the LPIPS network.
        """
        super().__init__()
        self.w_enhance = w_enhance
        self.w_retinex = w_retinex
        self.w_confidence = w_confidence
        self.w_perceptual = w_perceptual
        self.use_perceptual = use_perceptual
        # Threshold below which reconstruction error is deemed "confident"
        self.conf_error_threshold = 0.05

        if use_perceptual and lpips is not None:
            self.lpips_fn = lpips.LPIPS(net='vgg').to(device).eval()
            for p in self.lpips_fn.parameters():
                p.requires_grad_(False)
        else:
            self.lpips_fn = None

    def enhancement_loss(
        self, I_enh: torch.Tensor, I_clean: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """L1 + (1 - SSIM) combined enhancement loss.

        Args:
            I_enh: Enhanced image ``(B, 3, H, W)`` in [0, 1].
            I_clean: Ground-truth clean image, same shape.

        Returns:
            ``(loss_tensor, info_dict)`` pair.
        """
        l1_loss = F.l1_loss(I_enh, I_clean)
        if compute_ssim_torch is not None:
            ssim_val = compute_ssim_torch(I_enh, I_clean, data_range=1.0, size_average=True)
            ssim_loss = 1.0 - ssim_val
        else:
            ssim_val = torch.tensor(0.0)
            ssim_loss = torch.tensor(0.0)
        return l1_loss + ssim_loss, {'l1': l1_loss.item(), 'ssim': ssim_val.item()}

    def retinex_loss(
        self,
        R: torch.Tensor,
        L: torch.Tensor,
        I_clean: torch.Tensor,
        I_degraded_up: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Retinex decomposition regularisation.

        Enforces two Retinex priors:

        1. **Illumination smoothness** — total-variation on ``L``.
           Illumination maps should be spatially smooth; abrupt gradients
           indicate the model is folding image content into the lighting map.
        2. **Edge-aware reflectance** — ``R`` should be smooth where the
           clean image is flat (no edges) but can have gradients at real edges.
           A gradient-magnitude weight ``exp(-10·|∇I_clean|)`` achieves this.

        Args:
            R: Reflectance map ``(B, 3, H, W)`` in [0, 1].
            L: Illumination map ``(B, 1, H, W)`` > 0.
            I_clean: Ground-truth clean image ``(B, 3, H, W)``.
            I_degraded_up: Upsampled degraded input (unused here, reserved
                for future consistency terms).

        Returns:
            ``(loss_tensor, info_dict)`` pair.
        """
        losses = {}

        # TV loss on illumination
        tv_h = (L[:, :, 1:, :] - L[:, :, :-1, :]).abs().mean()
        tv_w = (L[:, :, :, 1:] - L[:, :, :, :-1]).abs().mean()
        losses['L_smooth'] = tv_h + tv_w

        # Edge-aware reflectance smoothness
        clean_gray = I_clean.mean(dim=1, keepdim=True)
        R_gray = R.mean(dim=1, keepdim=True)

        clean_grad_h = (clean_gray[:, :, 1:, :] - clean_gray[:, :, :-1, :]).abs()
        clean_grad_w = (clean_gray[:, :, :, 1:] - clean_gray[:, :, :, :-1]).abs()

        # Edge weight: high in flat regions, near-zero at edges
        edge_weight_h = torch.exp(-10.0 * clean_grad_h)
        edge_weight_w = torch.exp(-10.0 * clean_grad_w)

        R_grad_h = (R_gray[:, :, 1:, :] - R_gray[:, :, :-1, :]).abs()
        R_grad_w = (R_gray[:, :, :, 1:] - R_gray[:, :, :, :-1]).abs()
        losses['R_edge'] = (
            (edge_weight_h * R_grad_h).mean() + (edge_weight_w * R_grad_w).mean()
        )

        total = losses['L_smooth'] + 0.5 * losses['R_edge']
        losses['total'] = total.item()
        return total, {k: v if isinstance(v, float) else v.item() for k, v in losses.items()}

    def confidence_loss(
        self,
        C: torch.Tensor,
        I_enh: torch.Tensor,
        I_clean: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Teach the confidence map to predict where enhancement is accurate.

        A soft pseudo-label is derived from the per-pixel reconstruction error:

        * ``pseudo_label → 1`` where error < threshold (confident region)
        * ``pseudo_label → 0`` where error > threshold (uncertain region)

        The sigmoid-based soft label avoids hard thresholding and gives
        smoother gradients.

        Args:
            C: Confidence map ``(B, 1, H, W)`` in [0, 1].
            I_enh: Enhanced image (detached internally).
            I_clean: Ground-truth clean image.

        Returns:
            ``(loss_tensor, info_dict)`` pair.
        """
        with torch.no_grad():
            error = (I_enh.detach() - I_clean).abs().mean(dim=1, keepdim=True)
            pseudo_label = torch.sigmoid(-20.0 * (error - self.conf_error_threshold))
        bce = F.binary_cross_entropy(C, pseudo_label)
        return bce, {
            'bce': bce.item(),
            'C_mean': C.mean().item(),
            'pseudo_mean': pseudo_label.mean().item(),
        }

    def perceptual_loss(
        self,
        I_enh: torch.Tensor,
        I_clean: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """VGG-based LPIPS perceptual loss.

        Args:
            I_enh: Enhanced image ``(B, 3, H, W)`` in [0, 1].
            I_clean: Ground-truth clean image.

        Returns:
            ``(loss_tensor, info_dict)`` pair.  Zero tensor if perceptual
            loss was disabled or LPIPS is unavailable.
        """
        if not self.use_perceptual or self.lpips_fn is None:
            return torch.tensor(0.0, device=I_enh.device), {}
        # LPIPS expects inputs in [-1, 1]
        loss = self.lpips_fn(I_enh * 2 - 1, I_clean * 2 - 1).mean()
        return loss, {'lpips': loss.item()}

    def forward(
        self,
        I_enh: torch.Tensor,
        R: torch.Tensor,
        L: torch.Tensor,
        C: torch.Tensor,
        I_clean: torch.Tensor,
        I_degraded_up: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute the total weighted multi-task loss.

        Args:
            I_enh: Enhanced image ``(B, 3, H, W)``.
            R: Reflectance map ``(B, 3, H, W)``.
            L: Illumination map ``(B, 1, H, W)``.
            C: Confidence map ``(B, 1, H, W)``.
            I_clean: Ground-truth clean image ``(B, 3, H, W)``.
            I_degraded_up: Upsampled degraded input ``(B, 3, H, W)``.

        Returns:
            ``(total_loss, loss_dict)`` pair.
        """
        loss_dict = {}
        total = torch.tensor(0.0, device=I_enh.device)

        l_enh, enh_info = self.enhancement_loss(I_enh, I_clean)
        total = total + self.w_enhance * l_enh
        loss_dict.update({f'enh/{k}': v for k, v in enh_info.items()})
        loss_dict['enh/total'] = l_enh.item()

        l_ret, ret_info = self.retinex_loss(R, L, I_clean, I_degraded_up)
        total = total + self.w_retinex * l_ret
        loss_dict.update({f'ret/{k}': v for k, v in ret_info.items()})

        l_conf, conf_info = self.confidence_loss(C, I_enh, I_clean)
        total = total + self.w_confidence * l_conf
        loss_dict.update({f'conf/{k}': v for k, v in conf_info.items()})

        l_perc, perc_info = self.perceptual_loss(I_enh, I_clean)
        total = total + self.w_perceptual * l_perc
        loss_dict.update({f'perc/{k}': v for k, v in perc_info.items()})

        loss_dict['total'] = total.item()
        return total, loss_dict


class EFETrainer:
    """Training manager for the Enhancement Front-End.

    Handles the full training loop including:

    * Forward + backward passes with gradient clipping.
    * Validation evaluation.
    * Periodic checkpoint saving (latest and best-val).
    * Sanity-set visualisation.
    * Cosine annealing learning-rate scheduling.

    Attributes:
        model: The :class:`EnhancementFrontEnd` being trained.
        loss_fn: :class:`EFELoss` instance.
        optimizer: AdamW optimiser.
        scheduler: CosineAnnealingLR scheduler.
        best_val_loss: Best validation loss seen so far.
        global_step: Total number of parameter updates performed.

    Example:
        trainer = EFETrainer(model, loss_fn, train_loader, val_loader, sanity)
        trainer.train(num_epochs=50)
    """

    def __init__(
        self,
        model: EnhancementFrontEnd,
        loss_fn: EFELoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        sanity_tensors: dict,
        lr: float = TRAIN_LR,
        weight_decay: float = 1e-4,
        device: str = 'cuda',
        output_dir: Path = OUTPUT_DIR,
        checkpoint_dir: Path = CKPT_DIR,
    ):
        """Initialise the trainer.

        Args:
            model: EFE model to train.
            loss_fn: Multi-task loss.
            train_loader: Training DataLoader (yields batches from
                :class:`FFHQDegradationDataset`).
            val_loader: Validation DataLoader.
            sanity_tensors: Dict of clean/degraded tensors used for periodic
                qualitative visualisation.
            lr: Initial learning rate for AdamW.
            weight_decay: L2 regularisation strength.
            device: Torch device string.
            output_dir: Directory for visualisation outputs.
            checkpoint_dir: Directory for saved checkpoints.
        """
        self.model = model
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.sanity_tensors = sanity_tensors
        self.device = device
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999)
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100_000, eta_min=1e-6
        )

        self.train_history: List[dict] = []
        self.val_history: List[dict] = []
        self.best_val_loss = float('inf')
        self.global_step = 0
        self.epoch = 0

    def train_one_epoch(
        self,
        max_steps: Optional[int] = None,
        log_interval: int = 100,
        vis_interval: int = 1000,
    ) -> float:
        """Train for one epoch.

        Args:
            max_steps: Stop early after this many batches (``None`` = full
                epoch).
            log_interval: Log loss every N steps.
            vis_interval: Visualise sanity set every N steps.

        Returns:
            Average total loss for the epoch.
        """
        self.model.train()
        epoch_losses: List[dict] = []

        for batch_idx, batch in enumerate(self.train_loader):
            if max_steps is not None and batch_idx >= max_steps:
                break

            I_clean = batch['clean'].to(self.device)
            I_deg_up = batch['degraded_up'].to(self.device)

            I_enh, R, L, C, _enc_feats = self.model(I_deg_up)
            total_loss, loss_dict = self.loss_fn(I_enh, R, L, C, I_clean, I_deg_up)

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            self.global_step += 1
            epoch_losses.append(loss_dict)

            if self.global_step % log_interval == 0:
                recent = epoch_losses[-log_interval:]
                avg_loss = np.mean([d['total'] for d in recent])
                avg_ssim = np.mean([d.get('enh/ssim', 0.0) for d in recent])
                avg_l1 = np.mean([d.get('enh/l1', 0.0) for d in recent])
                current_lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"  Step {self.global_step:>6d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"L1: {avg_l1:.4f} | "
                    f"SSIM: {avg_ssim:.4f} | "
                    f"LR: {current_lr:.2e}"
                )

            if self.global_step % vis_interval == 0:
                self._visualize_sanity_set()

        avg_epoch_loss = np.mean([d['total'] for d in epoch_losses]) if epoch_losses else 0.0
        self.train_history.append({
            'epoch': self.epoch,
            'step': self.global_step,
            'avg_loss': avg_epoch_loss,
        })
        return avg_epoch_loss

    @torch.no_grad()
    def validate(self, max_batches: Optional[int] = None) -> float:
        """Run validation and return average loss.

        Args:
            max_batches: Cap the number of validation batches (``None`` = all).

        Returns:
            Average validation loss.
        """
        self.model.eval()
        val_losses: List[dict] = []

        for batch_idx, batch in enumerate(self.val_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            I_clean = batch['clean'].to(self.device)
            I_deg_up = batch['degraded_up'].to(self.device)
            I_enh, R, L, C, _feats = self.model(I_deg_up)
            _total, loss_dict = self.loss_fn(I_enh, R, L, C, I_clean, I_deg_up)
            val_losses.append(loss_dict)

        avg_val_loss = np.mean([d['total'] for d in val_losses]) if val_losses else float('inf')
        self.val_history.append({'epoch': self.epoch, 'val_loss': avg_val_loss})
        return avg_val_loss

    def save_checkpoint(self, filename: str = 'efe_latest.pt') -> Path:
        """Save model, optimiser, and scheduler state to disk.

        Args:
            filename: Output filename (saved to ``self.checkpoint_dir``).

        Returns:
            Path to the saved checkpoint file.
        """
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / filename
        torch.save(
            {
                'epoch': self.epoch,
                'global_step': self.global_step,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_val_loss': self.best_val_loss,
                'train_history': self.train_history,
                'val_history': self.val_history,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Path) -> None:
        """Restore trainer state from a checkpoint file.

        Args:
            path: Path to a ``.pt`` checkpoint saved by :meth:`save_checkpoint`.

        Raises:
            FileNotFoundError: If *path* does not exist.
        """
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        self.epoch = ckpt.get('epoch', 0)
        self.global_step = ckpt.get('global_step', 0)
        self.best_val_loss = ckpt.get('best_val_loss', float('inf'))
        self.train_history = ckpt.get('train_history', [])
        self.val_history = ckpt.get('val_history', [])
        print(f"Checkpoint loaded: epoch {self.epoch}, step {self.global_step}")

    def train(
        self,
        num_epochs: int = TRAIN_EPOCHS,
        val_every: int = 1,
        max_steps_per_epoch: Optional[int] = None,
    ) -> None:
        """Run the full training loop.

        Args:
            num_epochs: Total number of epochs to train.
            val_every: Validate every N epochs.
            max_steps_per_epoch: Optional per-epoch step cap for debugging.
        """
        print(f"Starting training for {num_epochs} epochs on {self.device}.")
        for epoch_idx in range(num_epochs):
            self.epoch = epoch_idx + 1
            print(f"\n{'='*60}")
            print(f"Epoch {self.epoch}/{num_epochs}")
            print(f"{'='*60}")

            train_loss = self.train_one_epoch(max_steps=max_steps_per_epoch)
            print(f"  Train loss: {train_loss:.4f}")

            if epoch_idx % val_every == 0:
                val_loss = self.validate()
                print(f"  Val   loss: {val_loss:.4f}")

                self.save_checkpoint('efe_latest.pt')
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('efe_best.pt')
                    print(f"  ★ New best val loss: {val_loss:.4f}")

        print("\nTraining complete.")

    def _visualize_sanity_set(self) -> None:
        """Produce and save a quick qualitative visualisation on the sanity set."""
        self.model.eval()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            clean = self.sanity_tensors.get('clean')
            degraded = self.sanity_tensors.get('degraded_up')
            if clean is None or degraded is None:
                return
            clean = clean.to(self.device)
            degraded = degraded.to(self.device)
            I_enh, _R, _L, _C, _feats = self.model(degraded)

        n = min(4, clean.shape[0])
        fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
        if n == 1:
            axes = axes[None, :]
        for i in range(n):
            for col, (title, img) in enumerate(
                [('Degraded', degraded[i]), ('Enhanced', I_enh[i]), ('Clean', clean[i])]
            ):
                axes[i, col].imshow(tensor_to_numpy(img))
                axes[i, col].set_title(title)
                axes[i, col].axis('off')
        plt.suptitle(f"Sanity set — step {self.global_step}", fontsize=14)
        plt.tight_layout()
        out = self.output_dir / f'sanity_step_{self.global_step:06d}.png'
        plt.savefig(out, dpi=100, bbox_inches='tight')
        plt.close(fig)

        self.model.train()


# ============================================================
# SECTION 6: INFERENCE RUNNERS
# ============================================================

def efe_tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert an EFE output tensor to a PIL image.

    Args:
        t: Tensor with shape ``(1, 3, H, W)`` or ``(3, H, W)`` in [0, 1].

    Returns:
        ``uint8`` RGB PIL image.
    """
    t_np = t.detach().cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((t_np * 255).astype(np.uint8))


def pil_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """Convert a PIL image to a half-precision SUPIR-compatible tensor.

    SUPIR expects inputs in the range [-1, 1] with dtype ``float16``.

    Args:
        img: RGB PIL image.
        device: Target Torch device.

    Returns:
        Tensor of shape ``(1, 3, H, W)`` in [-1, 1], dtype ``float16``.
    """
    arr = np.array(img).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float16)


def tensor_to_pil(x) -> Image.Image:
    """Convert a SUPIR output tensor (or NumPy array) to a PIL image.

    Args:
        x: Tensor ``(1, 3, H, W)`` or ``(H, W, 3)`` NumPy array in [-1, 1].

    Returns:
        ``uint8`` RGB PIL image.
    """
    if isinstance(x, torch.Tensor):
        x = x.squeeze(0).permute(1, 2, 0).clamp(-1, 1).float().cpu().numpy()
    return Image.fromarray(((np.clip(x, -1, 1) + 1.0) * 127.5).astype(np.uint8))


def prepare_lr(img: Image.Image, target_min: int = 1024) -> Image.Image:
    """Upscale a small image to at least *target_min* on the shorter side, then
    pad to the nearest multiple of 64 (required by SUPIR's VAE).

    Args:
        img: Input PIL image.
        target_min: Minimum size along the shorter edge (pixels).

    Returns:
        Resized and padded PIL image.
    """
    w, h = img.size
    scale = max(target_min / w, target_min / h)
    if scale > 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    w, h = img.size
    return img.resize(((w // 64) * 64, (h // 64) * 64), Image.BICUBIC)


def structure_map_injection(
    efe_pil: Image.Image,
    cf_pil: Image.Image,
    strength: float = 0.38,
) -> Image.Image:
    """Inject EFE structural edges into a CodeFormer-restored face.

    CodeFormer occasionally hallucinates incorrect face geometry
    (e.g. shifted eyes, blurred nose bridge).  By overlaying high-frequency
    edge information extracted from the EFE output we guide CodeFormer's
    texture generation toward preserving the correct facial structure.

    Steps:

    1. Compute the Sobel gradient magnitude of the EFE output.
    2. Normalise edges to [0, 255] and stack into a 3-channel map.
    3. Blend: ``output = CodeFormer + strength * edges``.

    Args:
        efe_pil: EFE-enhanced face image (PIL).
        cf_pil: CodeFormer-restored face image (PIL).
        strength: Blending strength of the edge overlay.

    Returns:
        Edge-injected PIL image in ``uint8`` RGB.
    """
    efe_arr = np.array(efe_pil)
    cf_arr = np.array(cf_pil)
    H, W, _ = cf_arr.shape

    # Resize EFE image to match CodeFormer output resolution
    efe_arr = cv2.resize(efe_arr, (W, H), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(efe_arr, cv2.COLOR_RGB2GRAY)

    # Sobel gradient magnitude
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.GaussianBlur(cv2.magnitude(grad_x, grad_y), (3, 3), 0.5).astype(np.float32)

    # Normalise to [0, 255]
    max_val = np.max(edges)
    if max_val > 0:
        edges = (edges / max_val) * 255.0

    struct = np.stack([edges] * 3, axis=-1)
    inject = np.clip(cf_arr.astype(np.float32) + strength * struct, 0, 255).astype(np.uint8)
    return Image.fromarray(inject)


def fft_highfreq(img: torch.Tensor, cutoff: float = 0.15) -> torch.Tensor:
    """Extract high-frequency components using FFT masking.

    Applies a high-pass filter in the frequency domain by zeroing out the
    low-frequency disc of radius *cutoff* (normalised to [-1, 1]).

    Args:
        img: Image tensor ``(B, C, H, W)``.
        cutoff: Normalised frequency cutoff radius (0–1).

    Returns:
        High-frequency residual tensor, same shape as *img*.
    """
    B, C, H, W = img.shape
    fft = torch.fft.fftshift(torch.fft.fft2(img))

    y = torch.linspace(-1, 1, H, device=img.device)
    x = torch.linspace(-1, 1, W, device=img.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    radius = torch.sqrt(xx ** 2 + yy ** 2)

    # High-pass mask: pass frequencies outside the cutoff radius
    mask = (radius > cutoff).float().unsqueeze(0).unsqueeze(0)
    hf = torch.fft.ifft2(torch.fft.ifftshift(fft * mask)).real
    return hf


def sobel_edges(img: torch.Tensor) -> torch.Tensor:
    """Compute a per-pixel edge confidence map using Sobel operators.

    Args:
        img: Image tensor ``(B, C, H, W)`` in [0, 1].

    Returns:
        Edge magnitude map ``(B, 1, H, W)`` in [0, 1].
    """
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=img.device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=img.device
    ).view(1, 1, 3, 3)

    edges = torch.zeros(img.shape[0], 1, img.shape[2], img.shape[3], device=img.device)
    for c in range(img.shape[1]):
        channel = img[:, c:c + 1]
        gx = F.conv2d(channel, sobel_x, padding=1)
        gy = F.conv2d(channel, sobel_y, padding=1)
        edges += torch.sqrt(gx ** 2 + gy ** 2)
    edges /= img.shape[1]
    return torch.clamp(edges, 0, 1)


def run_codeformer(
    pil_img: Image.Image,
    fidelity_weight: float = 0.65,
    upscale: int = 1,
    tmp_in: str = '/tmp/cf_in',
    tmp_out: str = '/tmp/cf_out',
) -> Image.Image:
    """Run CodeFormer face restoration via subprocess.

    CodeFormer must be cloned at :data:`CODEFORMER_SCRIPT`.

    The ``fidelity_weight`` parameter trades off between input fidelity and
    hallucinated texture quality:

    * ``1.0`` — faithful to input (identity-preserving, less detail).
    * ``0.0`` — maximum texture invention (sharper, but may drift).
    * ``0.65`` is the benchmark default, balancing both.

    Args:
        pil_img: Input face image.
        fidelity_weight: CodeFormer fidelity parameter in [0, 1].
        upscale: Integer upscale factor passed to CodeFormer (1 = no resize).
        tmp_in: Temporary input directory for the subprocess.
        tmp_out: Temporary output directory for the subprocess.

    Returns:
        Restored face PIL image.

    Raises:
        RuntimeError: If the CodeFormer subprocess exits with a non-zero code.
        FileNotFoundError: If the output image is not found after the run.
    """
    os.makedirs(tmp_in, exist_ok=True)
    os.makedirs(tmp_out, exist_ok=True)

    in_path = os.path.join(tmp_in, 'input.png')
    pil_img.save(in_path)

    cmd = [
        'python', str(CODEFORMER_SCRIPT),
        '--input_path',      in_path,
        '--output_path',     tmp_out,
        '--fidelity_weight', str(fidelity_weight),
        '--upscale',         str(upscale),
        '--bg_upsampler',    'None',
        '--face_upsample',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"CodeFormer inference failed.\nStderr:\n{result.stderr[-2000:]}"
        )

    for subfolder in ('final_results', 'restored_faces', ''):
        out_path = os.path.join(tmp_out, subfolder, 'input.png')
        if os.path.exists(out_path):
            return Image.open(out_path).convert('RGB')

    raise FileNotFoundError(f"CodeFormer output not found in {tmp_out}")


def run_gfpgan(
    pil_img: Image.Image,
    upscale: int = 4,
    tmp_in: str = '/tmp/gfp_in',
    tmp_out: str = '/tmp/gfp_out',
) -> Image.Image:
    """Run GFPGAN face restoration via subprocess.

    GFPGAN must be cloned at the location referenced by :data:`GFPGAN_SCRIPT`.

    Args:
        pil_img: Input face image.
        upscale: Integer upscale factor.
        tmp_in: Temporary input directory.
        tmp_out: Temporary output directory.

    Returns:
        Restored face PIL image.

    Raises:
        RuntimeError: If the GFPGAN subprocess fails.
        FileNotFoundError: If the output image is not found.
    """
    os.makedirs(tmp_in, exist_ok=True)
    os.makedirs(tmp_out, exist_ok=True)

    in_path = os.path.join(tmp_in, 'input.png')
    pil_img.save(in_path)

    cmd = [
        'python', str(GFPGAN_SCRIPT),
        '-i', tmp_in,
        '-o', tmp_out,
        '-v', '1.3',
        '-s', str(upscale),
        '--bg_upsampler', 'realesrgan',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"GFPGAN inference failed.\nStderr:\n{result.stderr[-2000:]}")

    out_path = os.path.join(tmp_out, 'restored_imgs', 'input.png')
    if os.path.exists(out_path):
        return Image.open(out_path).convert('RGB')

    raise FileNotFoundError(f"GFPGAN output not found: {out_path}")


def run_realesrgan(
    pil_img: Image.Image,
    upscale: int = 4,
    tmp_in: str = '/tmp/resr_in',
    tmp_out: str = '/tmp/resr_out',
) -> Image.Image:
    """Run Real-ESRGAN super-resolution via subprocess.

    Real-ESRGAN must be cloned at the location referenced by
    :data:`REALESRGAN_SCRIPT`.

    Args:
        pil_img: Input image.
        upscale: Integer upscale factor.
        tmp_in: Temporary input directory.
        tmp_out: Temporary output directory.

    Returns:
        Super-resolved PIL image.

    Raises:
        RuntimeError: If the Real-ESRGAN subprocess fails.
        FileNotFoundError: If the output image is not found.
    """
    os.makedirs(tmp_in, exist_ok=True)
    os.makedirs(tmp_out, exist_ok=True)

    in_path = os.path.join(tmp_in, 'input.png')
    pil_img.save(in_path)

    cmd = [
        'python', str(REALESRGAN_SCRIPT),
        '-n', 'RealESRGAN_x4plus',
        '-i', tmp_in,
        '-o', tmp_out,
        '--outscale', str(upscale),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Real-ESRGAN inference failed.\nStderr:\n{result.stderr[-2000:]}"
        )

    out_path = os.path.join(tmp_out, 'input_out.png')
    if os.path.exists(out_path):
        return Image.open(out_path).convert('RGB')

    raise FileNotFoundError(f"Real-ESRGAN output not found: {out_path}")


def run_zerodce(
    dark_tensor: torch.Tensor,
    dce_net: nn.Module,
) -> Image.Image:
    """Run Zero-DCE on a dark tensor and return a PIL image.

    Args:
        dark_tensor: Dark input tensor ``(1, 3, H, W)`` in [0, 1].
        dce_net: Loaded Zero-DCE model (``enhance_net_nopool`` instance).

    Returns:
        Enhanced PIL image in ``uint8`` RGB.
    """
    with torch.no_grad():
        _curve, enhanced_tensor, _curve2 = dce_net(dark_tensor)
    enhanced_np = (
        enhanced_tensor.detach().cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy()
    )
    return Image.fromarray((enhanced_np * 255).astype(np.uint8))


# ============================================================
# SECTION 7: BENCHMARK LOOP
# ============================================================

def apply_paper_degradation(
    clean_tensor: torch.Tensor,
    scale_factor: int = BENCHMARK_SCALE_FACTOR,
    low_light_factor: float = 0.3,
) -> torch.Tensor:
    """Apply the deterministic mathematical degradation used in the paper.

    This is a simplified (non-physics-based) degradation for the benchmark:
    bicubic downscaling followed by multiplicative intensity reduction.  The
    result is upscaled back to 256×256 as input to all compared models.

    Args:
        clean_tensor: Clean image tensor ``(1, 3, H, W)`` or ``(3, H, W)``
            in [0, 1].
        scale_factor: Integer downscale factor before upsampling.
        low_light_factor: Multiplicative attenuation of pixel values.

    Returns:
        Degraded-and-upsampled tensor ``(1, 3, 256, 256)`` in [0, 1].
    """
    if clean_tensor.dim() == 3:
        clean_tensor = clean_tensor.unsqueeze(0)

    _, _, h, w = clean_tensor.shape
    lr_h, lr_w = h // scale_factor, w // scale_factor

    # Downscale → attenuate → upscale to 256×256
    lr_tensor = F.interpolate(
        clean_tensor, size=(lr_h, lr_w), mode='bicubic', align_corners=False
    )
    lr_low_light = (lr_tensor * low_light_factor).clamp(0, 1)
    degraded_up = F.interpolate(
        lr_low_light, size=(256, 256), mode='bicubic', align_corners=False
    )
    return degraded_up


def run_benchmark(
    efe: EnhancementFrontEnd,
    dce_net: nn.Module,
    supir_model,
    lpips_vgg,
    dists_metric,
    device: torch.device,
    scale_factor: int = BENCHMARK_SCALE_FACTOR,
    ll_factors: List[float] = None,
    n_images: int = N_BENCHMARK_IMAGES,
) -> None:
    """Run the full head-to-head benchmark and print a results table.

    Evaluates five methods on *n_images* randomly sampled test images:

    * ZeroDCE + Bicubic
    * ZeroDCE + RealESRGAN
    * ZeroDCE + GFPGAN
    * ZeroDCE + PureSUPIR
    * Ours (EFE → CodeFormer → Structure Injection → SUPIR)

    Metrics are PSNR, FSIM, DISTS, and LPIPS at 1024×1024.

    Args:
        efe: Trained :class:`EnhancementFrontEnd` model (eval mode).
        dce_net: Loaded Zero-DCE model (eval mode).
        supir_model: Loaded SUPIR model.
        lpips_vgg: Pre-loaded VGG LPIPS instance.
        dists_metric: Pre-loaded ``piq.DISTS`` instance.
        device: Torch device for all tensor operations.
        scale_factor: Degradation downscale factor.
        ll_factors: List of low-light attenuation factors to sweep.
        n_images: Number of test images to benchmark.
    """
    if ll_factors is None:
        ll_factors = BENCHMARK_LL_FACTORS

    to_tensor_256 = T.Compose([T.Resize((256, 256)), T.ToTensor()])
    models_to_eval = [
        'ZeroDCE+Bicubic',
        'ZeroDCE+RealESRGAN',
        'ZeroDCE+GFPGAN',
        'ZeroDCE+PureSUPIR',
        'Ours(EFE+Proposed)',
    ]

    all_images = [
        os.path.join(dp, f)
        for dp, _dn, filenames in os.walk(INPUT_DIR)
        for f in filenames
        if f.lower().endswith(('.png', '.jpg'))
    ]
    sample_imgs = random.sample(all_images, min(n_images, len(all_images)))

    for ll_factor in ll_factors:
        print(f"\n{'='*75}")
        print(f"RUNNING EXPERIMENT: SCALE {scale_factor}x | LL FACTOR {ll_factor}")
        print(f"{'='*75}")

        agg_metrics = {m: defaultdict(list) for m in models_to_eval}

        for idx, img_path in enumerate(sample_imgs, start=1):
            img_name = os.path.basename(img_path)
            print(f"\n[{idx}/{n_images}] Benchmarking {img_name}")

            hr_pil = Image.open(img_path).convert('RGB')
            clean_tensor_256 = to_tensor_256(hr_pil).to(device)
            degraded_up_256 = apply_paper_degradation(
                clean_tensor_256, scale_factor=scale_factor, low_light_factor=ll_factor
            )

            # ── Baseline relighting: Zero-DCE ──────────────────────────
            pil_zero_dce = run_zerodce(degraded_up_256, dce_net)

            # ── Proposed relighting: EFE ───────────────────────────────
            with torch.no_grad():
                I_enh_tensor, _, _, _, _ = efe(degraded_up_256)
            pil_efe = efe_tensor_to_pil(I_enh_tensor)

            eval_dict: Dict[str, dict] = {}

            # --- Baselines (all powered by Zero-DCE) ---
            print("  -> Bicubic (Zero-DCE)")
            pil_bicubic = pil_zero_dce.resize((1024, 1024), Image.BICUBIC)
            eval_dict['ZeroDCE+Bicubic'] = {
                'img': pil_bicubic,
                'metrics': calculate_metrics_1024(pil_bicubic, hr_pil, device, lpips_vgg, dists_metric),
            }

            print("  -> Real-ESRGAN (Zero-DCE)")
            try:
                pil_resrgan = run_realesrgan(pil_zero_dce, upscale=4)
            except (RuntimeError, FileNotFoundError) as exc:
                warnings.warn(f"RealESRGAN failed: {exc}; using Bicubic fallback")
                pil_resrgan = pil_zero_dce.resize((1024, 1024), Image.BICUBIC)
            eval_dict['ZeroDCE+RealESRGAN'] = {
                'img': pil_resrgan,
                'metrics': calculate_metrics_1024(pil_resrgan, hr_pil, device, lpips_vgg, dists_metric),
            }

            print("  -> GFPGAN (Zero-DCE)")
            try:
                pil_gfpgan = run_gfpgan(pil_zero_dce, upscale=4)
            except (RuntimeError, FileNotFoundError) as exc:
                warnings.warn(f"GFPGAN failed: {exc}; using Bicubic fallback")
                pil_gfpgan = pil_zero_dce.resize((1024, 1024), Image.BICUBIC)
            eval_dict['ZeroDCE+GFPGAN'] = {
                'img': pil_gfpgan,
                'metrics': calculate_metrics_1024(pil_gfpgan, hr_pil, device, lpips_vgg, dists_metric),
            }

            print("  -> PureSUPIR (Zero-DCE)")
            lr_input_pure = prepare_lr(pil_zero_dce, target_min=1024)
            with torch.no_grad():
                out_pure = supir_model.batchify_sample(
                    pil_to_tensor(lr_input_pure, device),
                    p=[SUPIR_POS_PROMPT],
                    n_p=SUPIR_NEG_PROMPT,
                    num_steps=20,
                    restoration_scale=3.6,
                    s_churn=8,
                    s_noise=1.003,
                    cfg_scale=5,
                    control_scale=0.5,
                )
            pil_pure_supir = tensor_to_pil(out_pure[0])
            eval_dict['ZeroDCE+PureSUPIR'] = {
                'img': pil_pure_supir,
                'metrics': calculate_metrics_1024(pil_pure_supir, hr_pil, device, lpips_vgg, dists_metric),
            }

            # --- Proposed pipeline (EFE → CF → inject → SUPIR) ---
            print("  -> Proposed Pipeline (EFE)")
            cf_1x_pil = run_codeformer(pil_efe, upscale=1)
            injected_pil = structure_map_injection(pil_efe, cf_1x_pil)
            lr_input_prop = prepare_lr(injected_pil, target_min=1024)
            with torch.no_grad():
                out_prop = supir_model.batchify_sample(
                    pil_to_tensor(lr_input_prop, device),
                    p=[SUPIR_POS_PROMPT],
                    n_p=SUPIR_NEG_PROMPT,
                    num_steps=24,
                    restoration_scale=3.6,
                    s_churn=8,
                    s_noise=1.003,
                    cfg_scale=5,
                    control_scale=0.5,
                )
            pil_proposed = tensor_to_pil(out_prop[0])
            eval_dict['Ours(EFE+Proposed)'] = {
                'img': pil_proposed,
                'metrics': calculate_metrics_1024(pil_proposed, hr_pil, device, lpips_vgg, dists_metric),
            }

            for method in eval_dict:
                for metric_key in ('psnr', 'fsim', 'dists', 'lpips'):
                    agg_metrics[method][metric_key].append(
                        eval_dict[method]['metrics'][metric_key]
                    )

        # ── Print results table ──────────────────────────────────────────
        print(f"\n{'-'*75}")
        print(
            f"FAIR COMPARISON (1024×1024) | LL FACTOR: {ll_factor} | {n_images} IMAGES"
        )
        print(
            f"{'Method':<25} | {'PSNR ↑':>8} | {'FSIM ↑':>8} | {'DISTS ↓':>8} | {'LPIPS ↓':>8}"
        )
        print(f"{'-'*75}")
        for method in models_to_eval:
            p_mean = np.mean(agg_metrics[method]['psnr'])
            f_mean = np.mean(agg_metrics[method]['fsim'])
            d_mean = np.mean(agg_metrics[method]['dists'])
            lpips_mean = np.mean(agg_metrics[method]['lpips'])
            print(
                f"{method:<25} | {p_mean:>8.2f} | {f_mean:>8.4f} | "
                f"{d_mean:>8.4f} | {lpips_mean:>8.4f}"
            )
        print(f"{'-'*75}\n")


# ============================================================
# SECTION 8: VISUALIZATION
# ============================================================

def create_comparison_grid(
    images_dict: Dict[str, torch.Tensor],
    title: str = "Degradation Comparison",
) -> plt.Figure:
    """Create a horizontal image-comparison grid from a dict of tensors.

    Args:
        images_dict: Ordered dict mapping label → tensor.  Keys ending with
            ``'_meta'`` are skipped.
        title: Figure super-title.

    Returns:
        Matplotlib :class:`~matplotlib.figure.Figure`.
    """
    display_keys = [k for k in images_dict if not k.endswith('_meta')]
    n = len(display_keys)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, name in zip(axes, display_keys):
        img = images_dict[name]
        if isinstance(img, torch.Tensor):
            img_np = tensor_to_numpy(img)
            h, w = img_np.shape[:2]
            ax.imshow(img_np)
            ax.set_title(f"{name}\n({w}×{h})", fontsize=10)
        ax.axis('off')

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def generate_benchmark_grid(
    results: list,
    scale_factor: int,
    output_path: str,
) -> None:
    """Render and save the six-column benchmark comparison grid.

    Each row corresponds to one test image; columns show:
    Z-DCE+Bicubic, Z-DCE+RealESR, Z-DCE+GFPGAN, Z-DCE+PureSUPIR,
    Ours (EFE+Proposed), Ground Truth.

    Args:
        results: List of result dicts from the benchmark loop, each with
            keys ``'name'``, ``'gt'``, and ``'eval'``.
        scale_factor: Scale factor label printed in the title.
        output_path: File path to save the figure (PNG).
    """
    viz_results = results[:2]
    n = len(viz_results)
    headers = [
        '1: Z-DCE+Bicubic', '2: Z-DCE+RealESR', '3: Z-DCE+GFPGAN',
        '4: Z-DCE+PureSUPIR', '5: Ours (EFE+SUPIR)', '6: Ground Truth',
    ]
    methods = [
        'ZeroDCE+Bicubic', 'ZeroDCE+RealESRGAN', 'ZeroDCE+GFPGAN',
        'ZeroDCE+PureSUPIR', 'Ours(EFE+Proposed)',
    ]

    fig, axes = plt.subplots(n, 6, figsize=(36, 7 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for col, title in enumerate(headers):
        axes[0, col].set_title(title, fontsize=16, fontweight='bold', pad=15)

    for row, res in enumerate(viz_results):
        imgs = [res['eval'][m]['img'] for m in methods] + [res['gt']]
        for col, img in enumerate(imgs):
            axes[row, col].imshow(np.array(img))
            axes[row, col].axis('off')
            if col < 5:
                m_dict = res['eval'][methods[col]]['metrics']
                axes[row, col].text(
                    0.5, -0.1,
                    f"PSNR: {m_dict['psnr']:.2f} | LPIPS: {m_dict['lpips']:.3f}\n"
                    f"DISTS: {m_dict['dists']:.3f}",
                    ha='center', va='top', transform=axes[row, col].transAxes,
                    fontsize=14, fontweight='bold',
                )

    plt.suptitle(
        f"1024×1024 Relighting & SR Comparison | Scale {scale_factor}×",
        fontsize=24, fontweight='bold', y=1.05,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Grid saved to {output_path}")


# ============================================================
# SECTION 9: ENTRY POINT
# ============================================================

if __name__ == '__main__':
    # ── Device setup ────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu_props.name}  |  VRAM: {gpu_props.total_memory / 1e9:.1f} GB")

    torch.backends.cudnn.benchmark = True

    # ── Create output directories ────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load EFE ────────────────────────────────────────────────────────
    print("\nLoading EFE model...")
    efe = EnhancementFrontEnd(
        in_channels=3, out_channels=3, dim=48,
        num_blocks=[2, 3, 3, 4], num_heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66, bias=True,
    ).to(device)

    if EFE_CKPT_PATH.exists():
        ckpt = torch.load(EFE_CKPT_PATH, map_location=device, weights_only=False)
        efe.load_state_dict(ckpt['model_state_dict'])
        print(f"EFE checkpoint loaded from {EFE_CKPT_PATH}")
    else:
        print(f"WARNING: EFE checkpoint not found at {EFE_CKPT_PATH}. Using random weights.")
    efe.eval()

    # ── Load Zero-DCE ────────────────────────────────────────────────────
    print("Loading Zero-DCE baseline...")
    sys.path.insert(0, str(ZERODCE_MODEL_DIR))
    try:
        import model as zerodce_module  # noqa: E402  (dynamic import)
        dce_net = zerodce_module.enhance_net_nopool().to(device)
        dce_net.load_state_dict(
            torch.load(str(ZERODCE_CKPT), map_location=device)
        )
        dce_net.eval()
        print("Zero-DCE loaded.")
    except (ImportError, FileNotFoundError) as exc:
        print(f"WARNING: Zero-DCE not available ({exc}). Baseline methods will fail.")
        dce_net = None

    # ── Load SUPIR ───────────────────────────────────────────────────────
    print("Loading SUPIR model...")
    supir_model = None
    try:
        from SUPIR.util import create_SUPIR_model  # noqa: E402
        supir_model = create_SUPIR_model(
            '/opt/SUPIR/options/SUPIR_v0.yaml', SUPIR_sign='Q'
        )
        supir_model.ae_dtype = torch.bfloat16
        supir_model.model.dtype = torch.float16
        supir_model = supir_model.half().cuda().eval()
        supir_model.init_tile_vae(encoder_tile_size=512, decoder_tile_size=64)
        print("SUPIR loaded.")
    except (ImportError, FileNotFoundError) as exc:
        print(f"WARNING: SUPIR not available ({exc}). SUPIR-based methods will fail.")

    # ── Load metric models ───────────────────────────────────────────────
    print("Loading metric models (LPIPS, DISTS)...")
    lpips_vgg = None
    dists_metric_inst = None
    if lpips is not None:
        lpips_vgg = lpips.LPIPS(net='vgg').to(device).eval()
    if piq is not None:
        dists_metric_inst = piq.DISTS().to(device)

    # ── Run benchmark ────────────────────────────────────────────────────
    print("\nStarting benchmark...")
    run_benchmark(
        efe=efe,
        dce_net=dce_net,
        supir_model=supir_model,
        lpips_vgg=lpips_vgg,
        dists_metric=dists_metric_inst,
        device=device,
        scale_factor=BENCHMARK_SCALE_FACTOR,
        ll_factors=BENCHMARK_LL_FACTORS,
        n_images=N_BENCHMARK_IMAGES,
    )

    print("\nBenchmark complete.")