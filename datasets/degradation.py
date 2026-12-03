#!/usr/bin/env python3
"""Physically motivated game-render degradation for 720p & 900p from 1080p native renders."""

from typing import Tuple
import cv2
import numpy as np


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Convert [0, 1] sRGB float32 image to linear light."""
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Convert [0, 1] linear light float32 image back to sRGB."""
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.0031308, img * 12.92, 1.055 * (img ** (1.0 / 2.4)) - 0.055).astype(np.float32)


class GameRenderDegrader:
    """Models real-time game rendering at lower internal resolution (720p / 900p).

    Unlike naive sRGB bicubic downsampling, real game renderers sample geometry/textures
    in linear light with rasterizer aliasing, mild mip bias, or light TAA softness before
    tone-mapping/sRGB 8-bit quantization.
    """

    def __init__(self, deterministic: bool = False):
        self.deterministic = deterministic

    def degrade(
        self,
        hr_rgb_u8: np.ndarray,
        target_wh: Tuple[int, int],
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Downscale 1080p RGB uint8 frame to target_wh=(W, H) simulating game rendering."""
        w, h = target_wh
        hr_f = hr_rgb_u8.astype(np.float32) / 255.0
        lin = srgb_to_linear(hr_f)

        if self.deterministic or rng is None:
            # Deterministic evaluation degradation: linear-light area prefilter + slight mip crispness
            lr_area = cv2.resize(lin, (w, h), interpolation=cv2.INTER_AREA)
            lr_lin = cv2.resize(lin, (w, h), interpolation=cv2.INTER_LINEAR)
            out_lin = 0.75 * lr_area + 0.25 * lr_lin
        else:
            mode = float(rng.random())
            if mode < 0.45:
                # Standard linear-light rasterizer box/area prefilter
                out_lin = cv2.resize(lin, (w, h), interpolation=cv2.INTER_AREA)
            elif mode < 0.80:
                # Slightly aliased bilinear-sampled game render (no TAA / crisp rasterization)
                out_lin = cv2.resize(lin, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                # Mild TAA softness before downscale
                sigma = float(rng.uniform(0.35, 0.65))
                blurred = cv2.GaussianBlur(lin, (3, 3), sigmaX=sigma)
                out_lin = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_AREA)

        srgb = linear_to_srgb(out_lin)
        return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)

    def degrade_taa_fixed(
        self,
        hr_rgb_u8: np.ndarray,
        target_wh: Tuple[int, int],
        sigma: float = 0.55,
    ) -> np.ndarray:
        """Deterministic realistic TAA-soft 720p render degradation for unseen benchmark evaluation."""
        w, h = target_wh
        lin = srgb_to_linear(hr_rgb_u8.astype(np.float32) / 255.0)
        blurred = cv2.GaussianBlur(lin, (5, 5), sigmaX=sigma, sigmaY=sigma)
        out_lin = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_AREA)
        srgb = linear_to_srgb(out_lin)
        return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)

    def degrade_diverse(
        self,
        hr_rgb_u8: np.ndarray,
        target_wh: Tuple[int, int],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Multi-order realistic game-engine 720p degradation (No-AA / TAA-soft / mild CAS + 8-bit dither)."""
        w, h = target_wh
        lin = srgb_to_linear(hr_rgb_u8.astype(np.float32) / 255.0)
        mode = float(rng.random())
        if mode < 0.45:
            # 45% Clean / No-AA / MSAA crisp rasterizer
            interp = cv2.INTER_AREA if rng.random() < 0.6 else cv2.INTER_LINEAR
            out_lin = cv2.resize(lin, (w, h), interpolation=interp)
        elif mode < 0.80:
            # 35% TAA / temporal anti-aliasing anisotropic softness
            sx = float(rng.uniform(0.35, 0.85))
            sy = float(rng.uniform(0.35, 0.85))
            blurred = cv2.GaussianBlur(lin, (5, 5), sigmaX=sx, sigmaY=sy)
            out_lin = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_AREA)
        else:
            # 20% In-engine mild CAS pre-sharpen + subtle dark-scene 8-bit dither/grain
            blur = cv2.GaussianBlur(lin, (3, 3), sigmaX=0.8)
            amount = float(rng.uniform(0.08, 0.22))
            sharp_lin = np.clip(lin + amount * (lin - blur), 0.0, 1.0)
            out_lin = cv2.resize(sharp_lin, (w, h), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.65:
                sigma_n = float(rng.uniform(0.0, 1.0)) / 255.0
                if sigma_n > 0.0:
                    out_lin = np.clip(out_lin + rng.normal(0.0, sigma_n, size=out_lin.shape).astype(np.float32), 0.0, 1.0)

        srgb = linear_to_srgb(out_lin)
        return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)

    def sample_diverse_params(
        self,
        rng: np.random.Generator,
        p_noaa: float = 0.35,
        p_taa: float = 0.45,
    ) -> dict:
        """Sample deterministic degradation parameters reusable across temporal frame pairs."""
        u = float(rng.random())
        if u < p_noaa:
            mode = "no_aa"
        elif u < p_noaa + p_taa:
            mode = "taa"
        else:
            mode = "cas"
        interp = int(cv2.INTER_AREA if rng.random() < 0.6 else cv2.INTER_LINEAR)
        sx = float(rng.uniform(0.35, 0.85))
        sy = float(rng.uniform(0.35, 0.85))
        cas_amount = float(rng.uniform(0.08, 0.22))
        sigma_n = float(rng.uniform(0.0, 1.0)) / 255.0 if rng.random() < 0.65 else 0.0
        noise_seed = int(rng.integers(0, 2**31 - 1))
        return {
            "mode": mode,
            "interp": interp,
            "sx": sx,
            "sy": sy,
            "cas_amount": cas_amount,
            "sigma_n": sigma_n,
            "noise_seed": noise_seed,
        }

    def degrade_with_params(
        self,
        hr_rgb_u8: np.ndarray,
        target_wh: Tuple[int, int],
        params: dict,
        noise_rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply exact pre-sampled degradation parameters deterministically."""
        w, h = target_wh
        lin = srgb_to_linear(hr_rgb_u8.astype(np.float32) / 255.0)
        mode = params.get("mode", "no_aa")

        if mode == "no_aa":
            interp = int(params.get("interp", cv2.INTER_AREA))
            out_lin = cv2.resize(lin, (w, h), interpolation=interp)
        elif mode == "taa":
            sx = float(params.get("sx", 0.55))
            sy = float(params.get("sy", 0.55))
            blurred = cv2.GaussianBlur(lin, (5, 5), sigmaX=sx, sigmaY=sy)
            out_lin = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_AREA)
        elif mode == "cas":
            blur = cv2.GaussianBlur(lin, (3, 3), sigmaX=0.8)
            amount = float(params.get("cas_amount", 0.15))
            sharp_lin = np.clip(lin + amount * (lin - blur), 0.0, 1.0)
            out_lin = cv2.resize(sharp_lin, (w, h), interpolation=cv2.INTER_AREA)
            sigma_n = float(params.get("sigma_n", 0.0))
            if sigma_n > 0.0:
                nrng = noise_rng if noise_rng is not None else np.random.default_rng(int(params.get("noise_seed", 0)))
                noise = nrng.normal(0.0, sigma_n, size=out_lin.shape).astype(np.float32)
                out_lin = np.clip(out_lin + noise, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown degradation mode: {mode}")

        srgb = linear_to_srgb(out_lin)
        return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
