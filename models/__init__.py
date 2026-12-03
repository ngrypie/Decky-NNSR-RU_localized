"""Linux Auto SR model registry and factory."""

from typing import Callable, Dict, List
import torch.nn as nn

from models.baselines import FSR1Upscaler, InterpolateBaseline, Lanczos3Baseline
from models.fsrcnn import FSRCNN_Game
from models.naf_teacher import NAFGameTeacher
from models.rep_gamesr import RepGameSR
from models.rfdn import RFDN_Game
from models.s2d_autosr import S2D_AutoSR
from models.unet_autosr import UNET_PRESETS, UNet_AutoSR, build_unet_preset


def _get_registry(scale_key: str = "720p", **kwargs) -> Dict[str, Callable[[], nn.Module]]:
    registry: Dict[str, Callable[[], nn.Module]] = {
        "fsrcnn_game_y": lambda: FSRCNN_Game(scale_key=scale_key, d=32, s=12, m=4, luma_only=True),
        "repgamesr_small_y": lambda: RepGameSR(scale_key=scale_key, channels=32, num_layers=6, luma_only=True),
        "s2d_autosr_nano_y": lambda: S2D_AutoSR(scale_key=scale_key, channels=32, num_layers=6, luma_only=True, **kwargs),
        "s2d_autosr_nano_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=32, num_layers=6, luma_only=False, **kwargs),
        "s2d_autosr_nano_rgb_v2": lambda: S2D_AutoSR(scale_key=scale_key, channels=32, num_layers=6, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_nano_c64b2_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=64, num_layers=2, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_nano_c32b4_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=32, num_layers=4, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_c32b10_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=32, num_layers=10, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_balanced_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=48, num_layers=8, luma_only=False, **kwargs),
        "s2d_autosr_balanced_rgb_v2": lambda: S2D_AutoSR(scale_key=scale_key, channels=48, num_layers=8, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_xax60_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=64, num_layers=4, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_c64b5_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=64, num_layers=5, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_c64b6_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=64, num_layers=6, luma_only=False, use_asym=True, **kwargs),
        "s2d_autosr_balanced_y": lambda: S2D_AutoSR(scale_key=scale_key, channels=48, num_layers=8, luma_only=True, **kwargs),
        "s2d_autosr_pro_rgb": lambda: S2D_AutoSR(scale_key=scale_key, channels=64, num_layers=10, luma_only=False, **kwargs),
        "s2d_autosr_balanced_hybrid": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=48, num_layers=8, luma_only=False, x900_mode="hybrid", **kwargs
        ),
        # M4A HIL-verified S2D sweet spots (baseline rep3x3 & RepDBBECB3x3 / RepDBB5x5)
        "s2d_c64b1_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=1, luma_only=False, use_asym=True, **kwargs
        ),
        "s2d_c64b1_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=1, luma_only=False, block_type="repdbbecb3x3", **kwargs
        ),
        "s2d_c32b4_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=32, num_layers=4, luma_only=False, block_type="repdbbecb3x3", **kwargs
        ),
        "s2d_c64b2_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=2, luma_only=False, block_type="repdbbecb3x3", **kwargs
        ),
        "s2d_c64b2_k5_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=2, luma_only=False, use_asym=True, bottleneck_k5=True, **kwargs
        ),
        "s2d_c64b2_k5_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=2, luma_only=False, block_type="repdbbecb3x3", bottleneck_k5=True, **kwargs
        ),
        "s2d_c64b3_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=3, luma_only=False, use_asym=True, **kwargs
        ),
        "s2d_c64b3_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=3, luma_only=False, block_type="repdbbecb3x3", **kwargs
        ),
        "s2d_c64b3_k5_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=3, luma_only=False, use_asym=True, bottleneck_k5=True, **kwargs
        ),
        "s2d_c64b3_k5_repdbb_rgb": lambda: S2D_AutoSR(
            scale_key=scale_key, channels=64, num_layers=3, luma_only=False, block_type="repdbbecb3x3", bottleneck_k5=True, **kwargs
        ),
        "rfdn_game_rgb": lambda: RFDN_Game(scale_key=scale_key, channels=48, num_blocks=4, use_s2d=True),
        "rfdn_pro_rgb": lambda: RFDN_Game(scale_key=scale_key, channels=64, num_blocks=6, use_s2d=True),
        "naf_teacher": lambda: NAFGameTeacher(scale_key=scale_key, channels=128, num_blocks=16, **kwargs),
        "naf_teacher_dw3": lambda: NAFGameTeacher(scale_key=scale_key, channels=128, num_blocks=16, **{"dw_k": 3, **kwargs}),
    }
    for preset_name in UNET_PRESETS:
        registry[preset_name] = (lambda pname=preset_name: build_unet_preset(pname, scale_key=scale_key, **kwargs))
    return registry


def list_models() -> List[str]:
    """Return sorted list of all registered model names."""
    return sorted(_get_registry().keys())


def build_model(name: str, scale_key: str = "720p", **kwargs) -> nn.Module:
    """Create a candidate neural architecture by canonical experiment name."""
    registry = _get_registry(scale_key=scale_key, **kwargs)
    if name not in registry:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(registry.keys())}")
    return registry[name]()
