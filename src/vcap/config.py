"""Load the self-contained v20.49 configuration and runtime paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .prompts import PromptConfig, load_prompts

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class Config:
    version: str = "v20.49"
    backbone: str = "minimax_h3"
    unet: str = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    text_encoder: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    video_vae: str = "minimax_h3_video_vae_int8_convrot.safetensors"
    flow_shift: float = 12.0
    window_frames: int = 124
    window_context: int = 17
    causal_window_conditioning: bool = True
    sam3_checkpoint: Path = REPO_ROOT / "work/sam3/sam3.pt"
    sam3_sha256: str = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"

    fps: int = 24

    ramp_frames: int = 6
    neg_cfg: float = 1.0
    seed: int = 7591
    ownership_writeback: bool = True
    sam3_refine: bool = True
    max_concepts: int = 8
    spatial_flowedit: bool = True
    boundary_blur_sigma: float = 0.0
    spatial_context_floor: float = 0.15
    distance_buffer_px: int = 24
    sam_object_wrap: bool = True
    scale_adaptive_buffer: bool = True
    st3d_motion_buffer: bool = True
    progress_space_mask: bool = True
    discrete_sampler_mode: str = "semantic_7x4"
    physics_respect_vacated_mask: bool = True
    planner_frame_stride: int = 4
    planner_sam_overlay_mode: str = "som_grounding"
    num_steps: int = 0
    lam_end_ratio: float = 1.0
    unclamp_mid_write_mask: bool = True
    perm_bg_target_b: float = 0.0
    post_render_critic: bool = True
    post_render_critic_max_retries: int = 1
    post_critic_frame_stride: int = 4
    post_critic_max_timestamps: int = 0
    post_critic_layout: str = "per_timestamp_triplet"
    post_critic_inject_anomalies: bool = True
    save_turn1_output: bool = True
    planner_check_stride: int = 8
    minimal_plan_schema: bool = True
    split_author_and_controls: bool = True
    share_perception_session: bool = True
    handoff_segmentation_notes: bool = True
    save_lossless_mkv: bool = False
    prompts: PromptConfig = field(default_factory=lambda: load_prompts(_read(DEFAULT_CONFIG)["prompts"]))
    config_path: Path = DEFAULT_CONFIG

    codex_model: str = "gpt-6.3-astra"
    codex_effort: str = "medium"
    codex_timeout_s: int = 360
    codex_perception_model: str = ""
    codex_perception_effort: str = "medium"
    codex_critic_model: str = ""
    codex_critic_effort: str = "medium"

    comfy_ports: tuple[int, ...] = (18188, 18189)
    gpus: tuple[int, ...] = (0, 1)
    codex_workers: int = 6
    author_workers: int = 8

    comfy_input: Path | None = field(default_factory=lambda: REPO_ROOT / "work/ComfyUI/input")
    sam3_cache: Path = field(default_factory=lambda: REPO_ROOT / "work/sam3/tracks")
    runs_root: Path = field(default_factory=lambda: REPO_ROOT / "work/runs")


def _read(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != Config.version:
        raise ValueError(f"Expected version {Config.version} in {path}")
    unknown = raw.keys() - {"version", "models", "video", "editing", "codex", "runtime", "prompts"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    return raw


def _validate(settings: dict[str, Any]) -> None:
    # These fields describe the supported architecture. Fail early on incompatible settings.
    fixed = (
        "backbone",
        "fps",
        "spatial_flowedit",
        "discrete_sampler_mode",
        "planner_sam_overlay_mode",
        "post_critic_layout",
        "minimal_plan_schema",
        "split_author_and_controls",
    )
    for name in fixed:
        default = getattr(Config, name)
        if settings.get(name, default) != default:
            raise ValueError(f"{Config.version} requires {name}={default!r}")
    for name in (
        "planner_frame_stride",
        "planner_check_stride",
        "post_critic_frame_stride",
        "codex_workers",
        "author_workers",
        "codex_timeout_s",
    ):
        if settings.get(name, getattr(Config, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("post_critic_max_timestamps", "post_render_critic_max_retries", "num_steps"):
        if settings.get(name, 0) < 0:
            raise ValueError(f"{name} must be nonnegative")
    window = settings.get("window_frames", Config.window_frames)
    context = settings.get("window_context", Config.window_context)
    if context < 1 or window <= 2 * ((context + 16) // 17) * 17:
        raise ValueError("The H3 window must include room for both context segments")


def load_config(path: str | Path | None = None) -> Config:
    """Resolve relative paths against the project, even when invoked outside the checkout."""
    config_path = REPO_ROOT / path if path is not None else DEFAULT_CONFIG
    raw = _read(config_path)
    settings = {}
    options = {item.name for item in fields(Config)} - {
        "version",
        "config_path",
        "prompts",
        "comfy_input",
        "runs_root",
        "sam3_cache",
    }
    for section in ("models", "video", "editing", "codex", "runtime"):
        for key, value in raw.get(section, {}).items():
            name = "codex_" + key if section == "codex" else key
            if name not in options or name in settings:
                raise ValueError(f"Unknown or repeated setting: {section}.{key}")
            default = getattr(Config, name)
            if isinstance(default, Path):
                value = REPO_ROOT / value
            elif isinstance(default, tuple):
                value = tuple(value)
            elif isinstance(default, float) and type(value) is int:
                value = float(value)
            elif type(value) is not type(default):
                raise ValueError(f"Expected {type(default).__name__} for {section}.{key}")
            settings[name] = value

    for prefix in ("codex_", "codex_perception_", "codex_critic_"):
        for suffix in ("model", "effort"):
            if override := os.getenv("VCAP_CODEX_" + suffix.upper()):
                settings[prefix + suffix] = override
    for name in ("codex_workers", "author_workers"):
        if value := os.getenv("VCAP_" + name.upper()):
            settings[name] = int(value)
    for name in ("runs_root", "sam3_cache"):
        if value := os.getenv("VCAP_" + name.upper()):
            settings[name] = Path(value).resolve()
    if folder := os.getenv("VCAP_COMFY_INPUT", "").strip():
        settings["comfy_input"] = None if folder.lower() == "http" else Path(folder).resolve()
    _validate(settings)
    return Config(**settings, prompts=load_prompts(raw["prompts"]), config_path=config_path)
