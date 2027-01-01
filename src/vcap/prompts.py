"""Render and fingerprint the v20.49 planner prompts stored in config.yaml."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")

STAGE_PLACEHOLDERS = {
    "queries": ["instruction", "max_concepts"],
    "sam3_refinement": ["instruction", "names_json", "zoom_clause"],
    "plan_and_author": [
        "frame_shape",
        "height",
        "instruction",
        "last_frame",
        "names_json",
        "num_frames",
        "required_keys",
        "segmentation_notes_block",
        "width",
    ],
    "code_fix": ["code", "error", "frame_shape", "instruction", "names_json"],
    "render_controls": [
        "edit_mode",
        "fix_json",
        "flicker_block",
        "frame0_warn",
        "instruction",
        "ok_json",
        "sampler_rubric",
        "view_desc",
    ],
    "visual_revise_fix": ["code", "error", "frame_shape", "instruction", "names_json"],
    "post_render_critic": [
        "caption",
        "code",
        "edit_mode",
        "instruction",
        "names_json",
        "perm_bg_pct",
        "perm_bg_redraw",
        "redraw_strength",
        "sampler_rubric",
        "source_retention",
        "src_caption",
        "view_desc",
    ],
    "sampler_rubric": [],
}


def render_prompt(template: str, variables: Mapping[str, Any], *, stage: str = "") -> str:
    """Render ``{{var}}`` placeholders safely without touching single-brace JSON examples."""

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            ctx = f" in prompts.{stage}" if stage else ""
            raise ValueError(f"Unknown placeholder '{{{{{name}}}}}'{ctx}; available: {sorted(variables)}")
        return str(variables[name])

    return _PLACEHOLDER_RE.sub(_replace, template)


@dataclass(frozen=True)
class PromptConfig:
    queries: str
    sam3_refinement: str
    plan_and_author: str
    code_fix: str
    render_controls: str
    visual_revise_fix: str
    post_render_critic: str
    sampler_rubric: str

    def stage_uses(self, stage: str, var_name: str) -> bool:
        return var_name in _PLACEHOLDER_RE.findall(getattr(self, stage))

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def sha256(self, stage: str | None = None) -> str:
        text = (
            getattr(self, stage).strip()
            if stage
            else json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        )
        return hashlib.sha256(text.encode()).hexdigest()


def load_prompts(raw: Mapping[str, str]) -> PromptConfig:
    """Check the full set of stage templates before requesting model output."""
    if set(raw) != STAGE_PLACEHOLDERS.keys():
        raise ValueError(
            f"Missing or unknown prompt stages: {sorted(set(raw) ^ STAGE_PLACEHOLDERS.keys())}"
        )
    for stage, text in raw.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing text for prompts.{stage}")
        unknown = set(_PLACEHOLDER_RE.findall(text)).difference(STAGE_PLACEHOLDERS[stage])
        if unknown:
            raise ValueError(f"Unknown placeholders in prompts.{stage}: {sorted(unknown)}")
    return PromptConfig(**raw)
