"""Validate and run edit_video(frames, masks) in a temporary subprocess."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from .video_io import temp_dir

# Limit concurrent draft and mask computation separately from model requests.
_SANDBOX_WORKERS = max(
    1, int(os.environ.get("VCAP_SANDBOX_WORKERS", os.environ.get("VCAP_CPU_WORKERS", "2")))
)
CPU_HEAVY_SEM = threading.BoundedSemaphore(_SANDBOX_WORKERS)
_SANDBOX_SEM = CPU_HEAVY_SEM
DEFAULT_SANDBOX_TIMEOUT_S = max(60, int(os.environ.get("VCAP_SANDBOX_TIMEOUT_S", "600")))

_ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "cmath",
        "random",
        "statistics",
        "fractions",
        "decimal",
        "numbers",
        "numpy",
        "cv2",
        "scipy",
        "PIL",
        "skimage",
        "pymunk",
        "warnings",
        "collections",
        "functools",
        "itertools",
        "operator",
        "heapq",
        "bisect",
        "typing",
        "dataclasses",
        "copy",
        "enum",
        "abc",
        "re",
        "time",
    }
)
_FORBIDDEN_CALLS = frozenset({"__import__", "open", "eval", "exec", "compile", "input", "breakpoint"})
_FORBIDDEN_ATTRS = frozenset(
    {
        "VideoCapture",
        "VideoWriter",
        "imread",
        "imreadmulti",
        "imwrite",
        "FileStorage",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "tb_frame",
        "f_globals",
        "f_builtins",
        "gi_frame",
        "cr_frame",
    }
)

_RUNNER_CODE = """
import inspect, json, math, sys
from collections.abc import Mapping
from pathlib import Path
import cv2
import numpy as np
from vcap.bg_borrow import borrow_background_with_provenance
from vcap.kinematics import extract_track_kinematics

edit_py, in_npy, out_npy, mask_npy = sys.argv[1:5]
meta_json = sys.argv[5] if len(sys.argv) > 5 else None
src = np.load(in_npy, allow_pickle=False)
sam_npz = Path(in_npy).with_name("sam_tracks.npz")
sam_tracks = {}
if sam_npz.is_file():
    with np.load(sam_npz, allow_pickle=False) as packed:
        for k in packed.files:
            m = np.unpackbits(packed[k], axis=-1, count=src.shape[2]).view(bool)
            m.setflags(write=False)
            sam_tracks[k] = m

names_json = Path(in_npy).with_name("sam_names.json")
if names_json.is_file():
    sam_names = {str(k): str(v) for k, v in json.loads(names_json.read_text(encoding="utf-8")).items()}
else:
    sam_names = {k: k for k in sam_tracks}

class _LazyKinematics(Mapping):
    def __init__(self, tracks, frames):
        self._tracks = tracks
        self._frames = frames
        self._data = None

    def _load(self):
        if self._data is None:
            data = extract_track_kinematics(self._tracks, frames=self._frames)
            for _trk in data.values():
                for _arr in _trk.values():
                    if isinstance(_arr, np.ndarray):
                        _arr.setflags(write=False)
            self._data = data
        return self._data

    def __getitem__(self, key):
        return self._load()[key]

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())

    def __bool__(self):
        return bool(self._tracks)

    def __repr__(self):
        return repr(self._load())

class _SamMasks(Mapping):
    def __init__(self, tracks, names, kin, shape_thw, ref_image=None, ref_frames=None):
        self._tracks = tracks
        self._names = names
        self._kin = kin
        self._shape = tuple(shape_thw)
        self._ref_image = ref_image
        self._ref_frames = ref_frames

    def __getitem__(self, key):
        return self._tracks[key]

    def __iter__(self):
        return iter(self._tracks)

    def __len__(self):
        return len(self._tracks)

    def __bool__(self):
        return bool(self._tracks)

    def __repr__(self):
        pairs = ", ".join(f"{k}: {self._names.get(k, k)!r}" for k in self._tracks)
        return f"SamMasks({{{pairs}}})"

    @property
    def names(self):
        return dict(self._names)

    @property
    def ids(self):
        return list(self._tracks.keys())

    def union(self, *keys):
        if len(keys) == 1 and isinstance(keys[0], (list, tuple, set)):
            key_list = list(keys[0])
        else:
            key_list = list(keys)
        if not key_list:
            return np.zeros(self._shape, dtype=bool)
        return np.logical_or.reduce([self._tracks[k] for k in key_list])

    def by_name(self, query):
        q = str(query).strip().lower()
        exact = [k for k in self._tracks if self._names.get(k, "").strip().lower() == q]
        matches = exact or [k for k in self._tracks if q and q in self._names.get(k, "").strip().lower()]
        return self.union(matches)

    def bbox(self, key):
        return self._kin[key]["bbox"]

    def center(self, key):
        k = self._kin[key]
        out = np.stack([k["cx"], k["cy"]], axis=-1).astype(np.float32)
        out.setflags(write=False)
        return out

    def best_frame(self, key):
        return int(self._kin[key]["best_sprite_frame"])

    def kinematics(self, key):
        return self._kin[key]

    @property
    def ref_image(self):
        return self._ref_image

    @property
    def ref_frames(self):
        return self._ref_frames

_ref_img_p = Path("ref_image.npy")
if not _ref_img_p.is_file():
    _ref_img_p = Path(edit_py).parent / "ref_image.npy"
_ref_image = np.load(_ref_img_p, allow_pickle=False) if _ref_img_p.is_file() else None
if _ref_image is not None:
    _ref_image.setflags(write=False)

_ref_fr_p = Path("ref_frames.npy")
if not _ref_fr_p.is_file():
    _ref_fr_p = Path(edit_py).parent / "ref_frames.npy"
_ref_frames = np.load(_ref_fr_p, allow_pickle=False) if _ref_fr_p.is_file() else None
if _ref_frames is not None:
    _ref_frames.setflags(write=False)

sam_kinematics = _LazyKinematics(sam_tracks, src)
masks_obj = _SamMasks(sam_tracks, sam_names, sam_kinematics, src.shape[:3], ref_image=_ref_image, ref_frames=_ref_frames)

_real_temporal = np.zeros(src.shape[:3], dtype=bool)
_borrowed_hole = np.zeros(src.shape[:3], dtype=bool)
_borrowed_filled_rgb = src.copy()

def _tracked_borrow_background(frames, hole_mask, occluder_mask=None, *, dilate_px=7):
    hm = np.asarray(hole_mask, dtype=bool)
    filled, prov = borrow_background_with_provenance(
        frames, hm, occluder_mask=occluder_mask, dilate_px=dilate_px
    )
    if hm.shape == _borrowed_hole.shape:
        if hm.any():
            _borrowed_hole[hm] = True
            _borrowed_filled_rgb[hm] = filled[hm]
        if prov.any():
            _real_temporal[prov] = True
    return filled

ns = {
    "np": np,
    "cv2": cv2,
    "math": math,
    "sam_tracks": sam_tracks,
    "sam_kinematics": sam_kinematics,
    "borrow_background": _tracked_borrow_background,
}
exec(compile(Path(edit_py).read_text(encoding="utf-8"), edit_py, "exec"), ns)
if "edit_video" not in ns or not callable(ns["edit_video"]):
    raise RuntimeError("edit_video(frames, masks) function not defined")
_fn = ns["edit_video"]
_params = list(inspect.signature(_fn).parameters.values())
_pos_count = sum(1 for p in _params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
_has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in _params)
if _has_varpos or _pos_count >= 2:
    res = _fn(src.copy(), masks_obj)
else:
    res = _fn(src.copy())

if isinstance(res, tuple):
    if len(res) != 2:
        raise RuntimeError("edit_video must return draft or (draft, write_mask)")
    out, write_mask = res
    out = np.asarray(out)
    if out.shape != src.shape:
        raise RuntimeError(f"draft shape {out.shape} must match input {src.shape}")
    if out.dtype != np.uint8:
        if np.issubdtype(out.dtype, np.floating) and not np.all(np.isfinite(out)):
            raise ValueError("draft contains NaN or Inf values")
        out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    write_mask = np.asarray(write_mask)
    if write_mask.shape != src.shape[:3]:
        raise RuntimeError(f"write_mask shape {write_mask.shape} must match {src.shape[:3]}")
    if write_mask.dtype == np.bool_:
        active_mask = write_mask
    elif np.issubdtype(write_mask.dtype, np.floating) or np.issubdtype(write_mask.dtype, np.integer):
        if np.issubdtype(write_mask.dtype, np.floating) and not np.all(np.isfinite(write_mask)):
            raise ValueError("write_mask contains NaN or Inf values")
        write_mask = np.clip(write_mask.astype(np.float32), 0.0, 1.0)
        active_mask = write_mask > 0.0
    else:
        raise RuntimeError(f"write_mask must be bool or numeric [0, 1], got {write_mask.dtype}")
    raw_changed = np.any(out != src, axis=-1)
    undeclared = raw_changed & (~active_mask)
    changed = active_mask & raw_changed if not undeclared.any() else raw_changed
    diff_borrow = np.max(np.abs(out.astype(np.int16) - _borrowed_filled_rgb.astype(np.int16)), axis=-1)
    diff_src = np.max(np.abs(out.astype(np.int16) - src.astype(np.int16)), axis=-1)
    purely_borrowed = changed & _borrowed_hole & (diff_borrow <= 3)
    painted = changed & (~purely_borrowed)
    strong_fg_cnt = (
        int((painted & (~_borrowed_hole) & (diff_src > 15)).sum())
        + int((painted & _borrowed_hole & (diff_borrow > 15)).sum())
    )
    has_foreground_paint = strong_fg_cnt >= max(64, int(0.05 * max(1, int(changed.sum()))))
    is_pure_removal = bool(_borrowed_hole.any()) and (not has_foreground_paint)
    if undeclared.any():
        wm_f = write_mask.astype(np.float32)
        auto_fill = np.where(
            purely_borrowed & has_foreground_paint,
            np.float32(0.40),
            np.float32(1.0),
        )
        write_mask = np.where(undeclared, auto_fill, wm_f).astype(np.float32)
    if has_foreground_paint and purely_borrowed.any():
        write_mask = np.where(
            purely_borrowed,
            np.minimum(write_mask.astype(np.float32), np.float32(0.40)),
            write_mask.astype(np.float32),
        )
else:
    out = np.asarray(res)
    if out.shape != src.shape:
        raise RuntimeError(f"draft shape {out.shape} must match input {src.shape}")
    if out.dtype != np.uint8:
        if np.issubdtype(out.dtype, np.floating) and not np.all(np.isfinite(out)):
            raise ValueError("draft contains NaN or Inf values")
        out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    changed = np.any(out != src, axis=-1)
    close_ker = np.ones((3, 3), dtype=np.uint8)
    for t in range(changed.shape[0]):
        if changed[t].any():
            changed[t] = cv2.morphologyEx(changed[t].astype(np.uint8), cv2.MORPH_CLOSE, close_ker).astype(bool)
    diff_borrow = np.max(np.abs(out.astype(np.int16) - _borrowed_filled_rgb.astype(np.int16)), axis=-1)
    diff_src = np.max(np.abs(out.astype(np.int16) - src.astype(np.int16)), axis=-1)
    purely_borrowed = changed & _borrowed_hole & (diff_borrow <= 3)
    painted = changed & (~purely_borrowed)
    strong_outside_hole = painted & (~_borrowed_hole) & (diff_src > 15)
    strong_inside_hole = painted & _borrowed_hole & (diff_borrow > 15)
    strong_fg_cnt = int(strong_outside_hole.sum()) + int(strong_inside_hole.sum())
    has_foreground_paint = strong_fg_cnt >= max(64, int(0.05 * max(1, int(changed.sum()))))
    is_pure_removal = bool(_borrowed_hole.any()) and (not has_foreground_paint)
    if has_foreground_paint and purely_borrowed.any():
        write_mask = np.where(painted, 1.0, np.where(purely_borrowed, 0.40, 0.0)).astype(np.float32)
    else:
        write_mask = changed.astype(np.float32)

np.save(out_npy, out)
np.save(mask_npy, write_mask)
if Path("capture_perm_bg").is_file():
    _perm_surviving = (
        _borrowed_hole
        & (~_real_temporal)
        & (np.max(np.abs(out.astype(np.int16) - _borrowed_filled_rgb.astype(np.int16)), axis=-1) <= 3)
    )
    np.save("perm_bg.npy", _perm_surviving.astype(bool))
if meta_json:
    Path(meta_json).write_text(json.dumps({"pure_removal": bool(is_pure_removal)}), encoding="utf-8")
""".strip()


def validate_sandbox_ast(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS or alias.name.startswith(("skimage.io", "scipy.io")):
                    raise RuntimeError(f"Disallowed import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if (
                node.level != 0
                or root not in _ALLOWED_IMPORTS
                or mod.startswith(("skimage.io", "scipy.io"))
            ):
                raise RuntimeError(f"Disallowed import `{mod}`")
            if root in ("skimage", "scipy") and any(a.name == "io" for a in node.names):
                raise RuntimeError(f"Disallowed submodule `{root}.io`")
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            raise RuntimeError(f"Disallowed attribute `.{node.attr}`")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FORBIDDEN_CALLS
        ):
            raise RuntimeError(f"Disallowed builtin call `{node.func.id}(...)`")


def run_edit_code(
    code: str,
    src_rgb: np.ndarray,
    *,
    sam_tracks: dict[str, np.ndarray],
    sam_names: dict[str, str] | None = None,
    timeout_s: int = DEFAULT_SANDBOX_TIMEOUT_S,
    perm_bg_out: Path | None = None,
    meta_out: Path | None = None,
    ref_image: np.ndarray | None = None,
    ref_frames: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    validate_sandbox_ast(code)
    with tempfile.TemporaryDirectory(prefix="vcap_sbx_", dir=temp_dir()) as td:
        tdp = Path(td)
        out_dir = tdp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        (tdp / "edit.py").write_text(code, encoding="utf-8")
        (tdp / "runner.py").write_text(_RUNNER_CODE, encoding="utf-8")
        np.save(tdp / "in.npy", src_rgb)
        if ref_image is not None:
            np.save(tdp / "ref_image.npy", np.asarray(ref_image, dtype=np.uint8))
        if ref_frames is not None:
            np.save(tdp / "ref_frames.npy", np.asarray(ref_frames, dtype=np.uint8))
        packed = {}
        for k, mask in sam_tracks.items():
            if mask.shape != src_rgb.shape[:3]:
                raise ValueError(f"SAM track {k} shape {mask.shape} != {src_rgb.shape[:3]}")
            packed[k] = np.packbits(mask, axis=-1)
        np.savez(tdp / "sam_tracks.npz", **packed)
        names_payload = {str(k): str(v) for k, v in (sam_names or {k: k for k in sam_tracks}).items()}
        (tdp / "sam_names.json").write_text(json.dumps(names_payload), encoding="utf-8")
        if perm_bg_out is not None:
            (out_dir / "capture_perm_bg").touch()
        out_npy = out_dir / "out.npy"
        mask_npy = out_dir / "mask.npy"
        meta_file = (out_dir / "meta.json") if meta_out is not None else None
        src_root = str(Path(__file__).resolve().parents[1])
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": src_root,
            "HOME": str(out_dir),
            "TMPDIR": str(out_dir),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        if "LD_LIBRARY_PATH" in os.environ:
            clean_env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        cmd = [
            sys.executable,
            str(tdp / "runner.py"),
            str(tdp / "edit.py"),
            str(tdp / "in.npy"),
            str(out_npy),
            str(mask_npy),
        ]
        if meta_file is not None:
            cmd.append(str(meta_file))
        with _SANDBOX_SEM:
            res = subprocess.run(
                cmd,
                cwd=str(out_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        if res.returncode != 0 or not out_npy.exists() or not mask_npy.exists():
            raise RuntimeError(f"Sandbox error:\n{res.stderr[-1400:]}")
        if meta_file is not None and meta_out is not None and meta_file.exists():
            meta_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(meta_file, meta_out)
        if perm_bg_out is not None and (out_dir / "perm_bg.npy").exists():
            perm_bg_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out_dir / "perm_bg.npy", perm_bg_out)
        return np.load(out_npy), np.load(mask_npy)
