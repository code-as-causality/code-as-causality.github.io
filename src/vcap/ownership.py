"""Post-sampling instance ownership writeback and diagnostic mask overlays."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .video_io import write_json

_COLORS = ((230, 185, 40), (55, 220, 110), (80, 100, 250), (215, 80, 200), (45, 205, 245), (225, 160, 130))


def protected_ids(spec: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(spec.get("protect") or []))


def match_generated_owners(
    source_masks: dict[str, np.ndarray],
    names: dict[str, str],
    protected: list[str],
    concepts: list[str],
    archive: Any,
    width: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    shape = next(iter(source_masks.values())).shape
    result = np.zeros(shape, dtype=bool)
    evidence: dict[str, Any] = {}
    for i, concept in enumerate(concepts):
        all_keys = [k for k, v in names.items() if v == concept]
        want = [k for k in all_keys if k in protected]
        # Exclude duplicate/overlapping unselected candidate tracks of an already-protected object
        # (e.g. a partial text track sharing the same concept name as a point-prompted `protect` track)
        # so they cannot steal the 1-to-1 bipartite match from `want`.
        keys = [
            k
            for k in all_keys
            if k in want
            or not any(
                (source_masks[k] & source_masks[w]).sum()
                / max(1, (source_masks[k] | source_masks[w]).sum())
                >= 0.50
                for w in want
            )
        ]
        found = {
            k: np.unpackbits(archive[k], axis=-1, count=width).view(bool)
            for k in archive.files
            if k.startswith(f"{i}_")
        }
        if not found:
            evidence[concept] = {"generated_instances": 0, "assigned": []}
            continue
        score = np.array(
            [
                [(s & m).sum() / max(1, (s | m).sum()) for m in found.values()]
                for s in (source_masks[k] for k in keys)
            ]
        )
        rows, cols = linear_sum_assignment(-score)
        assigned = [list(found)[c] for r, c in zip(rows, cols) if keys[r] in want and score[r, c] > 0]
        for k in assigned:
            result |= found[k]
        evidence[concept] = {"generated_instances": len(found), "assigned": assigned}
    return result, evidence


def repair_conflicts(
    final: np.ndarray,
    draft: np.ndarray,
    writable: np.ndarray,
    source_owner: np.ndarray,
    generated_owner: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not (
        final.shape == draft.shape
        and final.shape[:3] == writable.shape == source_owner.shape == generated_owner.shape
    ):
        raise ValueError("Ownership inputs must share identical timeline and canvas shape")
    output = final.copy()
    conflict = generated_owner & ~source_owner & writable
    for t, m in enumerate(conflict):
        if not m.any():
            continue
        dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        mix = np.clip(1.0 - dist / 3.0, 0.0, 1.0) * writable[t] * (~source_owner[t])
        output[t] = np.rint(final[t] + (draft[t].astype(np.float32) - final[t]) * mix[..., None]).astype(
            np.uint8
        )
    return output, conflict


def export_overlay(
    source_mp4: Path, dest_mp4: Path, packed_masks: dict[str, np.ndarray], *, writable: bool = False
) -> None:
    cap = cv2.VideoCapture(str(source_mp4))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    fps_s = f"{fps:.4f}".rstrip("0").rstrip(".") or "24"
    try:
        with tempfile.TemporaryDirectory(dir=dest_mp4.parent) as tmp:
            out = Path(tmp) / dest_mp4.name
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                fps_s,
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
                t = 0
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        for i, (name, packed) in enumerate(packed_masks.items()):
                            if len(packed) == 0:
                                continue
                            t_idx = min(t, len(packed) - 1)
                            mask = np.unpackbits(packed[t_idx], axis=-1, count=width)
                            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if not contours:
                                continue
                            color = (50, 60, 245) if writable else _COLORS[i % len(_COLORS)]
                            if writable:
                                tinted = cv2.addWeighted(frame, 0.6, np.full_like(frame, color), 0.4, 0)
                                cv2.copyTo(tinted, mask, frame)
                            cv2.drawContours(frame, contours, -1, color, 2)
                            if not writable:
                                x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
                                cv2.putText(
                                    frame,
                                    name,
                                    (x, max(14, y)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    (20, 20, 20),
                                    3,
                                    cv2.LINE_AA,
                                )
                                cv2.putText(
                                    frame,
                                    name,
                                    (x, max(14, y)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    color,
                                    1,
                                    cv2.LINE_AA,
                                )
                        enc.stdin.write(frame.tobytes())
                        t += 1
                finally:
                    enc.stdin.close()
                if enc.wait() or t == 0:
                    raise RuntimeError(f"Failed encoding {out.name} (frames={t})")
            out.replace(dest_mp4)
    finally:
        cap.release()


def reconcile(
    final: np.ndarray,
    draft: np.ndarray,
    writable: np.ndarray,
    masks: dict[str, np.ndarray],
    names: dict[str, str],
    spec: dict[str, Any],
    archive_path: Path,
    res_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    keys = protected_ids(spec)
    if not keys:
        return final, {"source_tracks": [], "frames_with_conflict": 0, "conflict_pixels": 0}
    concepts = list(dict.fromkeys(names[k] for k in keys))
    source_owner = np.logical_or.reduce([masks[k] for k in keys])
    with np.load(archive_path, allow_pickle=False) as archive:
        generated, assignments = match_generated_owners(
            masks, names, keys, concepts, archive, final.shape[2]
        )
    output, conflict = repair_conflicts(final, draft, writable, source_owner, generated)
    counts = conflict.sum(axis=(1, 2))
    record = {
        "source_tracks": keys,
        "generated_tracks": assignments,
        "frames_with_conflict": int(np.count_nonzero(counts)),
        "conflict_pixels": int(counts.sum()),
        "peak_frame": int(counts.argmax()),
        "peak_area": int(counts.max()),
        "source_owner_pixels_modified_by_repair": int(
            np.count_nonzero(np.any(final != output, axis=-1) & source_owner)
        ),
    }
    write_json(res_dir / "ownership.json", record)
    if (res_dir / "raw_sampler.mp4").is_file():
        export_overlay(
            res_dir / "raw_sampler.mp4",
            res_dir / "generated_foreground.mp4",
            {"generated foreground": np.packbits(generated, axis=-1)},
        )
        export_overlay(
            res_dir / "raw_sampler.mp4",
            res_dir / "ownership_correction.mp4",
            {"repair": np.packbits(conflict, axis=-1)},
            writable=True,
        )
    return output, record
