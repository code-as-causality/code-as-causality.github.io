"""Run the H3 baseline and edit its exact outputs, or locate supplied predictions."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from benchmarks import REPO_ROOT


def gpu_ids() -> list[str]:
    selected = os.getenv("VCAP_GPUS") or os.getenv("CUDA_VISIBLE_DEVICES")
    if selected is not None:
        return [] if selected.strip() == "-1" else selected.replace(",", " ").split()
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    )
    return result.split()


def physical_gpu(device: str) -> str:
    """Translate a logical index for external scorers that replace CUDA_VISIBLE_DEVICES."""
    if not re.fullmatch(r"cuda:\d+", device):
        raise ValueError(f"Use a device like cuda:0, got {device!r}")
    index = int(device.split(":")[1])
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    devices = [part.strip() for part in visible.split(",") if part.strip()]
    if index >= len(devices) or not re.fullmatch(r"\d+|(?:GPU|MIG)-[a-zA-Z0-9/-]+", devices[index]):
        raise ValueError(f"{device} is unavailable with CUDA_VISIBLE_DEVICES={visible!r}")
    return devices[index]


def _allocate_base_port(count: int) -> int:
    """Probe a contiguous block, keeping all sockets open until the last bind."""
    for _ in range(50):
        with contextlib.ExitStack() as sockets:
            try:
                first = sockets.enter_context(socket.socket())
                first.bind(("127.0.0.1", 0))
                base = first.getsockname()[1]
                if base + count > 65536:
                    continue
                for offset in range(1, count):
                    sock = sockets.enter_context(socket.socket())
                    sock.bind(("127.0.0.1", base + offset))
                return base
            except OSError:
                continue
    raise RuntimeError("No free local port block for the ComfyUI workers")


@dataclass(frozen=True)
class Workers:
    gpus: list[str]
    ports: list[int]
    input_dir: Path | None


@contextlib.contextmanager
def workers():
    """Keep private workers alive for both arms and clean up even on failure."""
    gpus = gpu_ids()
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Select one or more distinct GPUs with CUDA_VISIBLE_DEVICES or VCAP_GPUS")
    if os.getenv("VCAP_REUSE_PORTS") == "1":
        ports = [int(p) for p in os.environ["VCAP_GPU_PORTS"].replace(",", " ").split()]
        if len(ports) != len(gpus) or len(set(ports)) != len(ports):
            raise ValueError("Provide one VCAP_GPU_PORTS entry per GPU")
        yield Workers(gpus, ports, None)
        return

    with tempfile.TemporaryDirectory(prefix="vcap-", dir=os.getenv("SLURM_TMPDIR")) as tmp:
        root = Path(tmp).resolve()
        base = _allocate_base_port(len(gpus))
        inputs = root / "input"
        env = dict(
            os.environ,
            VCAP_BASE_PORT=str(base),
            VCAP_GPUS=" ".join(gpus),
            VCAP_WORKER_ROOT=str(root),
            VCAP_COMFY_INPUT=str(inputs),
        )
        try:
            subprocess.run(["bash", REPO_ROOT / "start_workers.sh"], env=env, check=True)
            yield Workers(gpus, list(range(base, base + len(gpus))), inputs)
        finally:
            pid_file = root / "worker_pids.txt"
            if pid_file.exists():
                for pid in pid_file.read_text().split():
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(int(pid), signal.SIGTERM)


def external_predictions(rows: list[dict], root: Path) -> dict[str, Path]:
    """Accept flat case IDs, native IDs, or the directory produced by a run."""
    root = root.resolve(strict=True)
    found = {}
    for row in rows:
        case = row["case"]
        candidates = [root / f"{case}.mp4"]
        for parent in (root, root / "results"):
            for name in ("video_cap_final.mp4", "minimax_h3_final.mp4"):
                candidates.append(parent / case / name)
        candidates.append(root / "videos" / f"{case}.mp4")
        for field in ("video_id", "global_id"):
            if row.get(field):
                name = f"{row[field]}.mp4"
                candidates.extend([root / name, root / "videos" / name])
        for rel in row.get("external_candidates", []):
            name = rel if rel.lower().endswith(".mp4") else f"{rel}.mp4"
            candidates.extend([root / rel, root / name, root / "videos" / name])
        for candidate in candidates:
            if not candidate.is_relative_to(root) or ".." in candidate.relative_to(root).parts:
                raise ValueError(f"Invalid prediction name for {case}")
            if candidate.is_file() and candidate.stat().st_size:
                found[case] = candidate
                break
        else:
            raise FileNotFoundError(f"No prediction for {case} under {root}")
    return found


def generate(rows, label, generator, args, pool: Workers, baseline: Path | None):
    """Generate one arm. A failed edit must never silently become the baseline."""
    from dataclasses import replace

    from benchmarks.common import minimax_h3 as h3
    from vcap.config import load_config
    from vcap.sam3 import unload_comfy_models

    config = replace(load_config(), comfy_input=pool.input_dir)
    common = dict(
        rows=rows,
        run_label=label,
        ports=pool.ports,
        h3_prompt_mode=args.h3_prompt_mode,
        seed=args.seed,
        steps=args.h3_steps,
        force=True,
        cfg=config,
    )
    try:
        if generator == "minimax_h3":
            return h3.run_minimax_h3_manifest(**common)
        if generator != "vcap":
            raise ValueError(f"Unknown generator {generator}")

        prepared = h3.prepare_i2v_rollouts_for_vcap(**common, baseline_dir=baseline)
        if baseline and args.h3_prompt_mode != "raw":
            for row in prepared:
                if row.get("task_mode", "v2v") == "v2v":
                    movie = baseline / row["case"] / "minimax_h3_final.mp4"
                    info = h3.read_paired_pe(movie, args.h3_prompt_mode)
                    row["h3_stage1_pe"] = info["prompt_enhancement"]
                    if "windows" in info["render"]:
                        row["h3_pe_windows"] = info["render"]["windows"]

        run = REPO_ROOT / "work/runs" / label
        run.mkdir(parents=True, exist_ok=True)
        manifest = run / "manifest_pending.jsonl"
        manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prepared))
        command = [
            sys.executable,
            "-u",
            "-m",
            "vcap.orchestrator",
            "--manifest",
            str(manifest),
            "--run-label",
            label,
            "--seed",
            str(args.seed),
            "--h3-prompt-mode",
            args.h3_prompt_mode,
            "--ports",
            *map(str, pool.ports),
            "--gpus",
            *pool.gpus,
        ]
        if args.discard_render_cache:
            command.append("--discard-render-cache")
        env = dict(
            os.environ,
            PYTHONPATH=str(REPO_ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
            VCAP_COMFY_INPUT=str(pool.input_dir) if pool.input_dir else "http",
            VCAP_RUNS_ROOT=str(run.parent),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENCV_FOR_THREADS_NUM="1",
        )
        subprocess.run(command, env=env, cwd=REPO_ROOT, check=True)
        return {r["case"]: run / "results" / r["case"] / "video_cap_final.mp4" for r in rows}
    finally:
        unload_comfy_models(pool.ports, gpu_ids=pool.gpus)
