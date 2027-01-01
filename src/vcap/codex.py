"""Minimal, self-contained Codex CLI runner and JSON extractor."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from .video_io import temp_dir


def find_codex_binary() -> str:
    for env_key in ("VCAP_CODEX_BIN", "CODEX_BIN"):
        val = os.environ.get(env_key)
        if val and os.path.isfile(val) and os.access(val, os.X_OK):
            return val
    found = shutil.which("codex")
    if found:
        return found
    for base, pattern in (
        (Path("/opt/nvm/versions/node"), "*/bin/codex"),
        (Path.home() / ".nvm/versions/node", "*/bin/codex"),
        (Path.home() / ".vscode-server/extensions", "openai.chatgpt-*/bin/*/codex"),
    ):
        if base.exists():
            for p in sorted(base.glob(pattern), reverse=True):
                if p.is_file() and os.access(p, os.X_OK):
                    return str(p)
    raise FileNotFoundError("Could not locate `codex` CLI binary. Set CODEX_BIN=/path/to/codex.")


def _codex_env(codex_bin: str) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = str(Path(codex_bin).parent)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return env


@lru_cache
def _codex_flags(codex_bin: str, resume: bool) -> tuple[str, ...]:
    """Keep the planner text-only apart from the supplied frames."""
    flags: list[str] = []
    command = [codex_bin, "exec"]
    if resume:
        command.append("resume")
    try:
        help_out = subprocess.check_output(
            [*command, "--help"], text=True, stderr=subprocess.STDOUT, timeout=10, env=_codex_env(codex_bin)
        )
    except (OSError, subprocess.SubprocessError):
        help_out = ""
    if "--ignore-user-config" in help_out:
        flags.append("--ignore-user-config")
        user_toml = Path.home() / ".codex/config.toml"
        if user_toml.is_file():
            m = re.search(
                r'^\s*service_tier\s*=\s*"([^"]+)"', user_toml.read_text(encoding="utf-8"), flags=re.M
            )
            if m:
                flags.extend(["-c", f'service_tier="{m.group(1).strip()}"'])
    if "--ignore-rules" in help_out:
        flags.append("--ignore-rules")
    if not resume and "--no-subagents" in help_out:
        flags.append("--no-subagents")
    flags.extend(["-c", 'web_search="disabled"'])
    if "--disable" in help_out:
        for feat in (
            "shell_tool",
            "unified_exec",
            "view_image",
            "apps",
            "plugins",
            "remote_plugin",
            "browser_use",
            "computer_use",
            "image_generation",
            "sleep_tool",
            "goals",
        ):
            flags.extend(["--disable", feat])
    return tuple(flags)


def extract_session_id(jsonl_stdout: str) -> str | None:
    """Extract thread_id / session_id from `codex exec --json` JSONL stdout."""
    for line in (jsonl_stdout or "").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        for key in ("thread_id", "session_id"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        thread = obj.get("thread")
        if isinstance(thread, dict):
            tid = thread.get("id")
            if isinstance(tid, str) and tid.strip():
                return tid.strip()
    return None


def _extract_last_message_from_jsonl(jsonl_stdout: str) -> str:
    """Fallback parser extracting the last assistant message text from `codex exec --json` output."""
    last = ""
    for line in (jsonl_stdout or "").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        item = obj.get("item")
        if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
            txt = item.get("text")
            if isinstance(txt, str) and txt.strip():
                last = txt.strip()
            content = item.get("content")
            if isinstance(content, list):
                parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                ]
                joined = "\n".join(x for x in parts if x.strip()).strip()
                if joined:
                    last = joined
        elif isinstance(obj.get("message"), str) and obj["message"].strip():
            last = obj["message"].strip()
    return last


def extract_first_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(
        r"<(?:think|thought|analysis)>.*?</(?:think|thought|analysis)>", "", raw_text, flags=re.S | re.I
    )
    for pat in (r"```json\s*(\{.*?\})\s*```", r"```\s*(\{.*?\})\s*```"):
        m = re.search(pat, cleaned, flags=re.S | re.I)
        if m:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
    head = cleaned.split("```python")[0]
    s, e = head.find("{"), head.rfind("}")
    if s >= 0 and e > s:
        obj = json.loads(head[s : e + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from Codex response: {raw_text[:280]}")


def run_codex_once(
    prompt: str,
    images: Sequence[Path] = (),
    *,
    model: str = "gpt-6.3-astra",
    effort: str = "medium",
    timeout_s: int = 240,
    persist_session: bool = False,
    session_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    codex_bin = find_codex_binary()
    t0 = time.monotonic()
    use_json = bool(persist_session or session_id)
    with tempfile.TemporaryDirectory(prefix="vcap_codex_", dir=temp_dir()) as tmpdir:
        wd = Path(tmpdir)
        out_msg = wd / "last_message.txt"
        cmd = [codex_bin, "exec"]
        if session_id:
            cmd.append("resume")
        cmd.extend(["--json" if use_json else "--ephemeral", "--skip-git-repo-check"])
        if not session_id:
            cmd.extend(["--sandbox", "read-only"])
        cmd.extend(_codex_flags(codex_bin, resume=bool(session_id)))
        cmd.extend(
            [
                "-c",
                f'model_reasoning_effort="{effort}"',
                "--output-last-message",
                str(out_msg),
                "-m",
                model,
            ]
        )
        for idx, img in enumerate(images):
            dst = wd / f"img_{idx:03d}{img.suffix}"
            dst.write_bytes(img.read_bytes())
            cmd.extend(["--image", str(dst)])

        tail = [session_id, "-"] if session_id else ["-"]
        res = subprocess.run(
            cmd + tail,
            input=prompt,
            text=True,
            cwd=str(wd),
            env=_codex_env(codex_bin),
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
        raw_text = out_msg.read_text(encoding="utf-8").strip() if out_msg.exists() else ""
        if not raw_text and use_json:
            raw_text = _extract_last_message_from_jsonl(res.stdout)
        if not raw_text:
            raw_text = (res.stdout or "").strip()
        if res.returncode != 0 or not raw_text:
            raise RuntimeError(
                f"codex exec failed (rc={res.returncode}): stdout={res.stdout[-300:]} | stderr={res.stderr[-300:]}"
            )
        meta: dict[str, Any] = {
            "model": model,
            "effort": effort,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        if use_json:
            meta["session_id"] = extract_session_id(res.stdout) or session_id
        return raw_text, meta


def ask_json(
    prompt: str,
    images: Sequence[Path],
    validate: Callable[[dict[str, Any]], Any],
    *,
    model: str = "gpt-6.3-astra",
    effort: str = "medium",
    timeout_s: int = 240,
    retries: int = 3,
    persist_session: bool = False,
    session_id: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    error = ""
    cur_sid = session_id
    for attempt in range(retries):
        reusing_prior_turn = (attempt > 0) and (cur_sid is not None)
        turn_prompt = (
            f"Correct your previous JSON response. Validation error: {error}"
            if reusing_prior_turn
            else (prompt + (f"\nCorrect the response. Validation error: {error}" if error else ""))
        )
        turn_images = () if reusing_prior_turn else images
        raw, meta = run_codex_once(
            turn_prompt,
            images=turn_images,
            model=model,
            effort=effort,
            timeout_s=timeout_s,
            persist_session=persist_session if not cur_sid else False,
            session_id=cur_sid,
        )
        cur_sid = meta.get("session_id") or cur_sid
        try:
            return validate(extract_first_json_dict(raw)), meta
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)
    raise ValueError(f"Correct the response. Validation error: {error}")
