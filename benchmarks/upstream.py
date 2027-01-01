"""Pinned, isolated upstream checkouts. Only the evaluator code is cloned here."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks import REPO_ROOT

PINS = json.loads(Path(__file__).with_suffix(".json").read_text())
ROOT = REPO_ROOT / "work/benchmarks/official"


def install_git(path: Path, url: str, commit: str) -> None:
    """Fetch only the requested revision and publish the tree after a successful checkout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        repo = Path(tmp) / "checkout"
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        subprocess.run(["git", "init", "-q", repo], check=True, env=env)
        for args in (
            ("remote", "add", "origin", url),
            ("fetch", "-q", "--depth=1", "origin", commit),
            ("checkout", "-q", "--detach", commit),
        ):
            subprocess.run(["git", "-C", repo, *args], check=True, env=env)
        repo.rename(path)


def checkout(name: str, *, clone: bool = False) -> Path:
    pin = PINS[name]
    path = ROOT / name
    if clone and not path.exists():
        install_git(path, pin["url"], pin["commit"])
    if not (path / ".git").exists():
        raise FileNotFoundError(f"Missing evaluator at {path}. Run bash benchmarks/{name}/setup.sh")
    verify(path, pin["commit"])
    return path


def verify(path: Path, commit: str) -> None:
    """Verify the pinned tree while allowing untracked downloads and reports."""
    head = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Expected {commit} in {path}, found {head}")
    # Scoring depends on tracked prompts, split lists and reference images as well as code.
    changed = subprocess.check_output(
        ["git", "-C", path, "diff", "--name-only", "HEAD", "--"], text=True
    ).splitlines()
    if changed:
        raise ValueError(f"Modified evaluator files in {path}: {', '.join(changed[:5])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clone", action="store_true")
    parser.add_argument("benchmark", nargs="?", choices=["all", *PINS], default="all")
    args = parser.parse_args()
    for key in PINS if args.benchmark == "all" else [args.benchmark]:
        print(checkout(key, clone=args.clone), PINS[key]["commit"])
