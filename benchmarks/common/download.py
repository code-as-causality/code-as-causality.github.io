"""Install small datasets and evaluator assets without exposing partial downloads."""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile


def download(url: str, dest: Path, *, sha256: str | None = None, member: str | None = None) -> bool:
    """Download a file or a single named ZIP member. Return whether the cache changed."""

    def valid(file: Path) -> bool:
        if not file.is_file() or not file.stat().st_size:
            return False
        if sha256 is None:
            return True
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == sha256

    if valid(dest):
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        payload = Path(folder) / "payload"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--connect-timeout",
                "20",
                "--max-time",
                "900",
                url,
                "-o",
                payload,
            ],
            check=True,
        )
        if member:
            with ZipFile(payload) as archive, archive.open(member) as src:
                payload = Path(folder) / "member"
                with payload.open("wb") as output:
                    shutil.copyfileobj(src, output)
        if not valid(payload):
            raise ValueError(f"Empty file or SHA-256 mismatch for {url}")
        payload.replace(dest)
    return True
