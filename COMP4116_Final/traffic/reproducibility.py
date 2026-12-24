"""Immutable source/input/result records for report-worthy experiments."""

import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RunRecorder:
    def __init__(self, kind, output, inputs, arguments, notes=None):
        self.output = Path(output).resolve()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory = ROOT / "history" / "runs" / (stamp + "_" + kind)
        source = self.directory / "source"
        files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + [ROOT / "requirements.txt"]
        files += list((ROOT / "traffic").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
        self.input_paths = {Path(path).resolve() for path in inputs}
        files += sorted(self.input_paths)
        hashes = {}
        for path in dict.fromkeys(files):
            try:
                relative = path.relative_to(ROOT)
            except ValueError:
                relative = Path("external_inputs") / (sha256(path)[:12] + "_" + path.name)
            target = source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            hashes[relative.as_posix()] = sha256(target)
        self.manifest = {"run_id": self.directory.name, "kind": kind, "started_at_utc": stamp,
                         "status": "running", "output": str(self.output), "arguments": arguments,
                         "notes": notes or [], "source_and_input_sha256": hashes,
                         "python": sys.version, "python_executable": sys.executable,
                         "platform": platform.platform(),
                         "packages": {name: version(name) for name in ("numpy", "scipy", "networkx", "matplotlib")},
                         "reproduction": "Frozen source and inputs are under source/. Use the recorded arguments with a fresh output directory. Floating-point and warm-start differences can affect iterations; compare metrics at documented convergence/stability tolerances, not byte-for-byte."}
        self._write()

    def _write(self):
        (self.directory / "run_manifest.json").write_text(json.dumps(self.manifest, indent=2, default=str) + "\n", encoding="utf-8")

    def finish(self, status, findings):
        artifacts = {}
        if self.output.is_dir():
            for path in self.output.rglob("*"):
                if not path.is_file() or "cache" in path.relative_to(self.output).parts or path.suffix == ".tmp":
                    continue
                if path.resolve() in self.input_paths:
                    continue  # The exact input bytes are already frozen under source/.
                relative = path.relative_to(self.output)
                destination = self.directory / "artifacts" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                artifacts[relative.as_posix()] = sha256(destination)
        caches = sorted((path.name, sha256(path)) for path in self.output.rglob("*.npz")) if self.output.is_dir() else []
        self.manifest.update(status=status, finished_at_utc=datetime.now(timezone.utc).isoformat(),
                             findings=findings, artifact_sha256=artifacts,
                             cache_file_count=len(caches),
                             cache_inventory_sha256=hashlib.sha256(json.dumps(caches).encode()).hexdigest())
        self._write()
        registry = ROOT / "history" / "experiment_registry.jsonl"
        registry.parent.mkdir(parents=True, exist_ok=True)
        entry = {key: self.manifest[key] for key in ("run_id", "kind", "status", "finished_at_utc", "findings")}
        entry["manifest"] = (self.directory / "run_manifest.json").relative_to(ROOT).as_posix()
        with registry.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, default=str) + "\n")

