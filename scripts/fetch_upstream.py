"""Fetch source code only, record exact commit, and preserve upstream unchanged."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from _bootstrap import ROOT
from zsconesep.io import write_json


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", choices=["ConeSep", "ZS-CIR", "LAVIS"], required=True)
    p.add_argument("--commit", help="Exact 40-character upstream commit for replay")
    args = p.parse_args()
    audit = json.loads((ROOT / "docs/upstream_lock.json").read_text())
    item = audit[args.name]
    pin = args.commit or item.get("commit")
    if pin and (len(pin) != 40 or any(c not in '0123456789abcdef' for c in pin)):
        p.error("Commit must be a full lowercase Git SHA")
    destination = ROOT / "third_party" / args.name
    if destination.exists():
        actual = git("rev-parse", "HEAD", cwd=destination)
        if pin and actual != pin:
            raise SystemExit(f"Existing checkout at {actual}, expected {pin}; no files changed")
        if git("status", "--porcelain", cwd=destination):
            raise SystemExit("Upstream checkout has local changes; preserve and inspect them")
    else:
        # Fetch to temporary directory so interrupted clones do not poison destination.
        with tempfile.TemporaryDirectory(dir=ROOT / "third_party") as tmp:
            git("init", tmp)
            git("remote", "add", "origin", item["url"], cwd=tmp)
            git("fetch", "--depth", "1", "origin", pin or "HEAD", cwd=tmp)
            git("checkout", "--detach", "FETCH_HEAD", cwd=tmp)
            Path(tmp).rename(destination)
        actual = git("rev-parse", "HEAD", cwd=destination)
    report_path = ROOT / "results/upstream_lock.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report[args.name] = {"url": item["url"], "commit": actual,
                         "license_files": [str(p.relative_to(destination)) for p in destination.rglob("LICENSE*")]}
    if args.name == "ConeSep":
        from zsconesep.data import sha256
        snapshot = ROOT / "docs/upstream_snapshots/ConeSep.py.txt"
        core = destination / "lavis/models/blip2_models/ConeSep.py"
        report[args.name]["core_sha256"] = sha256(core)
        report[args.name]["browser_snapshot_identical"] = core.read_text() == snapshot.read_text()
    write_json(report_path, report)
    print(json.dumps(report[args.name], indent=2))


if __name__ == "__main__":
    main()
