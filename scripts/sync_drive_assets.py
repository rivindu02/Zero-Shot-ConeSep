"""Inventory public Drive assets and copy metadata before explicit large transfers.

Never downloads the Drive project checkout over the maintained server project.
Raw Colab provenance remains unchanged under incoming-drive/.
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path, PurePosixPath
import re
import time
from _bootstrap import ROOT
from zsconesep.data import sha256
from zsconesep.io import write_json

FOLDER_TYPE = "application/vnd.google-apps.folder"
BASE_URL = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/"
WEIGHTS = {BASE_URL + name for name in ("blip2_pretrained.pth", "eva_vit_g.pth")}


def inventory(folder_id):
    import requests
    parser = importlib.import_module("gdown.download_folder")._parse_embedded_folder_view
    session = requests.Session()
    session.trust_env = False  # Public sharing only; do not use netrc credentials.
    queue, visited, files = [(folder_id, PurePosixPath("."))], set(), []
    while queue:
        identifier, relative = queue.pop()
        if identifier in visited:
            continue
        visited.add(identifier)
        if len(visited) > 80:
            raise ValueError("Unexpectedly large folder tree; inspect rather than traversing extracted images or source checkouts")
        name, children = parser(sess=session, folder_id=identifier, verify=True, timeout=30)
        print("Inspecting public folder:", relative, flush=True)
        for child_id, child_name, kind in children:
            if child_name in {".", ".."} or "/" in child_name or "\\" in child_name:
                raise ValueError(f"Unsafe Drive entry name: {child_name}")
            path = relative / child_name
            parts = path.parts
            if not parts or parts[0] not in {"cache", "datasets", "manifests", "environment_audit"}:
                continue
            if parts[0] == "datasets" and len(parts) > 1 and parts[1] != "laion":
                continue
            if any(p.startswith(".") for p in parts):
                continue
            if kind == FOLDER_TYPE:
                queue.append((child_id, path))
            elif child_name.endswith(".json") or child_name in {"laion_cir_combined.tar.gz", "blip2_pretrained.pth", "eva_vit_g.pth"}:
                files.append({"id": child_id, "path": str(path), "url": f"https://drive.google.com/file/d/{child_id}/view"})
    return files


def download(entry, root, records, records_path, expected=None):
    import gdown
    relative = entry["path"]
    output = root / "incoming-drive" / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = records.get(relative)
    if output.exists():
        if previous is None or sha256(output) != previous["sha256"]:
            raise ValueError(f"Unverified or changed existing transfer: {output}")
        if expected and (output.stat().st_size != expected["size_bytes"] or previous["sha256"] != expected["sha256"]):
            raise ValueError(f"Cached transfer differs from Colab asset provenance: {relative}")
        print("Verified transfer reused:", relative, flush=True)
        return output
    partial = output.with_name(output.name + ".partial")
    print("Downloading:", relative, flush=True)
    result = gdown.download(id=entry["id"], output=str(partial), use_cookies=False,
                            resume=True, retries=2, timeout=30, quiet=False)
    if result is None:
        raise RuntimeError(f"Drive download did not complete: {relative}")
    checksum = sha256(partial)
    size = partial.stat().st_size
    if expected and (size != expected["size_bytes"] or checksum != expected["sha256"]):
        raise ValueError(f"Downloaded checkpoint differs from saved Colab size/SHA256: {relative}")
    partial.replace(output)
    records[relative] = {**entry, "sha256": checksum, "size_bytes": size, "downloaded_at_unix": time.time()}
    write_json(records_path, records)
    return output


def resolve_public_entry(entry):
    """Drive parent sharing does not confer access to a shortcut target."""
    import requests
    session = requests.Session()
    session.trust_env = False
    response = session.get(entry["url"], timeout=30)
    response.raise_for_status()
    match = re.fullmatch(r"https://drive\.google\.com/file/d/([\w-]+)/view(?:\?.*)?", response.url)
    if match is None:
        raise ValueError(f"Public access to the actual Drive file could not be verified: {entry['path']}")
    resolved = dict(entry)
    if match[1] != entry["id"]:
        resolved.update({"shortcut_id": entry["id"], "id": match[1], "shortcut_url": entry["url"],
                         "url": response.url})
    return resolved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder-id", default="1_k4NwrSTDtEMDNX7Y5Ke__NAHsgLaTtZ")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--execute", action="store_true", help="Also download the planned dataset archive and two audited general checkpoints")
    p.add_argument("--reuse-inventory", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[\w-]+", args.folder_id):
        p.error("Invalid folder ID")
    folder = args.root / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    inventory_path = folder / "drive-selected-inventory.json"
    if args.reuse_inventory:
        files = json.loads(inventory_path.read_text())["files"]
    else:
        files = inventory(args.folder_id)
        write_json(inventory_path, {"folder_id": args.folder_id, "files": files})
    print("Selected files:", json.dumps(files, indent=2), flush=True)
    records_path = folder / "drive-transfers.json"
    records = json.loads(records_path.read_text()) if records_path.exists() else {}
    for entry in files:
        if entry["path"].endswith(".json"):
            path = download(entry, args.root, records, records_path)
            json.loads(path.read_text())
    raw = args.root / "incoming-drive/environment_audit/general-backbone-assets.json"
    assets = json.loads(raw.read_text())["assets"]
    if set(assets) != WEIGHTS:
        raise ValueError("Drive provenance does not identify exactly the two audited general-purpose backbone URLs")
    entries = {PurePosixPath(entry["path"]).name: entry for entry in files if not entry["path"].endswith(".json")}
    plan = []
    for url in sorted(WEIGHTS):
        name = url.rsplit("/", 1)[-1]
        asset = assets[url]
        if name not in entries or asset["size_bytes"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
            raise ValueError(f"Missing checkpoint or saved checksum: {name}")
        plan.append({**resolve_public_entry(entries[name]), "expected": {k: asset[k] for k in ("size_bytes", "sha256")}})
    if "laion_cir_combined.tar.gz" not in entries:
        raise ValueError("Dataset archive shortcut target is absent from the public listing; the original target may require separate sharing")
    plan.append({**resolve_public_entry(entries["laion_cir_combined.tar.gz"]), "expected": None,
                 "previously_reported_size": "approximately 3.18 GB; actual bytes and SHA256 recorded after transfer"})
    write_json(folder / "drive-large-transfer-plan.json", plan)
    print("General checkpoint total GiB:", sum(item["expected"]["size_bytes"] for item in plan if item["expected"])/1024**3, flush=True)
    print("Dataset archive: previously measured approximately 3.18 GB; no BERT cache was assumed present.", flush=True)
    if args.execute:
        for entry in plan:
            download(entry, args.root, records, records_path, entry["expected"])
    else:
        print("Metadata downloaded and transfer plan saved. Large file downloads not started.", flush=True)


if __name__ == "__main__":
    main()
