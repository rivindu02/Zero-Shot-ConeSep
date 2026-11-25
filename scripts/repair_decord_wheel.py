"""Repair the inconsistent tags of the official Decord 0.6.0 Linux wheel.

Its published filename says py3-none; internal WHEEL metadata incorrectly says
cp36-cp36m. Preserve the original and verify every code/binary byte is unchanged.
No model source, checkpoint or training algorithm is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repair(directory):
    original = directory / "decord-0.6.0-py3-none-manylinux2010_x86_64.whl"
    wheel_metadata = "decord-0.6.0.dist-info/WHEEL"
    record = "decord-0.6.0.dist-info/RECORD"
    # Verify the complete unmodified archive against publisher metadata before
    # rebuilding its inconsistent WHEEL/RECORD metadata.
    with urllib.request.urlopen("https://pypi.org/pypi/decord/0.6.0/json", timeout=30) as response:
        catalog = json.load(response)
    publisher = next(item for item in catalog["urls"] if item["filename"] == original.name)
    if checksum(original) != publisher["digests"]["sha256"]:
        raise ValueError("Original archive does not match the PyPI publisher checksum")
    with zipfile.ZipFile(original) as wheel:
        before = wheel.read(wheel_metadata).decode()
        if "Tag: cp36-cp36m-manylinux2010_x86_64" not in before:
            raise ValueError("Unexpected Decord metadata; this repair is deliberately version-specific")
        binaries = [n for n in wheel.namelist() if n.endswith(".so")]
        if binaries != ["decord/libdecord.so"]:
            raise ValueError(f"Unexpected compiled payload: {binaries}")
        if b"ctypes.CDLL" not in wheel.read("decord/_ffi/base.py"):
            raise ValueError("Expected ABI-independent ctypes wrapper was not found")
        library = directory / "libdecord-audit.so"
        library.write_bytes(wheel.read(binaries[0]))
    linked = subprocess.check_output(["readelf", "-d", str(library)], text=True)
    if "libpython" in linked:
        raise ValueError("Python ABI-linked binary cannot be retagged by this repair")
    renamed = directory / "decord-0.6.0-cp36-cp36m-manylinux2010_x86_64.whl"
    shutil.copyfile(original, renamed)
    repaired = directory / "decord-0.6.0-1-py3-none-manylinux2010_x86_64.whl"
    # wheel tags rejects this publisher archive because its RECORD also has
    # inconsistent hashes. Rebuild only the packaging records after verifying
    # the publisher's whole-archive checksum above. WheelFile regenerates RECORD.
    from wheel.wheelfile import WheelFile
    after = before.replace("Tag: cp36-cp36m-manylinux2010_x86_64", "Tag: py3-none-manylinux2010_x86_64")
    after += "Build: 1\n"
    with zipfile.ZipFile(original) as first, WheelFile(repaired, "w") as second:
        for info in first.infolist():
            if info.filename == record:
                continue
            second.writestr(info.filename, after.encode() if info.filename == wheel_metadata else first.read(info.filename))
    with zipfile.ZipFile(original) as first, zipfile.ZipFile(repaired) as second:
        if set(first.namelist()) != set(second.namelist()):
            raise ValueError("Repair changed the package file list")
        for name in first.namelist():
            if name not in {wheel_metadata, record} and first.read(name) != second.read(name):
                raise ValueError(f"Repair changed package payload: {name}")
        after = second.read(wheel_metadata).decode()
        if "Tag: py3-none-manylinux2010_x86_64" not in after:
            raise ValueError("Retagging did not produce the intended generic Python tag")
    report = {"original": str(original), "original_sha256": checksum(original),
              "repaired": str(repaired), "repaired_sha256": checksum(repaired),
              "original_metadata": before, "repaired_metadata": after,
              "all_code_and_binary_bytes_identical": True, "binary_dynamic_section": linked,
              "publisher_sha256_verified": True,
              "record_regenerated": True, "publisher_json": "https://pypi.org/pypi/decord/0.6.0/json"}
    (directory / "decord-wheel-repair.json").write_text(json.dumps(report, indent=2)+"\n")
    return repaired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel-dir", type=Path, required=True)
    p.add_argument("--install", action="store_true")
    args = p.parse_args()
    path = repair(args.wheel_dir)
    if args.install:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(path)], check=True)
    print("Verified metadata-only Decord wheel repair:", path)


if __name__ == "__main__":
    main()
