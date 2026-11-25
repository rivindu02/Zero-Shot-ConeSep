"""Offline image-only contamination screen. Near matches require human review."""
from __future__ import annotations


class BKTree:
    """Hamming-distance index for 64-bit difference hashes."""
    def __init__(self):
        self.root = None

    def add(self, value: int, label: str):
        if self.root is None:
            self.root = [value, [label], {}]
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(label)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [label], {}]
                return
            node = node[2][distance]

    def query(self, value: int, radius: int):
        if radius < 0:
            raise ValueError("Hamming radius must be nonnegative")
        result, stack = [], [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                result.extend((label, distance) for label in node[1])
            stack.extend(child for edge, child in node[2].items()
                         if distance-radius <= edge <= distance+radius)
        return sorted(result)


def screen(source: dict, target: dict, radius=4):
    exact, pixels, tree = {}, {}, BKTree()
    for label, fp in target.items():
        exact.setdefault(fp["sha256"], []).append(label)
        pixels.setdefault(fp["pixels"], []).append(label)
        tree.add(int(fp["dhash"], 16), label)
    matches = []
    for label, fp in source.items():
        for other in exact.get(fp["sha256"], []):
            matches.append({"source": label, "target": other, "kind": "exact_bytes"})
        for other in pixels.get(fp["pixels"], []):
            matches.append({"source": label, "target": other, "kind": "exact_rgb_pixels"})
        for other, distance in tree.query(int(fp["dhash"], 16), radius):
            matches.append({"source": label, "target": other, "kind": "near_candidate", "hamming": distance})
    return {"matches": matches, "radius": radius,
            "limitations": "dHash is heuristic, not semantic duplicate certification. Review candidates. Foundation pretraining inaccessible."}
