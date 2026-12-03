import os
import hashlib
import numpy as np
from PIL import Image
import cv2


def compute_md5(image_path: str) -> str:
    hasher = hashlib.md5()
    with open(image_path, "rb") as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()


def compute_phash(image_path: str, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    with Image.open(image_path) as source:
        img = source.convert("L").resize(
            (hash_size * highfreq_factor, hash_size * highfreq_factor),
            Image.Resampling.BILINEAR
        )
    img_array = np.array(img, dtype=np.float32)
    dct = cv2.dct(img_array)
    dct_lowfreq = dct[:hash_size, :hash_size]
    med = np.median(dct_lowfreq)
    diff = dct_lowfreq > med
    return "".join(["1" if val else "0" for val in diff.flatten()])


def hamming_distance(hash1: str, hash2: str) -> int:
    if len(hash1) != len(hash2):
        raise ValueError("Perceptual hashes must have equal lengths.")
    return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))


class _PerceptualHashIndex:
    """BK-tree over Hamming distance, avoiding a full scan for every image."""
    def __init__(self):
        self.root = None

    def add(self, value, rec):
        # Near-duplicate checks prevent leakage between partitions. Different
        # labels inside the same partition can be valid paired examples.
        node = {"value": value, "groups": {rec.get("split")}, "children": {}}
        if self.root is None:
            self.root = node
            return
        current = self.root
        while True:
            distance = (value ^ current["value"]).bit_count()
            if distance == 0:
                current["groups"].update(node["groups"])
                return
            if distance not in current["children"]:
                current["children"][distance] = node
                return
            current = current["children"][distance]

    def conflicts(self, value, rec, radius):
        if self.root is None or radius < 0:
            return False
        group = rec.get("split")
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = (value ^ node["value"]).bit_count()
            if distance <= radius and any(previous != group for previous in node["groups"]):
                return True
            pending.extend(child for edge, child in node["children"].items()
                           if distance - radius <= edge <= distance + radius)
        return False


def filter_dataset_leakage(image_records: list, hamming_threshold: int = 4,
                           enable_md5=True, enable_phash=True,
                           hash_size=8, highfreq_factor=4) -> tuple:
    if hamming_threshold < 0 or hash_size < 1 or highfreq_factor < 1:
        raise ValueError("Invalid perceptual hash settings.")
    seen_md5 = set()
    phash_index = _PerceptualHashIndex()
    clean_records = []
    
    purged_exact_md5 = 0
    purged_near_phash = 0
    purged_corrupted = 0

    for rec in image_records:
        path = rec.get("path", "")
        if not os.path.exists(path):
            purged_corrupted += 1
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
            md5_val = compute_md5(path) if enable_md5 else None
            if enable_md5 and md5_val in seen_md5:
                purged_exact_md5 += 1
                continue
            phash_val = compute_phash(path, hash_size, highfreq_factor) if enable_phash else None
            phash_int = int(phash_val, 2) if enable_phash else None
            is_near_dup = enable_phash and phash_index.conflicts(phash_int, rec, hamming_threshold - 1)
            
            if is_near_dup:
                purged_near_phash += 1
                continue

            if enable_md5:
                seen_md5.add(md5_val)
            if enable_phash:
                phash_index.add(phash_int, rec)
            clean_records.append(rec)
        except Exception:
            purged_corrupted += 1
            continue

    purge_summary = {
        "initial_count": len(image_records),
        "clean_count": len(clean_records),
        "purged_exact_md5": purged_exact_md5,
        "purged_near_phash": purged_near_phash,
        "purged_corrupted": purged_corrupted,
        "total_purged": purged_exact_md5 + purged_near_phash + purged_corrupted
    }

    return clean_records, purge_summary
