import os
from collections import Counter
from PIL import Image
import pandas as pd


def profile_dataset_distributions(records: list) -> dict:
    total = len(records)
    if total == 0:
        return {}

    split_counts = Counter([r.get("split", "unknown") for r in records])
    label_counts = Counter([r.get("label_name", "fake" if r.get("label", 1) == 1 else "real") for r in records])
    generator_counts = Counter([r.get("generator", "unknown") for r in records])

    resolutions = []
    formats = []
    sample_subset = records
    for r in sample_subset:
        p = r.get("path", "")
        if os.path.exists(p):
            try:
                with Image.open(p) as img:
                    resolutions.append(img.size)
                    formats.append(img.format)
            except Exception:
                pass

    resolution_counts = Counter(resolutions)
    format_counts = Counter(formats)

    profile = {
        "total_images": total,
        "splits": dict(split_counts),
        "split_percentages": {k: f"{(v/total)*100:.1f}%" for k, v in split_counts.items()},
        "classes": dict(label_counts),
        "class_percentages": {k: f"{(v/total)*100:.1f}%" for k, v in label_counts.items()},
        "generators": dict(generator_counts),
        "resolutions": {f"{k[0]}x{k[1]}": v for k, v in resolution_counts.items()},
        "formats": dict(format_counts)
    }

    return profile


def generate_dataset_summary_table(profile: dict) -> str:
    total = profile.get("total_images", 0)
    lines = []
    lines.append("| Metric | Count / Distribution | Proportion |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(f"| **Total Images** | {total:,} | 100.0% |")
    
    for split, count in profile.get("splits", {}).items():
        pct = profile.get("split_percentages", {}).get(split, "")
        lines.append(f"| *Split: {split.capitalize()}* | {count:,} | {pct} |")
        
    for cls_name, count in profile.get("classes", {}).items():
        pct = profile.get("class_percentages", {}).get(cls_name, "")
        lines.append(f"| *Class: {cls_name.capitalize()}* | {count:,} | {pct} |")

    lines.append("| **Generative Engines** | | |")
    for gen, count in profile.get("generators", {}).items():
        pct = f"{(count/total)*100:.1f}%" if total > 0 else "0.0%"
        lines.append(f"| &nbsp;&nbsp;&nbsp;&nbsp;• `{gen}` | {count:,} | {pct} |")

    return "\n".join(lines)
