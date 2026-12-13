"""What a rosbag2 folder says about itself (read only): ``metadata.yaml`` -> duration, message count, topics with counts; folder size.

Used by the script run (the bag it records next to the run) and by the Runs page (hub script runs).  Nothing here starts or signals a process.
"""
from __future__ import annotations

import os

import yaml


def read_bag_metadata(bag_dir: str) -> dict | None:
    """{"duration_s", "message_count", "topics": [{"name", "type", "count"}]} from ``<bag_dir>/metadata.yaml``; None when it is missing or unreadable."""
    try:
        with open(os.path.join(bag_dir, "metadata.yaml"), "r", encoding="utf-8") as f:
            d = (yaml.safe_load(f) or {}).get("rosbag2_bagfile_information")
    except (OSError, yaml.YAMLError, AttributeError):
        return None
    if not isinstance(d, dict):
        return None
    dn = (d.get("duration") or {}).get("nanoseconds") if isinstance(d.get("duration"), dict) else None
    topics = []
    for t in d.get("topics_with_message_count") or []:
        if not isinstance(t, dict):
            continue
        tm = t.get("topic_metadata") if isinstance(t.get("topic_metadata"), dict) else {}
        cnt = t.get("message_count")
        topics.append({"name": tm.get("name"), "type": tm.get("type"), "count": cnt if isinstance(cnt, int) and not isinstance(cnt, bool) else None})
    mc = d.get("message_count")
    return {"duration_s": dn / 1e9 if isinstance(dn, (int, float)) and not isinstance(dn, bool) else None,
            "message_count": mc if isinstance(mc, int) and not isinstance(mc, bool) else None, "topics": topics}


def dir_size(path: str) -> int | None:
    """Total size of the regular files below ``path`` (a bag is a few flat files); None when the folder does not exist."""
    if not os.path.isdir(path):
        return None
    total = 0
    for root, _dirs, files in os.walk(path):
        for n in files:
            try:
                total += os.stat(os.path.join(root, n), follow_symlinks=False).st_size
            except OSError:
                pass
    return total


def log_head(path: str, n: int = 6) -> list:
    """The first ``n`` non-empty lines of a text file (what a recorder said before it stopped); [] when unreadable."""
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip()
                if line.strip():
                    out.append(line[:300])
                    if len(out) >= n:
                        break
    except OSError:
        pass
    return out
