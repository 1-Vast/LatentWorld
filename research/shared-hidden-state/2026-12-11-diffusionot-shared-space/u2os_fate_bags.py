"""Extract small fate-state bags from TransientTrack's public annotations stream."""
from collections import Counter
import io
import json
from pathlib import Path
import re

import numpy as np

from larry_expression import RangeReader


HERE = Path(__file__).resolve().parent
ENTRY = {"url": "https://frl.publisso.de/data/frl:6526608/annotations.json", "bytes": 966899095}
PREFIX_BYTES = 20 * 2**20
LANDMARKS = (72, 96, 120, 144, 192)
NAMES = ("smaller", "larger", "divided", "apoptotic", "unobserved")
OBJECT = re.compile(rb"\{[^{}]+\}")
MOVIE = re.compile(rb'"video_id":\s*(\d+)')
AREA_CUT = 2500


def read_tracks():
    result, metadata, snapshots = {}, {}, {}
    count = 0
    with RangeReader(ENTRY, jobs=6, chunk_size=8 * 2**20) as remote:
        with io.BufferedReader(remote) as stream:
            head = stream.read(PREFIX_BYTES)
            prefix, marker, first = head.partition(b'"annotations": [')
            if not marker:
                raise ValueError("Public annotations prefix has changed")
            metadata = json.loads(prefix.rstrip(b" ,") + b"}")
            fields = {row["id"]: row.get("dose") for row in metadata["videos"]}
            requested = {v for v, dose in fields.items() if dose in {"High", "Medium", "Low", "Control"}}
            block = bytes(first)
            while block:
                end = 0
                for obj in OBJECT.finditer(block):
                    end = obj.end()
                    count += 1
                    movie = int(MOVIE.search(obj[0])[1])
                    if movie not in requested:
                        continue
                    row = json.loads(obj[0])
                    movie, cid, frame = row["video_id"], row["cell_id"], row["time_step"]
                    key = movie, cid
                    if key not in result:
                        result[key] = [set(), set(), set(), frame, frame]
                    track = result[key]
                    for pos, field in enumerate(("parent_label", "time_of_division", "time_of_death")):
                        val = row[field]
                        if val is not None:
                            track[pos].add(val)
                    assert frame >= track[4]
                    track[4] = frame
                    if frame in LANDMARKS and row["category_id"] == 1:
                        snapshots.setdefault((movie, frame), {})[cid] = row["area"]
                tail = block[end:]
                chunk = stream.read(8 * 2**20)
                if not chunk:
                    if tail.strip() != b"]}":
                        raise ValueError("Unexpected annotation stream suffix")
                    break
                block = tail + chunk
        digest = remote.hash.hexdigest()
    conflicts = Counter()
    for track in result.values():
        for pos, name in enumerate(("parent", "division", "death")):
            if len(track[pos]) > 1:
                conflicts[name] += 1
            track[pos] = next(iter(track[pos])) if len(track[pos]) == 1 else None
    return result, metadata, snapshots, count, digest, conflicts


def fate(track, age, area):
    _, divide, death, _, _ = track
    options = [(t, label) for t, label in ((divide, "divided"), (death, "apoptotic"))
               if t is not None and t <= age]
    if options:
        return min(options)[1]
    return "live" if area is not None else "unobserved"


def family_size(tracks, candidate):
    ancestors = set()
    for cell in candidate:
        visited = set()
        while cell in tracks and tracks[cell][0] is not None and tracks[cell][0] in tracks:
            if cell in visited:
                raise ValueError("Cycle in author track genealogy")
            visited.add(cell)
            cell = tracks[cell][0]
        ancestors.add(cell)
    return len(ancestors)


def summarize(tracks, metadata, snapshots):
    results = {}
    by_movie = {}
    for (movie, cell_id), track in tracks.items():
        by_movie.setdefault(movie, {})[cell_id] = track
    for row in metadata["videos"]:
        movie, name = row["id"], row["name"]
        if movie not in by_movie:
            continue
        lineage = by_movie[movie]
        seen = snapshots.get((movie, 72), {})
        initial = {idx for idx in seen if fate(lineage[idx], 72, snapshots[(movie, 72)][idx]) == "live"}
        if not initial:
            continue
        bags = {}
        for frame in LANDMARKS:
            present = snapshots.get((movie, frame), {})
            states = {idx: fate(lineage[idx], frame, present.get(idx)) for idx in initial}
            counter = Counter(states.values())
            live_area = sorted(present[idx] for idx, status in states.items() if status == "live")
            bags[frame] = {"live": counter["live"], "divided": counter["divided"],
                           "apoptotic": counter["apoptotic"], "unobserved": counter["unobserved"],
                           "small_live": sum(x <= AREA_CUT for x in live_area),
                           "area_quantiles": np.quantile(live_area, [.1, .25, .5, .75, .9]).tolist()
                           if live_area else []}
            assert sum(counter.values()) == len(initial)
        results[name] = {"dose": row["dose"], "initial_cells": len(initial),
                         "initial_root_families": family_size(lineage, initial), "landmarks": bags}
    return results


if __name__ == "__main__":
    tracks, metadata, snapshots, total, digest, conflicts = read_tracks()
    films = summarize(tracks, metadata, snapshots)
    receipt = {"source": {**ENTRY, "sha256": digest, "annotation_rows": total},
               "listed_movies": len(metadata["videos"]), "metadata_schema": list(metadata["videos"][0]),
               "landmarks": LANDMARKS, "states": NAMES, "area_cut_px": AREA_CUT,
               "ambiguous_track_annotation_fields": dict(conflicts), "films": films}
    (HERE / "u2os_fate_bags.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(total, len(films), Counter(f["dose"] for f in films.values()), flush=True)
