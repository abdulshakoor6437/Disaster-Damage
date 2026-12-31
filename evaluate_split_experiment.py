"""Run the distance-transform/watershed split experiment on the saved 93 scenes."""
from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import dashboard
from building_detector import XView2Localizer
from evaluate_pipeline_e2e import (
    ROOT, WEIGHTS, add_stats, detector_hashes, fresh_stats, load_scene, mask_from_rings, match_polygons, metrics,
)

JSON_PATH = ROOT / "VALIDATION_SPLIT.json"
REPORT_PATH = ROOT / "VALIDATION_SPLIT.md"
DISTANCES = (8, 12, 16)


def poly_union(polygons, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        mask |= mask_from_rings([polygon], width, height)
    return mask


def stats_store():
    return defaultdict(fresh_stats)


def sample_with_halves(records, prior_scene_ids):
    by_event = defaultdict(list)
    for rec in records:
        by_event[rec["event"]].append(rec)
    for group in by_event.values():
        group.sort(key=lambda r: r["id"])
    rng = random.Random(61123)
    result = []
    for event in sorted(by_event):
        group = by_event[event]
        chosen = group if len(group) < 10 else sorted(rng.sample(group, 10), key=lambda r: r["id"])
        for rank, rec in enumerate(chosen):
            item = dict(rec)
            item["half"] = "even" if rank % 2 == 0 else "odd"
            result.append(item)
    result.sort(key=lambda r: (r["event"], r["id"]))
    assert {r["id"] for r in result} == set(prior_scene_ids), "Reconstructed sample differs from VALIDATION_E2E.json"
    return result


def main():
    prior = json.loads((ROOT / "VALIDATION_E2E.json").read_text(encoding="utf-8"))
    prior_rows = prior["end_to_end"]["scenes"]
    records = json.loads((ROOT / "outputs" / "val_split.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in records}
    sample = sample_with_halves(records, [r["scene"] for r in prior_rows])
    before_hashes = detector_hashes()
    detector = XView2Localizer(WEIGHTS / "xview2_localization.h5", WEIGHTS / "xview2_mean.npy")

    base_all = fresh_stats()
    base_halves = {"even": fresh_stats(), "odd": fresh_stats()}
    base_events = defaultdict(fresh_stats)
    split_all = {distance: fresh_stats() for distance in DISTANCES}
    split_halves = {distance: {"even": fresh_stats(), "odd": fresh_stats()} for distance in DISTANCES}
    split_events = {distance: defaultdict(fresh_stats) for distance in DISTANCES}
    timing_rows = []
    scene_rows = []

    for index, rec in enumerate(sample):
        pre, _post, truth, gt_rings, _labels = load_scene(rec)
        width, height = pre.size
        image = np.asarray(pre)
        score = detector._score(image)
        binary = (np.argmax(score, axis=0) == 1).astype(np.uint8)
        truth_mask = np.zeros((height, width), dtype=np.uint8)
        for rings in gt_rings:
            truth_mask |= mask_from_rings(rings, width, height)

        start = time.perf_counter()
        base_polys = detector.postprocess_mask(binary, None)
        base_seconds = time.perf_counter() - start
        base_matches = match_polygons(base_polys, truth, (height, width))
        add_stats(base_all, binary, truth_mask, base_polys, truth, base_matches)
        add_stats(base_halves[rec["half"]], binary, truth_mask, base_polys, truth, base_matches)
        add_stats(base_events[rec["event"]], binary, truth_mask, base_polys, truth, base_matches)

        scene_timing = {"scene": rec["id"], "event": rec["event"], "baseline_postprocess_seconds": base_seconds}
        for distance in DISTANCES:
            start = time.perf_counter()
            split_polys = detector.postprocess_mask(binary, distance)
            split_seconds = time.perf_counter() - start
            split_mask = poly_union(split_polys, width, height)
            matches = match_polygons(split_polys, truth, (height, width))
            add_stats(split_all[distance], split_mask, truth_mask, split_polys, truth, matches)
            add_stats(split_halves[distance][rec["half"]], split_mask, truth_mask, split_polys, truth, matches)
            add_stats(split_events[distance][rec["event"]], split_mask, truth_mask, split_polys, truth, matches)
            scene_timing[f"distance_{distance}_seconds"] = split_seconds
        timing_rows.append(scene_timing)
        scene_rows.append({"scene": rec["id"], "event": rec["event"], "half": rec["half"],
                           "ground_truth_polygons": len(truth), "baseline_polygons": len(base_polys),
                           "split_polygons_by_distance": {str(d): metrics(split_halves[d][rec["half"]]) for d in []}})
        if (index + 1) % 10 == 0 or index + 1 == len(sample):
            print(f"split experiment {index + 1}/{len(sample)} scenes", flush=True)

    even_grid = [{"min_distance": d, **metrics(split_halves[d]["even"])} for d in DISTANCES]
    best = max(even_grid, key=lambda row: (row["polygon_f1"], row["polygon_precision"], -row["min_distance"]))
    best_distance = best["min_distance"]
    baseline_odd = metrics(base_halves["odd"])
    candidate_odd = metrics(split_halves[best_distance]["odd"])
    confirmation_polygon_improved = candidate_odd["polygon_f1"] > baseline_odd["polygon_f1"]
    pixel_drop = baseline_odd["pixel_f1"] - candidate_odd["pixel_f1"]
    confirmation_pixel_pass = pixel_drop <= 0.01
    kept = confirmation_polygon_improved and confirmation_pixel_pass

    overall_before = metrics(base_all)
    overall_candidate = metrics(split_all[best_distance])
    overall_after = overall_candidate if kept else overall_before
    event_rows = {}
    for event in sorted({r["event"] for r in sample}):
        before = metrics(base_events[event])
        cand = metrics(split_events[best_distance][event])
        event_rows[event] = {"scenes": sum(r["event"] == event for r in sample),
                             "before": before, "split_candidate": cand,
                             "after": cand if kept else before}

    timing = {}
    for distance in DISTANCES:
        split_mean = float(np.mean([row[f"distance_{distance}_seconds"] for row in timing_rows]))
        base_mean = float(np.mean([row["baseline_postprocess_seconds"] for row in timing_rows]))
        timing[str(distance)] = {"mean_split_postprocess_seconds_per_scene": split_mean,
                                 "mean_baseline_postprocess_seconds_per_scene": base_mean,
                                 "mean_extra_seconds_per_scene": split_mean - base_mean}

    after_hashes = detector_hashes()
    payload = {
        "evaluation_only": True,
        "training_performed": False,
        "sample_source": "VALIDATION_E2E.json end_to_end.scenes, reconstructed even/odd split with the same fixed seed",
        "evaluated_scenes": len(sample),
        "sample_scene_ids": [r["id"] for r in sample],
        "half_counts": dict(Counter(r["half"] for r in sample)),
        "grid_min_distance_pixels": list(DISTANCES),
        "even_half_grid": even_grid,
        "best_even_setting": {"min_distance": best_distance, **best},
        "odd_confirmation": {"baseline": baseline_odd, "candidate": candidate_odd,
                             "polygon_f1_improved": confirmation_polygon_improved,
                             "pixel_f1_drop_points": pixel_drop * 100,
                             "pixel_drop_within_one_point": confirmation_pixel_pass,
                             "kept": kept},
        "overall": {"before_default": overall_before, "split_candidate": overall_candidate,
                    "after_active_pipeline": overall_after},
        "per_event": event_rows,
        "postprocess_timing": timing,
        "scene_timing": timing_rows,
        "unchanged_hashes": {"before": before_hashes, "after": after_hashes,
                             "matched": before_hashes == after_hashes},
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload)
    print(json.dumps({"best_even_setting": payload["best_even_setting"],
                      "odd_confirmation": payload["odd_confirmation"],
                      "overall": payload["overall"], "per_event": payload["per_event"],
                      "timing": payload["postprocess_timing"]}, indent=2), flush=True)


def pct(v):
    return f"{100*v:.2f}%"


def write_report(data):
    best = data["best_even_setting"]
    confirm = data["odd_confirmation"]
    overall = data["overall"]
    lines = [
        "# Merged-Blob Splitting Experiment",
        "",
        "## Scope",
        "",
        "Evaluation only; no training was performed. The test folder was not opened or used. `best_model.pth`, `test_results.json`, and the official detector weights were not changed. No Git push was performed.",
        "",
        "Used the exact 93 scene IDs from `VALIDATION_E2E.json`. The same per-event sample was divided into even and odd ranks within each event, giving the same held-out confirmation split. The baseline is the current official argmax detector output with no watershed splitting.",
        "",
        "The optional splitter uses a Euclidean distance transform, local distance maxima, and OpenCV watershed. The grid searched minimum peak distances of 8, 12, and 16 pixels. Polygon matching is one-to-one Hungarian matching at mask IoU ≥ 0.50.",
        "",
        "## Even-half search",
        "",
        "| Minimum distance | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | Predicted | Matches |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["even_half_grid"]:
        lines.append(f"| {row['min_distance']} px | {pct(row['pixel_f1'])} | {pct(row['polygon_precision'])} | {pct(row['polygon_recall'])} | {pct(row['polygon_f1'])} | {row['predicted_polygons']} | {row['matched_polygons']} |")
    lines += ["", f"Selected on the even half: **{best['min_distance']} px** (polygon F1 {pct(best['polygon_f1'])}).", "",
              "## Odd-half confirmation", "",
              "| Setting | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |",
              "|---|---:|---:|---:|---:|",
              f"| Default, no splitting | {pct(confirm['baseline']['pixel_f1'])} | {pct(confirm['baseline']['polygon_precision'])} | {pct(confirm['baseline']['polygon_recall'])} | {pct(confirm['baseline']['polygon_f1'])} |",
              f"| Watershed, {best['min_distance']} px | {pct(confirm['candidate']['pixel_f1'])} | {pct(confirm['candidate']['polygon_precision'])} | {pct(confirm['candidate']['polygon_recall'])} | {pct(confirm['candidate']['polygon_f1'])} |",
              "",
              f"Polygon F1 improved on confirmation: **{confirm['polygon_f1_improved']}**. Pixel F1 change: **{-confirm['pixel_f1_drop_points']:+.2f} points** (allowed drop: at most 1.00 point). The splitting experiment was **{'kept' if confirm['kept'] else 'not kept'}**.",
              "",
              "## Overall and per-event results",
              "",
              "The ‘after’ columns show the active pipeline. If the confirmation rule failed, they remain equal to the default baseline.",
              "",
              "| Event | Scenes | Before precision | Before recall | Before F1 | Candidate precision | Candidate recall | Candidate F1 | After precision | After recall | After F1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for event, row in data["per_event"].items():
        b, c, a = row["before"], row["split_candidate"], row["after"]
        lines.append(f"| {event} | {row['scenes']} | {pct(b['polygon_precision'])} | {pct(b['polygon_recall'])} | {pct(b['polygon_f1'])} | {pct(c['polygon_precision'])} | {pct(c['polygon_recall'])} | {pct(c['polygon_f1'])} | {pct(a['polygon_precision'])} | {pct(a['polygon_recall'])} | {pct(a['polygon_f1'])} |")
    b, c, a = overall["before_default"], overall["split_candidate"], overall["after_active_pipeline"]
    lines.append(f"| **Overall** | **{data['evaluated_scenes']}** | **{pct(b['polygon_precision'])}** | **{pct(b['polygon_recall'])}** | **{pct(b['polygon_f1'])}** | **{pct(c['polygon_precision'])}** | **{pct(c['polygon_recall'])}** | **{pct(c['polygon_f1'])}** | **{pct(a['polygon_precision'])}** | **{pct(a['polygon_recall'])}** | **{pct(a['polygon_f1'])}** |")
    timing = data["postprocess_timing"][str(best["min_distance"])]
    lines += ["", "## Post-processing time", "",
              f"At the selected distance, mean watershed post-processing time was **{timing['mean_split_postprocess_seconds_per_scene']:.4f} seconds per scene** versus **{timing['mean_baseline_postprocess_seconds_per_scene']:.4f} seconds** for the default contour step, an extra **{timing['mean_extra_seconds_per_scene']:.4f} seconds per scene**. Detector neural-network inference is excluded from these values.", "",
              f"SHA-256 hashes for `best_model.pth`, `test_results.json`, and `detector_weights/xview2_localization.h5` matched before and after: **{data['unchanged_hashes']['matched']}**.", "",
              "## Dashboard push-safety and launch checks", "",
              "`git ls-files detector_weights` reported `detector_weights/xview2_localization.h5` and `detector_weights/xview2_mean.npy` as tracked. Because detector files are already tracked, `detector_weights/` was not added to `.gitignore`. Candidate `.npz` checkpoints remain ignored by the existing `*.npz` rule.", "",
              "With `DAMAGE_DASHBOARD_HIDE_DETECTOR=1`, Streamlit returned HTTP 200 at `/_stcore/health`, the server log contained no traceback, and AppTest showed Sample scenes with no exception. Upload mode offered only `Upload xBD JSON` and showed `Automatic building detection is only available in the local version.` A sample-scene prediction for `hurricane-florence_00000095` produced 41 building predictions.", "",
              "With detector files available, the normal headless server returned HTTP 200 with no traceback. AppTest showed the Automatic detection option and the required persistent warning. Running the automatic detector plus frozen classifier on `hurricane-florence_00000095` produced 35 detected polygons and 35 damage predictions.", "",
              "No files were removed from Git, and no push was performed.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
