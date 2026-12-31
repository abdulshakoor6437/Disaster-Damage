"""One-time, resumable final evaluation on the frozen test-scene sample."""
from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

# The completed-result lock is checked before loading evaluation dependencies or data.
ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "e2e_test_results.json"
if __name__ == "__main__" and RESULTS_PATH.exists():
    print(RESULTS_PATH.read_text(encoding="utf-8"), flush=True)
    raise SystemExit(0)

import cv2
import numpy as np
import torch
from PIL import Image
from simplification.cutil import simplify_coords_vwp

import dashboard
from building_detector import XView2Localizer
from evaluate_pipeline_e2e import class_metrics, class_predictions, detector_hashes, load_scene, match_polygons, pixel_counts

WEIGHTS = ROOT / "detector_weights"
SCENES_PATH = ROOT / "e2e_test_scenes.json"
JSONL_PATH = ROOT / "e2e_test_scenes.jsonl"
LABELS = dashboard.CLASSES


def frozen_validation_polygons(detector, image):
    """Use the exact threshold/area post-processing selected in VALIDATION_E2E.md."""
    scores = detector._score(np.asarray(image, dtype=np.uint8))
    mask = (scores[1] >= 0.50).astype(np.uint8)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    found = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=(-1, -1))
    contours = found[0] if len(found) == 2 else found[1]
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 128.0:
            continue
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        simplified = simplify_coords_vwp(points, 0.3)
        if len(simplified) < 3:
            continue
        polygon = [(float(x), float(y)) for x, y in simplified]
        polygon.append(polygon[0])
        polygons.append(polygon)
    pred_mask = np.zeros((image.height, image.width), dtype=np.uint8)
    for polygon in polygons:
        q = np.rint(np.asarray(polygon, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2))
        if len(q) >= 3:
            cv2.fillPoly(pred_mask, [q], 1)
    return polygons, pred_mask


def trim_incomplete_jsonl(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        end = data.rfind(b"\n")
        data = data[:end + 1] if end >= 0 else b""
        with path.open("r+b") as f:
            f.truncate(len(data))
    lines = []
    for line_number, raw in enumerate(data.splitlines(), 1):
        try:
            lines.append(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid completed JSONL record at line {line_number}; refusing to skip it.") from exc
    return lines


def confusion_add(target, source):
    target += np.asarray(source, dtype=np.int64)


def aggregate(records, scene_list):
    scene_by_id = {r["id"]: r for r in scene_list}
    pixels = {"tp": 0, "fp": 0, "fn": 0}
    gt_polygons = predicted_polygons = matched_polygons = 0
    detected_confusion = np.zeros((4, 4), dtype=np.int64)
    real_confusion = np.zeros((4, 4), dtype=np.int64)
    total_real = total_both_correct = 0
    predicted_mix = np.zeros(4, dtype=np.int64)
    real_mix = np.zeros(4, dtype=np.int64)
    by_event = defaultdict(lambda: {
        "pixels": {"tp": 0, "fp": 0, "fn": 0},
        "gt_polygons": 0, "predicted_polygons": 0, "matched_polygons": 0,
    })
    detected_event = defaultdict(lambda: {"confusion": np.zeros((4, 4), dtype=np.int64), "real": 0, "correct": 0})
    real_event = defaultdict(lambda: {"confusion": np.zeros((4, 4), dtype=np.int64)})
    for row in records:
        event = scene_by_id[row["scene"]]["event"]
        for key in ("tp", "fp", "fn"):
            pixels[key] += row["pixel_counts"][key]
            by_event[event]["pixels"][key] += row["pixel_counts"][key]
        gt_polygons += row["ground_truth_polygons"]
        predicted_polygons += row["predicted_polygons"]
        matched_polygons += row["matched_polygons"]
        by_event[event]["gt_polygons"] += row["ground_truth_polygons"]
        by_event[event]["predicted_polygons"] += row["predicted_polygons"]
        by_event[event]["matched_polygons"] += row["matched_polygons"]
        confusion_add(detected_confusion, row["matched_damage_confusion"])
        confusion_add(real_confusion, row["real_outline_confusion"])
        confusion_add(detected_event[event]["confusion"], row["matched_damage_confusion"])
        confusion_add(real_event[event]["confusion"], row["real_outline_confusion"])
        total_real += row["real_labeled_buildings"]
        total_both_correct += row["both_detected_and_correct"]
        detected_event[event]["real"] += row["real_labeled_buildings"]
        detected_event[event]["correct"] += row["both_detected_and_correct"]
        predicted_mix += np.asarray(row["predicted_damage_mix"], dtype=np.int64)
        real_mix += np.asarray(row["real_damage_mix"], dtype=np.int64)

    def localization(pixels_row, gt, pred, matched):
        denom = 2 * pixels_row["tp"] + pixels_row["fp"] + pixels_row["fn"]
        precision = matched / pred if pred else 0.0
        recall = matched / gt if gt else 0.0
        return {"pixel_f1": (2 * pixels_row["tp"] / denom) if denom else 0.0,
                "polygon_precision": precision, "polygon_recall": recall,
                "polygon_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "ground_truth_polygons": gt, "predicted_polygons": pred, "matched_polygons": matched,
                "pixel_counts": pixels_row}

    per_event_localization = {
        event: localization(row["pixels"], row["gt_polygons"], row["predicted_polygons"], row["matched_polygons"])
        for event, row in sorted(by_event.items())
    }
    detected_metrics = class_metrics(detected_confusion)
    real_metrics = class_metrics(real_confusion)
    per_event_damage = {}
    for event in sorted(by_event):
        d = class_metrics(detected_event[event]["confusion"])
        r = class_metrics(real_event[event]["confusion"])
        per_event_damage[event] = {
            "detected_matched_damage": d,
            "real_outline_damage": r,
            "share_real_detected_and_correct": detected_event[event]["correct"] / detected_event[event]["real"] if detected_event[event]["real"] else 0.0,
        }
    total_predicted = int(predicted_mix.sum())
    total_real_mix = int(real_mix.sum())
    return {
        "localization_overall": localization(pixels, gt_polygons, predicted_polygons, matched_polygons),
        "localization_per_event": per_event_localization,
        "damage_on_matched_buildings": {**detected_metrics, "confusion_matrix": detected_confusion.tolist()},
        "share_real_labeled_buildings_detected_and_correct": total_both_correct / total_real if total_real else 0.0,
        "real_labeled_buildings": total_real,
        "both_detected_and_correct": total_both_correct,
        "classifier_on_real_outlines": {**real_metrics, "confusion_matrix": real_confusion.tolist()},
        "damage_mix": {
            "class_order": LABELS,
            "detected_polygon_predictions": {"counts": predicted_mix.tolist(), "total": total_predicted,
                "shares": (predicted_mix / total_predicted).tolist() if total_predicted else [0.0] * 4},
            "real_labeled_outlines": {"counts": real_mix.tolist(), "total": total_real_mix,
                "shares": (real_mix / total_real_mix).tolist() if total_real_mix else [0.0] * 4},
        },
        "damage_per_event": per_event_damage,
    }


def evaluate_scene(rec, detector, model):
    scene = rec["id"]
    start_total = time.perf_counter()
    pre, post, truth, gt_rings, gt_labels = load_scene(rec)
    detect_start = time.perf_counter()
    predicted_polygons, predicted_mask = frozen_validation_polygons(detector, pre)
    detector_seconds = time.perf_counter() - detect_start
    width, height = pre.size
    truth_mask = np.zeros((height, width), dtype=np.uint8)
    for rings in gt_rings:
        truth_mask |= dashboard_mask_from_rings(rings, width, height)
    tp, fp, fn = pixel_counts(predicted_mask, truth_mask)
    matches = match_polygons(predicted_polygons, truth, (height, width))

    predicted_classes = class_predictions(model, pre, post, predicted_polygons)
    labeled_indices = [i for i, label in enumerate(gt_labels) if label >= 0]
    real_polygons = [truth[i] for i in labeled_indices]
    real_labels = [gt_labels[i] for i in labeled_indices]
    real_classes = class_predictions(model, pre, post, real_polygons)
    detected_confusion = np.zeros((4, 4), dtype=np.int64)
    real_confusion = np.zeros((4, 4), dtype=np.int64)
    for truth_label, prediction in zip(real_labels, real_classes):
        real_confusion[truth_label, prediction] += 1
    matched = 0
    both_correct = 0
    for pred_i, gt_i, _iou in matches:
        label = gt_labels[gt_i]
        if label < 0:
            continue
        detected_confusion[label, predicted_classes[pred_i]] += 1
        matched += 1
        if predicted_classes[pred_i] == label:
            both_correct += 1
    predicted_mix = np.bincount(predicted_classes, minlength=4) if predicted_classes else np.zeros(4, dtype=np.int64)
    real_mix = np.bincount(real_labels, minlength=4) if real_labels else np.zeros(4, dtype=np.int64)
    return {
        "scene": scene,
        "width": width,
        "height": height,
        "ground_truth_polygons": len(truth),
        "predicted_polygons": len(predicted_polygons),
        "matched_polygons": len(matches),
        "pixel_counts": {"tp": tp, "fp": fp, "fn": fn},
        "real_labeled_buildings": len(labeled_indices),
        "matched_labeled_buildings": matched,
        "both_detected_and_correct": both_correct,
        "matched_damage_confusion": detected_confusion.tolist(),
        "real_outline_confusion": real_confusion.tolist(),
        "predicted_damage_mix": predicted_mix.astype(int).tolist(),
        "real_damage_mix": real_mix.astype(int).tolist(),
        "detector_seconds": detector_seconds,
        "total_scene_seconds": time.perf_counter() - start_total,
    }


def dashboard_mask_from_rings(rings, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)
    contours = []
    for ring in rings:
        if len(ring) >= 3:
            contours.append(np.rint(np.asarray(ring, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2)))
    if contours:
        cv2.fillPoly(mask, contours, 1)
    return mask


def main():
    if RESULTS_PATH.exists():
        print(RESULTS_PATH.read_text(encoding="utf-8"), flush=True)
        return
    if not SCENES_PATH.exists():
        raise SystemExit("Missing e2e_test_scenes.json; save the frozen sample list before evaluation.")
    scene_payload = json.loads(SCENES_PATH.read_text(encoding="utf-8"))
    scenes = scene_payload["scenes"]
    hashes_before = detector_hashes()
    completed = trim_incomplete_jsonl(JSONL_PATH)
    done = {row["scene"] for row in completed}
    print(f"sample scenes={len(scenes)} already completed={len(done)} remaining={len(scenes)-len(done)}", flush=True)
    detector = XView2Localizer(WEIGHTS / "xview2_localization.h5", WEIGHTS / "xview2_mean.npy")
    model = dashboard.load_model()
    model.eval()

    with JSONL_PATH.open("a", encoding="utf-8", newline="\n") as log:
        for index, rec in enumerate(scenes, 1):
            if rec["id"] in done:
                continue
            row = evaluate_scene(rec, detector, model)
            log.write(json.dumps(row, separators=(",", ":")) + "\n")
            log.flush()
            os.fsync(log.fileno())
            completed.append(row)
            done.add(rec["id"])
            if len(done) % 5 == 0 or len(done) == len(scenes):
                print(f"completed {len(done)}/{len(scenes)} scenes; latest={rec['id']} detector_s={row['detector_seconds']:.2f}", flush=True)

    # Restore saved sample order, which makes the result deterministic after a resume.
    by_scene = {row["scene"]: row for row in completed}
    ordered = [by_scene[rec["id"]] for rec in scenes if rec["id"] in by_scene]
    if len(ordered) != len(scenes):
        raise RuntimeError(f"Only {len(ordered)} of {len(scenes)} scenes are complete; final result not written.")
    summary = aggregate(ordered, scenes)
    detector_seconds = [row["detector_seconds"] for row in ordered]
    total_seconds = [row["total_scene_seconds"] for row in ordered]
    result = {
        "evaluation_only": True,
        "training_performed": False,
        "sample_is_full_test_set": False,
        "sample_note": f"This is a {len(scenes)}-scene sample, not the full test set.",
        "sample_list": str(SCENES_PATH.name),
        "sample_seed": scene_payload["seed"],
        "frozen_detector_postprocessing": {"probability_threshold": 0.50, "minimum_polygon_area_px2": 128,
                                            "split_merged_blobs": False, "false_alarm_correction": False},
        "scene_counts_per_event": dict(Counter(rec["event"] for rec in scenes)),
        "scene_count": len(scenes),
        "scene_results_jsonl": JSONL_PATH.name,
        "runtime": {"average_detector_seconds_per_scene": float(np.mean(detector_seconds)),
                    "average_total_seconds_per_scene": float(np.mean(total_seconds)),
                    "total_elapsed_scene_seconds": float(sum(total_seconds))},
        **summary,
        "integrity": {"hashes_before": hashes_before, "hashes_after": detector_hashes(),
                      "hashes_matched": hashes_before == detector_hashes()},
        "integrity_note": "best_model.pth, test_results.json, and official detector weights were read-only; no Git push was performed.",
    }
    temp_path = ROOT / "e2e_test_results.json.tmp"
    temp_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if RESULTS_PATH.exists():
        temp_path.unlink(missing_ok=True)
        print(RESULTS_PATH.read_text(encoding="utf-8"), flush=True)
        return
    try:
        os.rename(temp_path, RESULTS_PATH)
    except FileExistsError:
        temp_path.unlink(missing_ok=True)
        print(RESULTS_PATH.read_text(encoding="utf-8"), flush=True)
        return
    write_markdown(result)
    print(json.dumps({"scene_count": result["scene_count"], "scene_counts_per_event": result["scene_counts_per_event"],
                      "localization_overall": result["localization_overall"],
                      "damage_on_matched_buildings": result["damage_on_matched_buildings"],
                      "share_real_labeled_buildings_detected_and_correct": result["share_real_labeled_buildings_detected_and_correct"],
                      "classifier_on_real_outlines": result["classifier_on_real_outlines"],
                      "damage_mix": result["damage_mix"]}, indent=2), flush=True)


def pct(value):
    return f"{100*value:.2f}%"


def write_markdown(result):
    lines = [
        "# Final Automatic Pipeline Test-Sample Evaluation",
        "",
        "## Scope and frozen settings",
        "",
        f"This is a **{result['scene_count']}-scene sample, not the full test set**. Scenes were selected with seed {result['sample_seed']}, taking up to 20 sorted-name scene IDs per disaster event. The frozen official xView2 detector and frozen `best_model.pth` classifier were evaluated without training or tuning.",
        "",
        "Post-processing was fixed to the setting retained in `VALIDATION_E2E.md`: building probability ≥ 0.50 and minimum polygon area 128 px². Merged-blob splitting was not applied because `VALIDATION_SPLIT.md` says it was not kept. False-alarm correction was disabled.",
        "",
        "The test directory was enumerated for scene names; only the sampled scenes' images and annotations were opened for evaluation. `test_results.json` was not changed. No Git push was performed.",
        "",
        "## Sample and runtime",
        "",
        "| Disaster event | Scenes |",
        "|---|---:|",
    ]
    for event, count in sorted(result["scene_counts_per_event"].items()):
        lines.append(f"| {event} | {count} |")
    lines += ["", f"Average detector time: **{result['runtime']['average_detector_seconds_per_scene']:.2f} seconds per scene**. Average full per-scene evaluation time: **{result['runtime']['average_total_seconds_per_scene']:.2f} seconds**.", "",
              "## Localization", "",
              "Pixel F1 is pooled across pixels. Polygon matching uses one-to-one Hungarian assignment at mask IoU ≥ 0.50.", "",
              "| Disaster event | Scenes | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | Ground truth | Predicted | Matched |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for event, m in result["localization_per_event"].items():
        count = result["scene_counts_per_event"][event]
        lines.append(f"| {event} | {count} | {pct(m['pixel_f1'])} | {pct(m['polygon_precision'])} | {pct(m['polygon_recall'])} | {pct(m['polygon_f1'])} | {m['ground_truth_polygons']} | {m['predicted_polygons']} | {m['matched_polygons']} |")
    loc = result["localization_overall"]
    lines.append(f"| **Overall** | **{result['scene_count']}** | **{pct(loc['pixel_f1'])}** | **{pct(loc['polygon_precision'])}** | **{pct(loc['polygon_recall'])}** | **{pct(loc['polygon_f1'])}** | **{loc['ground_truth_polygons']}** | **{loc['predicted_polygons']}** | **{loc['matched_polygons']}** |")
    det = result["damage_on_matched_buildings"]
    real = result["classifier_on_real_outlines"]
    lines += ["", "## Damage classification", "",
              "| Evaluation | Buildings | Accuracy | Macro-F1 | Correct / real labeled buildings | Share of real labeled buildings |", "|---|---:|---:|---:|---:|---:|"]
    lines.append(f"| Detector polygons matched to labeled real buildings | {det['buildings']} | {pct(det['accuracy'])} | {pct(det['macro_f1'])} | {result['both_detected_and_correct']} / {result['real_labeled_buildings']} | {pct(result['share_real_labeled_buildings_detected_and_correct'])} |")
    lines.append(f"| Classifier on real outlines | {real['buildings']} | {pct(real['accuracy'])} | {pct(real['macro_f1'])} | {real['correct']} / {real['buildings']} | {pct(real['accuracy'])} |")
    lines += ["", "### Confusion matrices", "", f"Class order: `{', '.join(LABELS)}`; rows are true labels and columns are predictions.", "",
              "**Detected polygons, matched buildings**", "", "```text", json.dumps(det["confusion_matrix"]), "```", "",
              "**Real-outline crops**", "", "```text", json.dumps(real["confusion_matrix"]), "```", "",
              "## Damage mix", "", "Shares are among all classifier predictions from detected polygons and all real labeled building outlines, respectively.", "",
              "| Class | Predicted detected polygons | Predicted share | Real labeled buildings | Real share |", "|---|---:|---:|---:|---:|"]
    mix = result["damage_mix"]
    for i, label in enumerate(LABELS):
        lines.append(f"| {label} | {mix['detected_polygon_predictions']['counts'][i]} | {pct(mix['detected_polygon_predictions']['shares'][i])} | {mix['real_labeled_outlines']['counts'][i]} | {pct(mix['real_labeled_outlines']['shares'][i])} |")
    lines += ["", "## What was not measured", "", "This report does not describe performance on the full test set; it uses only the saved sample. No test-set metrics beyond these selected scenes were measured.", "",
              f"SHA-256 checks for `best_model.pth`, `test_results.json`, and the official detector checkpoint matched before and after: **{result['integrity']['hashes_matched']}**.", ""]
    REPORT_PATH = ROOT / "E2E_TEST_REPORT.md"
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    if RESULTS_PATH.exists():
        print(RESULTS_PATH.read_text(encoding="utf-8"), flush=True)
    else:
        main()
