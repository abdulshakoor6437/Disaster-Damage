"""Validation-only evaluation of the official detector + frozen classifier."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import random
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

import dashboard
from building_detector import XView2Localizer

ROOT = Path(__file__).resolve().parent
VAL_PATH = ROOT / "outputs" / "val_split.json"
WEIGHTS = ROOT / "detector_weights"
REPORT_PATH = ROOT / "VALIDATION_E2E.md"
JSON_PATH = ROOT / "VALIDATION_E2E.json"
CLASSES = dashboard.CLASSES
THRESHOLDS = (0.35, 0.50, 0.65)
AREAS = (0.0, 32.0, 128.0)
GRID = [(threshold, area) for threshold in THRESHOLDS for area in AREAS]
DEFAULT = "official_argmax_no_area_filter"


def get_peak_rss_monitor():
    """Return a polling monitor for this process's Windows working set."""
    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    psapi = ctypes.WinDLL("Psapi.dll")
    kernel = ctypes.WinDLL("Kernel32.dll")
    fn = psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    fn.restype = wintypes.BOOL
    handle = kernel.GetCurrentProcess()
    peak = [0]

    def sample():
        counters = PMC()
        counters.cb = ctypes.sizeof(PMC)
        if fn(handle, ctypes.byref(counters), counters.cb):
            peak[0] = max(peak[0], int(counters.WorkingSetSize))

    stop = threading.Event()
    def loop():
        while not stop.wait(0.1):
            sample()
    sample()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return peak, stop, thread, sample


def normalize_poly(points):
    return [(float(x), float(y)) for x, y in points]


def wkt_points(wkt):
    rings, _ = dashboard.parse_wkt(wkt)
    return normalize_poly([p for ring in rings for p in ring]), rings


def bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_mask(points, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(points) >= 3:
        q = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [q], 1)
    return mask


def mask_from_rings(rings, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)
    contours = []
    for ring in rings:
        if len(ring) >= 3:
            contours.append(np.rint(np.asarray(ring, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2)))
    if contours:
        cv2.fillPoly(mask, contours, 1)
    return mask


def polygons_from_mask(mask, min_area=0.0):
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    found = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=(-1, -1))
    contours = found[0] if len(found) == 2 else found[1]
    out = []
    from simplification.cutil import simplify_coords_vwp
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        pts = contour.reshape(-1, 2)
        if len(pts) < 3:
            continue
        simplified = simplify_coords_vwp(pts, 0.3)
        if len(simplified) < 3:
            continue
        poly = [(float(x), float(y)) for x, y in simplified]
        poly.append(poly[0])
        out.append(poly)
    return out


def match_polygons(pred, truth, shape):
    height, width = shape
    def local_mask(points):
        x0 = max(0, int(np.floor(min(p[0] for p in points))))
        y0 = max(0, int(np.floor(min(p[1] for p in points))))
        x1 = min(width - 1, int(np.ceil(max(p[0] for p in points))))
        y1 = min(height - 1, int(np.ceil(max(p[1] for p in points))))
        if x1 < x0 or y1 < y0:
            return (x0, y0, x0 - 1, y0 - 1), np.zeros((0, 0), dtype=np.uint8)
        q = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
        q[:, 0] -= x0
        q[:, 1] -= y0
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
        if len(q) >= 3:
            cv2.fillPoly(mask, [q.reshape((-1, 1, 2))], 1)
        return (x0, y0, x1, y1), mask
    pmasks = [local_mask(p) for p in pred]
    tmasks = [local_mask(t) for t in truth]
    pb = [b for b, _ in pmasks]
    tb = [b for b, _ in tmasks]
    ious = np.zeros((len(pred), len(truth)), dtype=np.float32)
    for i, (a, (_, ma)) in enumerate(zip(pb, pmasks)):
        for j, (b, (_, mb)) in enumerate(zip(tb, tmasks)):
            if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
                continue
            ox0, oy0 = max(a[0], b[0]), max(a[1], b[1])
            ox1, oy1 = min(a[2], b[2]), min(a[3], b[3])
            sa = ma[oy0-a[1]:oy1-a[1]+1, ox0-a[0]:ox1-a[0]+1]
            sb = mb[oy0-b[1]:oy1-b[1]+1, ox0-b[0]:ox1-b[0]+1]
            inter = int(np.count_nonzero((sa != 0) & (sb != 0)))
            if inter:
                union = int(np.count_nonzero(ma)) + int(np.count_nonzero(mb)) - inter
                ious[i, j] = inter / union if union else 0.0
    matches = []
    if ious.size:
        rows, cols = linear_sum_assignment(-ious)
        matches = [(int(i), int(j), float(ious[i, j])) for i, j in zip(rows, cols) if ious[i, j] >= 0.50]
    return matches


def pixel_counts(pred_mask, truth_mask):
    pred = pred_mask.astype(bool)
    truth = truth_mask.astype(bool)
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    return tp, fp, fn


def fresh_stats():
    return {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0, "matched": 0, "iou_sum": 0.0}


def add_stats(stats, pred_mask, truth_mask, pred_polys, truth_polys, matches):
    tp, fp, fn = pixel_counts(pred_mask, truth_mask)
    stats["tp"] += tp
    stats["fp"] += fp
    stats["fn"] += fn
    stats["gt"] += len(truth_polys)
    stats["pred"] += len(pred_polys)
    stats["matched"] += len(matches)
    stats["iou_sum"] += sum(m[2] for m in matches)


def metrics(stats):
    precision = stats["matched"] / stats["pred"] if stats["pred"] else 0.0
    recall = stats["matched"] / stats["gt"] if stats["gt"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = 2 * stats["tp"] + stats["fp"] + stats["fn"]
    pixel_f1 = 2 * stats["tp"] / denom if denom else 0.0
    return {"pixel_f1": pixel_f1, "polygon_precision": precision, "polygon_recall": recall,
            "polygon_f1": f1, "ground_truth_polygons": stats["gt"], "predicted_polygons": stats["pred"],
            "matched_polygons": stats["matched"],
            "mean_matched_iou": stats["iou_sum"] / stats["matched"] if stats["matched"] else 0.0}


def class_metrics(confusion):
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    f1s = []
    for i in range(len(CLASSES)):
        tp = int(confusion[i, i])
        fp = int(confusion[:, i].sum()) - tp
        fn = int(confusion[i, :].sum()) - tp
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return {"buildings": total, "accuracy": correct / total if total else 0.0,
            "macro_f1": float(np.mean(f1s)), "correct": correct, "class_f1": f1s}


def class_predictions(model, pre, post, polygons):
    boxes = [bbox(p) for p in polygons]
    results = []
    for start in range(0, len(boxes), 128):
        batch_boxes = boxes[start:start + 128]
        a = np.stack([dashboard.crop_building(pre, b, dashboard.SIZE) for b in batch_boxes])
        b = np.stack([dashboard.crop_building(post, box, dashboard.SIZE) for box in batch_boxes])
        with torch.inference_mode():
            logits = model(dashboard.to_tensor(a), dashboard.to_tensor(b))
        results.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
    return results


def load_scene(rec):
    pre = Image.open(rec["pre"]).convert("RGB")
    post = Image.open(rec["post"]).convert("RGB")
    if pre.size != post.size:
        raise ValueError(f"Image-size mismatch: {rec['id']}")
    label_path = Path(rec["label"])
    payload = json.loads(label_path.read_text(encoding="utf-8-sig"))
    gt_polys, gt_rings, gt_labels = [], [], []
    for feature in payload.get("features", {}).get("xy", []):
        wkt = feature.get("wkt") if isinstance(feature, dict) else None
        if not isinstance(wkt, str):
            continue
        try:
            pts, rings = wkt_points(wkt)
        except (ValueError, TypeError):
            continue
        if len(pts) < 3:
            continue
        subtype = (feature.get("properties") or {}).get("subtype")
        gt_polys.append(pts)
        gt_rings.append(rings)
        gt_labels.append(dashboard.CLASS_TO_INDEX.get(subtype, -1))
    return pre, post, gt_polys, gt_rings, gt_labels


def stat_accumulator():
    return defaultdict(fresh_stats)


def detector_hashes():
    paths = [ROOT / "best_model.pth", ROOT / "test_results.json", WEIGHTS / "xview2_localization.h5"]
    out = {}
    import hashlib
    for path in paths:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        out[str(path.relative_to(ROOT))] = h.hexdigest()
    return out


def size_inventory():
    files = sorted((p for p in WEIGHTS.rglob("*") if p.is_file()), key=lambda p: str(p.relative_to(ROOT)).lower())
    return [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
             "mib": p.stat().st_size / (1024 ** 2)} for p in files]


def tracked_repo_size_excluding_test_dirs():
    raw = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    names = [x.decode("utf-8", "surrogateescape") for x in raw.split(b"\0") if x]
    excluded_segments = {"test", "tests", "test_images_labels_targets"}
    included = []
    for name in names:
        parts = [part.lower() for part in Path(name).parts]
        if any(part in excluded_segments for part in parts):
            continue
        path = ROOT / name
        if path.is_file():
            included.append((name, path.stat().st_size))
    return {"tracked_file_count_excluding_test_directories": len(included),
            "logical_bytes_excluding_test_directories": sum(size for _, size in included),
            "mib_excluding_test_directories": sum(size for _, size in included) / (1024 ** 2),
            "measurement_note": "Current logical sizes of git-tracked files, excluding paths inside test directories; excludes .git metadata and is not compressed Git transfer size."}


def main():
    before_hashes = detector_hashes()
    records = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    by_event = defaultdict(list)
    for rec in records:
        by_event[rec["event"]].append(rec)
    for event in by_event:
        by_event[event].sort(key=lambda r: r["id"])
    rng = random.Random(61123)
    balanced = []
    event_rank = {}
    for event in sorted(by_event):
        group = by_event[event]
        chosen = group if len(group) < 10 else sorted(rng.sample(group, 10), key=lambda r: r["id"])
        for rank, rec in enumerate(chosen):
            rec = dict(rec)
            rec["stratum_rank"] = rank
            rec["half"] = "even" if rank % 2 == 0 else "odd"
            balanced.append(rec)
            event_rank[rec["id"]] = rank
    balanced.sort(key=lambda r: (r["event"], r["id"]))

    peak, stop, thread, sample_memory = get_peak_rss_monitor()
    detector = XView2Localizer(WEIGHTS / "xview2_localization.h5", WEIGHTS / "xview2_mean.npy")
    score_fn = detector._score
    score_cache = {}
    active = [None]
    def capture_score(image):
        score = score_fn(image)
        if active[0] is not None:
            score_cache[active[0]] = score
        return score
    detector._score = capture_score

    speed_rows = []
    default_polys = {}
    for rec in balanced[:5]:
        pre = np.asarray(Image.open(rec["pre"]).convert("RGB"))
        active[0] = rec["id"]
        start = time.perf_counter()
        default_polys[rec["id"]] = detector.detect(pre)
        elapsed = time.perf_counter() - start
        speed_rows.append({"scene": rec["id"], "seconds": elapsed,
                           "width": int(pre.shape[1]), "height": int(pre.shape[0])})
        active[0] = None
        del pre
    avg_speed = sum(x["seconds"] for x in speed_rows) / len(speed_rows)
    projected_seconds = avg_speed * len(records)
    if projected_seconds > 90 * 60:
        eval_records = balanced
        sample_reason = (f"Projected full-validation detector time was {projected_seconds / 60:.1f} minutes, above 90 minutes. Used a unique, event-balanced sample of {len(eval_records)} scenes: 10 per event where available, and all 3 Guatemala-volcano scenes (that event has only 3 validation scenes).")
    else:
        eval_records = sorted(records, key=lambda r: (r["event"], r["id"]))
        for rec in eval_records:
            rec.setdefault("half", "even" if len([x for x in eval_records if x["event"] == rec["event"] and x["id"] < rec["id"]]) % 2 == 0 else "odd")
        sample_reason = f"Projected full-validation detector time was {projected_seconds / 60:.1f} minutes, within 90 minutes; used all {len(eval_records)} validation scenes."

    all_stats = stat_accumulator()
    half_stats = {"even": stat_accumulator(), "odd": stat_accumulator()}
    event_stats = defaultdict(stat_accumulator)
    default_all = fresh_stats()
    default_halves = {"even": fresh_stats(), "odd": fresh_stats()}
    default_events = defaultdict(fresh_stats)
    default_pixels_by_scene = {}
    default_poly_by_scene = {}

    for index, rec in enumerate(eval_records):
        pre, post, truth, gt_rings, gt_labels = load_scene(rec)
        width, height = pre.size
        scene = rec["id"]
        score = score_cache.pop(scene, None)
        if score is None:
            score = score_fn(np.asarray(pre))
        truth_mask = np.zeros((height, width), dtype=np.uint8)
        for rings in gt_rings:
            truth_mask |= mask_from_rings(rings, width, height)

        def process_config(key, mask, min_area=0.0, is_default=False):
            polys = default_polys[scene] if is_default and scene in default_polys else polygons_from_mask(mask, min_area)
            pred_mask = mask.astype(np.uint8) if is_default else np.zeros((height, width), dtype=np.uint8)
            if not is_default:
                for p in polys:
                    pred_mask |= polygon_mask(p, width, height)
            matches = match_polygons(polys, truth, (height, width))
            add_stats(all_stats[key], pred_mask, truth_mask, polys, truth, matches)
            event_stats[rec["event"]][key] if key in event_stats[rec["event"]] else None
            add_stats(event_stats[rec["event"]][key], pred_mask, truth_mask, polys, truth, matches)
            half = rec.get("half", "even")
            add_stats(half_stats[half][key], pred_mask, truth_mask, polys, truth, matches)
            return polys, pred_mask

        default_mask = (np.argmax(score, axis=0) == 1).astype(np.uint8)
        default_candidates = default_polys.get(scene)
        if default_candidates is None:
            default_candidates = polygons_from_mask(default_mask, 0.0)
            default_polys[scene] = default_candidates
        default_matches = match_polygons(default_candidates, truth, (height, width))
        add_stats(default_all, default_mask, truth_mask, default_candidates, truth, default_matches)
        add_stats(default_halves[rec.get("half", "even")], default_mask, truth_mask, default_candidates, truth, default_matches)
        add_stats(default_events[rec["event"]], default_mask, truth_mask, default_candidates, truth, default_matches)
        default_pixels_by_scene[scene] = default_mask
        default_poly_by_scene[scene] = default_candidates
        all_stats[DEFAULT]  # initialize default keys for uniform metrics output
        add_stats(all_stats[DEFAULT], default_mask, truth_mask, default_candidates, truth, default_matches)
        add_stats(half_stats[rec.get("half", "even")][DEFAULT], default_mask, truth_mask, default_candidates, truth, default_matches)
        add_stats(event_stats[rec["event"]][DEFAULT], default_mask, truth_mask, default_candidates, truth, default_matches)

        for threshold, min_area in GRID:
            key = f"p>={threshold:.2f}_area>={int(min_area)}"
            candidate_mask = (score[1] >= threshold).astype(np.uint8)
            process_config(key, candidate_mask, min_area, False)
        del score, truth_mask
        if (index + 1) % 10 == 0 or index + 1 == len(eval_records):
            print(f"evaluated localization {index + 1}/{len(eval_records)} scenes", flush=True)

    even_grid = []
    for threshold, area in GRID:
        key = f"p>={threshold:.2f}_area>={int(area)}"
        row = {"setting": key, **metrics(half_stats["even"][key])}
        even_grid.append(row)
    best_grid = max(even_grid, key=lambda r: (r["polygon_f1"], r["polygon_precision"], -r["predicted_polygons"]))
    selected_grid_key = best_grid["setting"]
    confirm_default = metrics(default_halves["odd"])
    confirm_candidate = metrics(half_stats["odd"][selected_grid_key])
    kept_grid = confirm_candidate["polygon_f1"] > confirm_default["polygon_f1"]
    selected_key = selected_grid_key if kept_grid else DEFAULT
    selected_params = None
    if kept_grid:
        tpart, apart = selected_grid_key.split("_area>=")
        selected_params = {"probability_threshold": float(tpart.split(">=")[1]), "minimum_polygon_area_px2": float(apart)}

    # Obtain final kept post-processing polygons for every evaluated scene.
    if selected_key == DEFAULT:
        final_polys = default_poly_by_scene
        final_masks = default_pixels_by_scene
    else:
        threshold = selected_params["probability_threshold"]
        area = selected_params["minimum_polygon_area_px2"]
        final_polys, final_masks = {}, {}
        for index, rec in enumerate(eval_records):
            pre = np.asarray(Image.open(rec["pre"]).convert("RGB"))
            score = score_fn(pre)
            mask = (score[1] >= threshold).astype(np.uint8)
            polys = polygons_from_mask(mask, area)
            final_polys[rec["id"]] = polys
            # Pixel metrics use the deployed contour union, consistent with polygon post-processing.
            union = np.zeros_like(mask)
            for poly in polys:
                union |= polygon_mask(poly, mask.shape[1], mask.shape[0])
            final_masks[rec["id"]] = union
            if (index + 1) % 10 == 0 or index + 1 == len(eval_records):
                print(f"final detector pass {index + 1}/{len(eval_records)} scenes", flush=True)

    # End-to-end damage predictions and supplied-outline comparison.
    model = dashboard.load_model()
    confusion_detected = np.zeros((4, 4), dtype=np.int64)
    confusion_real = np.zeros((4, 4), dtype=np.int64)
    end_to_end_per_event = defaultdict(lambda: {"real_labeled": 0, "both_correct": 0,
                                                 "matched_labeled": 0, "matched_correct": 0,
                                                 "detected_polygons": 0})
    all_real_labeled = all_both_correct = 0
    e2e_scene_rows = []
    for index, rec in enumerate(eval_records):
        pre, post, truth, gt_rings, gt_labels = load_scene(rec)
        scene = rec["id"]
        pred_polys = final_polys[scene]
        pred_classes = class_predictions(model, pre, post, pred_polys)
        real_indices = [i for i, label in enumerate(gt_labels) if label >= 0]
        real_polys = [truth[i] for i in real_indices]
        real_labels = [gt_labels[i] for i in real_indices]
        real_classes_pred = class_predictions(model, pre, post, real_polys)
        for true_label, predicted in zip(real_labels, real_classes_pred):
            confusion_real[true_label, predicted] += 1
        matches = match_polygons(pred_polys, truth, (pre.height, pre.width))
        correct = 0
        matched_labeled = 0
        for pred_i, gt_i, _iou in matches:
            label = gt_labels[gt_i]
            if label < 0:
                continue
            matched_labeled += 1
            predicted = pred_classes[pred_i]
            confusion_detected[label, predicted] += 1
            if predicted == label:
                correct += 1
        nreal = len(real_indices)
        all_real_labeled += nreal
        all_both_correct += correct
        row = end_to_end_per_event[rec["event"]]
        row["real_labeled"] += nreal
        row["both_correct"] += correct
        row["matched_labeled"] += matched_labeled
        row["matched_correct"] += correct
        row["detected_polygons"] += len(pred_polys)
        e2e_scene_rows.append({"scene": scene, "event": rec["event"], "real_labeled_buildings": nreal,
                               "detected_polygons": len(pred_polys), "matched_labeled_buildings": matched_labeled,
                               "both_detected_and_correct": correct})
        if (index + 1) % 10 == 0 or index + 1 == len(eval_records):
            print(f"end-to-end classifier {index + 1}/{len(eval_records)} scenes", flush=True)

    end_detected_metrics = class_metrics(confusion_detected)
    real_metrics = class_metrics(confusion_real)
    final_localization = metrics(all_stats[selected_key])
    default_localization = metrics(all_stats[DEFAULT])
    per_event = {}
    for event in sorted(by_event):
        stats = event_stats[event][selected_key]
        per_event[event] = metrics(stats)
    postprocess_confirmation = {
        "even_search_best": {"setting": selected_grid_key, **best_grid},
        "odd_confirmation_default": confirm_default,
        "odd_confirmation_candidate": {"setting": selected_grid_key, **confirm_candidate},
        "candidate_kept": kept_grid,
        "retained_setting": selected_key,
        "grid_search_even_all_settings": even_grid,
        "splitting_merged_blobs": {"searched": False, "reason": "The current detector does not implement merged-blob splitting."},
    }
    report = {
        "evaluation_only": True,
        "training_performed": False,
        "dataset": {"source": "outputs/val_split.json", "available_scenes": len(records),
                    "evaluated_scenes": len(eval_records), "sample_selection": sample_reason,
                    "event_counts_available": dict(Counter(r["event"] for r in records)),
                    "event_counts_evaluated": dict(Counter(r["event"] for r in eval_records))},
        "speed": {"device": "CPU", "timed_scenes": speed_rows, "average_detector_seconds_per_scene": avg_speed,
                  "projected_seconds_for_all_420": projected_seconds, "projected_minutes_for_all_420": projected_seconds / 60,
                  "peak_process_working_set_bytes": peak[0], "peak_process_working_set_mib": peak[0] / (1024 ** 2),
                  "memory_measurement": "Windows process working-set peak sampled every 100 ms."},
        "localization_default": default_localization,
        "localization_retained_setting": {"setting": selected_key, "parameters": selected_params,
                                           "overall": final_localization, "per_event": per_event},
        "postprocessing_search": postprocess_confirmation,
        "end_to_end": {"labels": CLASSES, "detected_and_matched": end_detected_metrics,
                       "detected_and_matched_confusion_matrix": confusion_detected.tolist(),
                       "share_real_buildings_detected_and_correct": all_both_correct / all_real_labeled if all_real_labeled else 0.0,
                       "real_outline_classifier": real_metrics,
                       "real_outline_confusion_matrix": confusion_real.tolist(),
                       "per_event": {event: {**vals, "share_detected_and_correct": vals["both_correct"] / vals["real_labeled"] if vals["real_labeled"] else 0.0}
                                     for event, vals in sorted(end_to_end_per_event.items())},
                       "scenes": e2e_scene_rows},
        "file_sizes": {"detector_weights_files": size_inventory(), "tracked_repository": tracked_repo_size_excluding_test_dirs()},
        "unchanged_sha256": {"before": before_hashes, "after": detector_hashes()},
    }
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    stop.set()
    thread.join(timeout=2)
    sample_memory()
    report["speed"]["peak_process_working_set_bytes"] = peak[0]
    report["speed"]["peak_process_working_set_mib"] = peak[0] / (1024 ** 2)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)
    print(json.dumps({"speed": report["speed"], "localization": report["localization_retained_setting"],
                      "postprocessing": report["postprocessing_search"], "end_to_end": report["end_to_end"],
                      "file_sizes": report["file_sizes"], "hashes_unchanged": before_hashes == report["unchanged_sha256"]["after"]}, indent=2), flush=True)


def pct(x):
    return f"{100*x:.2f}%"


def write_markdown(r):
    speed = r["speed"]
    loc = r["localization_retained_setting"]
    e2e = r["end_to_end"]
    lines = [
        "# End-to-End Validation Evaluation",
        "",
        "## Scope and safeguards",
        "",
        "Evaluation only. No training or fine-tuning was run. The test folder was not opened or used. The frozen classifier (`best_model.pth`) and official xView2 detector checkpoint were read-only; `test_results.json` was not changed. No Git push was performed.",
        "",
        "The official detector was probably trained on xBD training images, so validation results may be optimistic.",
        "",
        "## Scenes and runtime",
        "",
        r["dataset"]["sample_selection"],
        "",
        f"All {r['dataset']['available_scenes']} scenes are listed in `outputs/val_split.json`; the report evaluated {r['dataset']['evaluated_scenes']} scenes.",
        "",
        f"Average official detector time on the five timed 1024×1024 scenes: **{speed['average_detector_seconds_per_scene']:.2f} seconds per scene**. Projected time for all 420 scenes: **{speed['projected_minutes_for_all_420']:.1f} minutes**.",
        f"Measured peak process working set: **{speed['peak_process_working_set_mib']:.1f} MiB** (Windows working set sampled every 100 ms).",
        "",
        "| Timed scene | Size | Detector seconds |",
        "|---|---:|---:|",
    ]
    for row in speed["timed_scenes"]:
        lines.append(f"| {row['scene']} | {row['width']}×{row['height']} | {row['seconds']:.2f} |")
    lines += ["", "## Localization", "",
              "Metrics pool building pixels across scenes. Polygon matches are one-to-one Hungarian assignments with mask IoU ≥ 0.50.", "",
              f"Retained post-processing setting: `{loc['setting']}`" + (f" (`p ≥ {loc['parameters']['probability_threshold']:.2f}`, minimum area {loc['parameters']['minimum_polygon_area_px2']:.0f} px²)." if loc['parameters'] else " (the official argmax mask, with no area filter)."),
              "", "| Event | Scenes | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | GT polygons | Predictions | Matches |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    evaluated_counts = r["dataset"]["event_counts_evaluated"]
    for event, m in loc["per_event"].items():
        lines.append(f"| {event} | {evaluated_counts.get(event, 0)} | {pct(m['pixel_f1'])} | {pct(m['polygon_precision'])} | {pct(m['polygon_recall'])} | {pct(m['polygon_f1'])} | {m['ground_truth_polygons']} | {m['predicted_polygons']} | {m['matched_polygons']} |")
    m = loc["overall"]
    lines.append(f"| **Overall** | **{r['dataset']['evaluated_scenes']}** | **{pct(m['pixel_f1'])}** | **{pct(m['polygon_precision'])}** | **{pct(m['polygon_recall'])}** | **{pct(m['polygon_f1'])}** | **{m['ground_truth_polygons']}** | **{m['predicted_polygons']}** | **{m['matched_polygons']}** |")
    pp = r["postprocessing_search"]
    lines += ["", "## Post-processing search", "",
              "Searched building-probability thresholds 0.35, 0.50, and 0.65 with minimum contour areas 0, 32, and 128 px² on the even half. Merged-blob splitting was not searched because it is not implemented in the current detector.",
              "", "| Even-half setting | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |", "|---|---:|---:|---:|---:|"]
    for row in pp["grid_search_even_all_settings"]:
        lines.append(f"| {row['setting']} | {pct(row['pixel_f1'])} | {pct(row['polygon_precision'])} | {pct(row['polygon_recall'])} | {pct(row['polygon_f1'])} |")
    lines += ["", "| Odd-half confirmation | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |", "|---|---:|---:|---:|---:|"]
    for name, row in [("Default", pp["odd_confirmation_default"]), (f"Best even-half candidate: {pp['even_search_best']['setting']}", pp["odd_confirmation_candidate"])]:
        lines.append(f"| {name} | {pct(row['pixel_f1'])} | {pct(row['polygon_precision'])} | {pct(row['polygon_recall'])} | {pct(row['polygon_f1'])} |")
    lines.append("")
    lines.append("Candidate kept after confirmation: **{}**. Retained setting: `{}`.".format("yes" if pp["candidate_kept"] else "no", pp["retained_setting"]))
    lines += ["", "## End-to-end damage classification", "",
              "Detected polygons were cropped from both pre- and post-disaster images using the dashboard's exact 64×64 crop and ImageNet normalization code. Detected polygons were matched to real outlines at mask IoU ≥ 0.50, one-to-one. Macro-F1 averages the four damage-class F1 values, assigning zero to a class with no true or predicted samples.",
              "", "| Input to frozen classifier | Buildings scored | Accuracy | Macro-F1 | Correct / real labeled buildings | Share of real labeled buildings |", "|---|---:|---:|---:|---:|---:|"]
    d = e2e["detected_and_matched"]
    lines.append(f"| Detector polygons, among matched labeled buildings | {d['buildings']} | {pct(d['accuracy'])} | {pct(d['macro_f1'])} | {e2e['share_real_buildings_detected_and_correct']:.0f} / {sum(x['real_labeled_buildings'] for x in e2e['scenes'])} | {pct(e2e['share_real_buildings_detected_and_correct'])} |")
    q = e2e["real_outline_classifier"]
    lines.append(f"| Real outlines from same scenes | {q['buildings']} | {pct(q['accuracy'])} | {pct(q['macro_f1'])} | {q['correct']} / {q['buildings']} | {pct(q['accuracy'])} |")
    lines += ["", "### Confusion matrices", "", "Rows are true labels; columns are predicted labels. Class order: `no-damage`, `minor-damage`, `major-damage`, `destroyed`.", "",
              "**Detected polygons that matched a labeled real building**", "", "```text", json.dumps(e2e["detected_and_matched_confusion_matrix"]), "```", "",
              "**Real-outline crops**", "", "```text", json.dumps(e2e["real_outline_confusion_matrix"]), "```", "",
              "## File sizes", "", "Every file found under `detector_weights/` (recursive):", "", "| File | Bytes | MiB |", "|---|---:|---:|"]
    for row in r["file_sizes"]["detector_weights_files"]:
        lines.append(f"| `{row['path']}` | {row['bytes']} | {row['mib']:.2f} |")
    repo = r["file_sizes"]["tracked_repository"]
    lines += ["", f"Tracked repository content excluding paths inside test directories: **{repo['logical_bytes_excluding_test_directories']} bytes ({repo['mib_excluding_test_directories']:.2f} MiB)** across {repo['tracked_file_count_excluding_test_directories']} tracked files. This is a logical, uncompressed size; it excludes `.git` metadata and is not Git's compressed transfer size. Untracked files are not counted.", "",
              "Candidate `.npz` checkpoints match the existing `.gitignore` rule `*.npz` (verified with `git check-ignore`). No `.gitignore` change was needed.", "",
              "## Integrity", "",
              f"SHA-256 checks before and after evaluation matched for `best_model.pth`, `test_results.json`, and `detector_weights/xview2_localization.h5`: **{r['unchanged_sha256']['before'] == r['unchanged_sha256']['after']}**.", "",
              "No test folder files were opened or used. No Git push was performed.", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
