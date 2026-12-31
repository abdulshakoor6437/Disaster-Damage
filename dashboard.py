from __future__ import annotations

import io
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, UnidentifiedImageError
from torchvision import models


ROOT = Path(__file__).resolve().parent
SAMPLE_DATA = ROOT / "sample_data"
DEFAULT_DATA = str(
    SAMPLE_DATA
    if SAMPLE_DATA.is_dir()
    else Path.home() / "Downloads" / "test_images_labels_targets" / "test"
)
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 64


class SiameseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        encoder = models.resnet18(weights=None)
        encoder.fc = nn.Identity()
        self.enc = encoder
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        fa, fb = self.enc(a), self.enc(b)
        return self.head(torch.cat([fa, fb, (fa - fb).abs()], 1))


@st.cache_resource
def load_model() -> SiameseNet:
    model = SiameseNet()
    model.load_state_dict(torch.load(str(ROOT / "best_model.pth"), map_location="cpu"))
    model.eval()
    return model


@st.cache_data
def load_prior() -> list[float] | None:
    path = ROOT / "calib.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    prior = payload.get("prior")
    if not isinstance(prior, list) or len(prior) != len(CLASSES):
        raise ValueError("calib.json must contain a four-value 'prior' list.")
    if any(not isinstance(value, (int, float)) or value <= 0 for value in prior):
        raise ValueError("Every value in calib.json 'prior' must be positive.")
    return [float(value) for value in prior]


def parse_wkt(wkt: str) -> tuple[list[list[tuple[float, float]]], tuple[float, float, float, float]]:
    number_pattern = r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)"
    rings: list[list[tuple[float, float]]] = []
    for group in re.findall(r"\(([^()]*)\)", wkt):
        points = [(float(x), float(y)) for x, y in re.findall(number_pattern, group)]
        if points:
            rings.append(points)
    if not rings:
        points = [(float(x), float(y)) for x, y in re.findall(number_pattern, wkt)]
        if points:
            rings = [points]
    all_points = [point for ring in rings for point in ring]
    if not all_points:
        raise ValueError(f"Could not parse a building polygon: {wkt[:80]}")
    xs, ys = zip(*all_points)
    return rings, (min(xs), min(ys), max(xs), max(ys))


def crop_building(image: Image.Image, box: tuple[float, float, float, float], size: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) * 0.75, 16)
    cropped = image.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    return np.asarray(cropped.resize((size, size), Image.Resampling.BILINEAR))


def to_tensor(images: np.ndarray) -> torch.Tensor:
    normalized = (images.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(0, 3, 1, 2)))


def parse_xbd_json(raw: bytes) -> tuple[list[list[list[tuple[float, float]]]], list[int]]:
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The building outlines JSON is invalid or cannot be parsed.") from exc
    features = payload.get("features", {}) if isinstance(payload, dict) else {}
    xy = features.get("xy") if isinstance(features, dict) else None
    if not isinstance(xy, list) or not xy:
        lng_lat = features.get("lng_lat") if isinstance(features, dict) else None
        if isinstance(lng_lat, list) and lng_lat:
            raise ValueError("This JSON contains only lng_lat coordinates. Pixel-coordinate building outlines are required.")
        raise ValueError("The JSON does not contain features.xy pixel-coordinate building polygons.")
    polygon_points, labels = [], []
    for feature in xy:
        if not isinstance(feature, dict) or not isinstance(feature.get("wkt"), str):
            continue
        try:
            rings, _ = parse_wkt(feature["wkt"])
        except (ValueError, TypeError):
            continue
        polygon_points.append(rings)
        subtype = (feature.get("properties") or {}).get("subtype")
        labels.append(CLASS_TO_INDEX.get(subtype, -1))
    if not polygon_points:
        raise ValueError("No valid pixel-coordinate building polygons were found in features.xy.")
    return polygon_points, labels


@st.cache_data(show_spinner="Predicting buildings in this scene...", max_entries=8)
def predict_from_bytes(pre_bytes: bytes, post_bytes: bytes, polygon_points: tuple, real_labels: tuple[int, ...]) -> dict:
    pre = Image.open(io.BytesIO(pre_bytes)).convert("RGB")
    post = Image.open(io.BytesIO(post_bytes)).convert("RGB")
    if pre.size != post.size:
        raise ValueError("Pre- and post-disaster images must have the same dimensions.")
    buildings = []
    for rings, real_label in zip(polygon_points, real_labels):
        all_points = [point for ring in rings for point in ring]
        xs, ys = zip(*all_points)
        box = (min(xs), min(ys), max(xs), max(ys))
        buildings.append({"rings": rings, "box": box,
                          "centroid_x": (box[0] + box[2]) / 2,
                          "centroid_y": (box[1] + box[3]) / 2,
                          "real_label": real_label})
    log_probs = np.empty((len(buildings), len(CLASSES)), dtype=np.float32)
    model = load_model()
    for start in range(0, len(buildings), 128):
        batch = buildings[start : start + 128]
        pre_crops = np.stack([crop_building(pre, item["box"], SIZE) for item in batch])
        post_crops = np.stack([crop_building(post, item["box"], SIZE) for item in batch])
        with torch.inference_mode():
            logits = model(to_tensor(pre_crops), to_tensor(post_crops))
            log_probs[start : start + len(batch)] = torch.log_softmax(logits, dim=1).numpy()

    return {
        "buildings": buildings,
        "log_probs": log_probs,
        "pre_image": np.asarray(pre),
        "post_image": np.asarray(post),
    }


@st.cache_data(show_spinner="Loading sample scene...", max_entries=8)
def predict_scene(data_dir: str, scene: str) -> dict:
    base = Path(data_dir)
    label_path = base / "labels" / f"{scene}_post_disaster.json"
    with label_path.open(encoding="utf-8") as file:
        polygon_points, labels = parse_xbd_json(file.read().encode("utf-8"))
    image_dir = base / "images"
    pre_bytes = (image_dir / f"{scene}_pre_disaster.png").read_bytes()
    post_bytes = (image_dir / f"{scene}_post_disaster.png").read_bytes()
    return predict_from_bytes(pre_bytes, post_bytes, tuple(tuple(rings) for rings in polygon_points), tuple(labels))


@st.cache_resource
def load_detector():
    if not detector_is_available():
        raise RuntimeError("Automatic building detection is only available in the local version.")
    from building_detector import XView2Localizer

    return XView2Localizer(ROOT / "detector_weights" / "xview2_localization.h5",
                           ROOT / "detector_weights" / "xview2_mean.npy")


def detector_is_available() -> bool:
    """Check optional detector assets and dependencies without importing them."""
    if os.environ.get("DAMAGE_DASHBOARD_HIDE_DETECTOR", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    weights = ROOT / "detector_weights"
    if not (weights / "xview2_localization.h5").is_file() or not (weights / "xview2_mean.npy").is_file():
        return False
    for package in ("cv2", "chainer", "simplification"):
        try:
            if importlib.util.find_spec(package) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


@st.cache_data(show_spinner="Detecting building outlines on CPU...", max_entries=4)
def detect_buildings(pre_bytes: bytes) -> list[list[tuple[float, float]]]:
    pre = Image.open(io.BytesIO(pre_bytes)).convert("RGB")
    return load_detector().detect(np.asarray(pre))


def score_scene(result: dict, tau: float, prior: list[float] | None) -> np.ndarray:
    log_probs = result["log_probs"]
    if tau <= 0 or prior is None:
        scores = log_probs
    else:
        scores = log_probs + tau * np.log(np.asarray(prior, dtype=np.float32))[None, :]
    shifted = scores - scores.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def severity_label(damaged_share: float) -> tuple[str, str]:
    if damaged_share < 0.10:
        return "Low", "#2ecc71"
    if damaged_share < 0.30:
        return "Moderate", "#f1c40f"
    if damaged_share < 0.60:
        return "Severe", "#e67e22"
    return "Critical", "#e74c3c"


def metric_card(title: str, value: str, color: str = "#ffffff", note: str | None = None) -> None:
    st.markdown(
        f"""
        <div style="background:#1b1b1f;padding:14px 16px;border-radius:9px;margin-bottom:10px">
          <div style="font-size:13px;color:#a6a6ad">{title}</div>
          <div style="font-size:27px;font-weight:700;color:{color};margin-top:4px">{value}</div>
          {f'<div style="font-size:11px;color:#a6a6ad;margin-top:3px">{note}</div>' if note else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def make_map(
    image_array: np.ndarray,
    buildings: list[dict],
    predictions: np.ndarray,
    selected_classes: set[int],
    view: str,
    threshold: float,
) -> Image.Image:
    base = Image.fromarray(image_array).convert("RGBA")
    fill_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    fill_draw = ImageDraw.Draw(fill_layer)
    outline_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    outline_draw = ImageDraw.Draw(outline_layer)
    for index, building in enumerate(buildings):
        predicted = int(predictions[index].argmax())
        if predicted not in selected_classes:
            continue
        if view == "Real labels":
            class_index = building["real_label"]
            color = COLORS[class_index] if class_index >= 0 else "#808080"
        else:
            class_index = predicted
            color = COLORS[class_index]
        rgb = tuple(int(color[position : position + 2], 16) for position in (1, 3, 5))
        confidence = float(predictions[index].max())
        outline = (255, 255, 255, 255) if view == "Uncertain buildings" and confidence < threshold else (*rgb, 255)
        for ring in building["rings"]:
            points = [(int(x), int(y)) for x, y in ring]
            if len(points) < 3:
                continue
            fill_draw.polygon(points, fill=(*rgb, 110))
            outline_draw.polygon(points, outline=outline, width=2)
    return Image.alpha_composite(Image.alpha_composite(base, fill_layer), outline_layer).convert("RGB")


def make_detection_map(image_array: np.ndarray, buildings: list[dict]) -> Image.Image:
    image = Image.fromarray(image_array).convert("RGB")
    draw = ImageDraw.Draw(image)
    for building in buildings:
        for ring in building["rings"]:
            points = [(int(x), int(y)) for x, y in ring]
            if len(points) >= 3:
                draw.polygon(points, outline="#00e5ff", width=3)
    return image


def dataframe_for_scene(result: dict, predictions: np.ndarray) -> pd.DataFrame:
    rows = []
    for index, building in enumerate(result["buildings"]):
        probability = predictions[index]
        predicted = int(probability.argmax())
        rows.append(
            {
                "building_id": index + 1,
                "centroid_x": building["centroid_x"],
                "centroid_y": building["centroid_y"],
                "predicted_class": CLASSES[predicted],
                "confidence": float(probability[predicted]),
                "prob_no_damage": float(probability[0]),
                "prob_minor": float(probability[1]),
                "prob_major": float(probability[2]),
                "prob_destroyed": float(probability[3]),
                "real_label": CLASSES[building["real_label"]] if building["real_label"] >= 0 else "n/a",
            }
        )
    return pd.DataFrame(rows)


def plotly_layout(fig: go.Figure, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1b1b1f",
        plot_bgcolor="#1b1b1f",
        title=title,
        margin=dict(l=12, r=12, t=48 if title else 16, b=14),
    )
    return fig


def counts_by_class(indices: list[int] | np.ndarray) -> list[int]:
    values = np.asarray(indices, dtype=int)
    return [int(np.sum(values == class_index)) for class_index in range(4)]


def known_label_metrics(buildings: list[dict], predicted: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    known = [(building["real_label"], int(predicted[index].argmax()))
             for index, building in enumerate(buildings) if building["real_label"] >= 0]
    matrix = np.zeros((4, 4), dtype=int)
    for real, guess in known:
        matrix[real, guess] += 1
    rows = []
    for class_index, name in enumerate(CLASSES):
        true_count = int(matrix[class_index, :].sum())
        predicted_count = int(matrix[:, class_index].sum())
        recall = matrix[class_index, class_index] / true_count if true_count else None
        precision = matrix[class_index, class_index] / predicted_count if predicted_count else None
        rows.append(
            {
                "class": name,
                "precision": f"{precision:.1%}" if precision is not None else "n/a",
                "recall": f"{recall:.1%}" if recall is not None else "n/a",
            }
        )
    return matrix, pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="xBD Building Damage Assessment", layout="wide")
    st.markdown(
        "<h1 style='margin-bottom:0.2rem'>xBD Building Damage Assessment</h1>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        source = st.radio("Data source", ["Sample scenes", "Upload my own scene"], index=0)
        data_path = Path(st.text_input("Data folder", DEFAULT_DATA)) if source == "Sample scenes" else None
        scene = "Uploaded scene"
        event_scenes = []
        event = ""
        upload_inputs = None
        uploaded_labels = []
        automatic_detection = False
        if source == "Sample scenes":
            label_folder = data_path / "labels"
            label_files = sorted(label_folder.glob("*_post_disaster.json")) if label_folder.exists() else []
            if not label_files:
                st.error(f"No *_post_disaster.json labels found in {label_folder}")
                st.stop()
            scenes = [path.name.removesuffix("_post_disaster.json") for path in label_files]
            events = sorted({item.split("_", 1)[0] for item in scenes})
            event = st.selectbox("Disaster event", events)
            event_scenes = [item for item in scenes if item.split("_", 1)[0] == event]
            scene = st.selectbox("Scene", event_scenes)
        else:
            detector_available = detector_is_available()
            outline_options = ["Upload xBD JSON"]
            if detector_available:
                outline_options.append("Automatic detection")
            outline_source = st.radio(
                "Building outlines",
                outline_options,
                key="outline_source",
            )
            automatic_detection = outline_source == "Automatic detection"
            if not detector_available:
                st.info("Automatic building detection is only available in the local version.")
            if automatic_detection:
                st.warning("Automatic detection finds roughly 4 in 10 buildings on average (validation sample), and fewer in dense areas, so building counts are undercounts. Damage percentages are more reliable than counts.")
            pre_file = st.file_uploader("Pre-disaster image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="upload_pre")
            post_file = st.file_uploader("Post-disaster image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="upload_post")
            json_file = None if automatic_detection else st.file_uploader("Building outlines", type=["json"], key="upload_json")
            if automatic_detection:
                st.caption("The xView2 localization model proposes building outlines; the Siamese classifier scores damage for each detected polygon.")
            else:
                st.caption("The model rates the damage of the outlined buildings. It does not find buildings by itself.")
            if pre_file and post_file and (automatic_detection or json_file):
                try:
                    pre_bytes, post_bytes = pre_file.getvalue(), post_file.getvalue()
                    with Image.open(io.BytesIO(pre_bytes)) as check_pre, Image.open(io.BytesIO(post_bytes)) as check_post:
                        if check_pre.size != check_post.size:
                            st.error("Pre- and post-disaster images must have the same dimensions.")
                            st.stop()
                        image_size = check_pre.size
                    if automatic_detection:
                        try:
                            detected_polygons = detect_buildings(pre_bytes)
                        except Exception:
                            st.info("Automatic building detection is only available in the local version.")
                            st.stop()
                        if not detected_polygons:
                            st.error("Automatic building detection returned no valid polygons for this image.")
                            st.stop()
                        polygon_points = [[polygon] for polygon in detected_polygons]
                        uploaded_labels = [-1] * len(polygon_points)
                    else:
                        polygon_points, uploaded_labels = parse_xbd_json(json_file.getvalue())
                    upload_inputs = (pre_bytes, post_bytes, polygon_points, uploaded_labels)
                    scene = Path(pre_file.name).stem.removesuffix("_pre_disaster")
                    if image_size != (1024, 1024):
                        st.warning("The model was trained on 1024x1024 xBD images (about 0.5 m per pixel); other sizes or sources may give unreliable results.")
                except (ValueError, OSError, UnidentifiedImageError) as exc:
                    st.error(str(exc) if isinstance(exc, ValueError) else "The uploaded image could not be opened. Use a valid PNG, JPG, or TIFF image.")
                    st.stop()
        map_options = ["Prediction", "Post-disaster", "Pre-disaster", "Side by side (pre | prediction)", "Uncertain buildings"]
        if source == "Sample scenes" or any(label >= 0 for label in uploaded_labels):
            map_options.insert(1, "Real labels")
        if automatic_detection:
            map_options.insert(1, "Detected buildings")
        map_view = st.radio("Map view", map_options)
        selected_names = st.multiselect("Show damage classes", CLASSES, default=CLASSES)
        confidence_threshold = st.slider("Confidence threshold", 0.40, 0.95, 0.60, 0.05)
        prior = load_prior()
        tau = 0.0
        if prior is not None:
            tau = st.slider("False-alarm correction", 0.0, 1.5, 0.0, 0.25)

    if source == "Sample scenes":
        result = predict_scene(str(data_path.resolve()), scene)
    else:
        if upload_inputs is None:
            required = "both disaster images" if automatic_detection else "both disaster images and one xBD building-outline JSON"
            st.info(f"Upload {required} to run predictions.")
            st.stop()
        pre_bytes, post_bytes, polygon_points, uploaded_labels = upload_inputs
        result = predict_from_bytes(pre_bytes, post_bytes, tuple(tuple(rings) for rings in polygon_points), tuple(uploaded_labels))
    buildings = result["buildings"]
    if not buildings:
        st.info("This scene has no buildings.")
        st.stop()

    probabilities = score_scene(result, tau, prior)
    predicted_classes = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    selected_classes = {CLASS_TO_INDEX[name] for name in selected_names}
    filtered_indices = [i for i, class_index in enumerate(predicted_classes) if class_index in selected_classes]
    filtered_predictions = predicted_classes[filtered_indices]
    damaged_count = int(np.isin(filtered_predictions, [1, 2, 3]).sum())
    undamaged_count = int((filtered_predictions == 0).sum())
    destroyed_count = int((filtered_predictions == 3).sum())
    matched = [
        i for i in filtered_indices
        if buildings[i]["real_label"] >= 0
    ]
    has_real_labels = any(building["real_label"] >= 0 for building in buildings)
    match_rate = (
        sum(predicted_classes[i] == buildings[i]["real_label"] for i in matched) / len(matched)
        if matched else None
    )
    damaged_share = damaged_count / len(filtered_indices) if filtered_indices else 0.0
    severity, severity_color = severity_label(damaged_share)
    uncertain_count = sum(confidences[i] < confidence_threshold for i in filtered_indices)
    scene_table = dataframe_for_scene(result, probabilities)
    scene_table_csv = scene_table.to_csv(index=False).encode("utf-8")

    scene_tab, inspector_tab, event_tab, report_tab = st.tabs(
        ["Scene dashboard", "Building inspector", "Event summary", "Model report"]
    )

    with scene_tab:
        left, center, right = st.columns([1, 3, 1.6], gap="medium")
        with left:
            metric_card("Damaged buildings", f"{damaged_count:,}", "#e74c3c")
            metric_card("Undamaged buildings", f"{undamaged_count:,}", "#2ecc71")
            metric_card("Destroyed buildings", f"{destroyed_count:,}", "#e74c3c")
            metric_card("Match with real labels", f"{match_rate:.1%}" if match_rate is not None else "n/a")
            metric_card("Damaged share", f"{damaged_share:.1%}")
            metric_card("Scene severity", severity, severity_color)
            st.caption("Simple demo rule, not an official scale.")
            metric_card("Uncertain buildings", f"{uncertain_count:,}", "#ffffff")
        with center:
            st.subheader(scene.replace("_", " "))
            post_image = Image.fromarray(result["post_image"])
            if map_view == "Detected buildings":
                map_image = make_detection_map(result["pre_image"], buildings)
                st.image(map_image, caption=f"Detected building outlines ({len(buildings)})")
            elif map_view in ("Post-disaster", "Pre-disaster"):
                image = result["post_image"] if map_view == "Post-disaster" else result["pre_image"]
                map_image = Image.fromarray(image)
                st.image(map_image, caption=map_view)
            elif map_view == "Side by side (pre | prediction)":
                pred_image = make_map(
                    result["post_image"], buildings, probabilities, selected_classes, "Prediction",
                    confidence_threshold,
                )
                pre_image = Image.fromarray(result["pre_image"])
                width, height = pre_image.size
                pred_image = pred_image.resize((width, height))
                combined = Image.new("RGB", (width * 2, height))
                combined.paste(pre_image, (0, 0))
                combined.paste(pred_image, (width, 0))
                map_image = combined
                map_col1, map_col2 = st.columns(2)
                with map_col1:
                    st.image(pre_image, caption="Pre-disaster")
                with map_col2:
                    st.image(pred_image, caption="Prediction")
            else:
                map_image = make_map(
                    result["post_image"], buildings, probabilities, selected_classes,
                    map_view, confidence_threshold,
                )
                st.image(map_image, caption=map_view)
            buffer = io.BytesIO()
            map_image.save(buffer, format="PNG")
            st.download_button(
                "Download map (PNG)",
                data=buffer.getvalue(),
                file_name=f"{scene}_{map_view.lower().replace(' ', '_')}.png",
                mime="image/png",
            )
        with right:
            class_counts = counts_by_class(filtered_predictions)
            donut = go.Figure(
                go.Pie(
                    labels=CLASSES,
                    values=class_counts,
                    hole=0.62,
                    marker=dict(colors=COLORS),
                    textinfo="label+percent",
                )
            )
            st.plotly_chart(plotly_layout(donut, "Predicted class share"))
            if has_real_labels:
                real_counts = counts_by_class(
                    [buildings[i]["real_label"] for i in filtered_indices if buildings[i]["real_label"] >= 0]
                )
                bars = go.Figure()
                bars.add_bar(name="Predicted", x=CLASSES, y=class_counts, marker_color=COLORS)
                bars.add_bar(name="Real labels", x=CLASSES, y=real_counts, marker_color="#8a8a91")
                bars.update_layout(barmode="group")
                st.plotly_chart(plotly_layout(bars, "Predicted vs real counts"))
        st.download_button(
            "Download predictions (CSV)",
            data=scene_table_csv,
            file_name=f"{scene}_predictions.csv",
            mime="text/csv",
        )
        st.caption(
            "Model: Siamese ResNet18 on pre/post building crops. Test set (balanced): "
            "75.0% accuracy, macro-F1 0.748. These results used supplied building outlines "
            "and do not measure automatic detection."
        )

    with inspector_tab:
        sort_mode = st.selectbox("Sort buildings by", ["Building number", "Lowest confidence first"])
        order = list(range(len(buildings)))
        if sort_mode == "Lowest confidence first":
            order.sort(key=lambda i: (confidences[i], i))
        building_number = st.selectbox(
            "Building number",
            options=order,
            format_func=lambda index: str(index + 1),
        )
        item = buildings[building_number]
        pre_crop = crop_building(Image.fromarray(result["pre_image"]), item["box"], 256)
        post_crop = crop_building(Image.fromarray(result["post_image"]), item["box"], 256)
        pre_col, post_col = st.columns(2)
        with pre_col:
            st.image(pre_crop, caption="Pre-disaster crop")
        with post_col:
            st.image(post_crop, caption="Post-disaster crop")
        pred_class = int(predicted_classes[building_number])
        real_class = item["real_label"]
        details_col, chart_col = st.columns([1, 2])
        with details_col:
            st.markdown(f"**Predicted:** {CLASSES[pred_class]}")
            st.markdown(f"**Confidence:** {confidences[building_number]:.1%}")
            st.markdown(f"**Real label:** {CLASSES[real_class] if real_class >= 0 else 'n/a'}")
            st.markdown(
                f"**Result:** {'Correct' if real_class >= 0 and pred_class == real_class else 'Wrong' if real_class >= 0 else 'n/a'}"
            )
        with chart_col:
            bar = go.Figure(
                go.Bar(
                    x=probabilities[building_number],
                    y=CLASSES,
                    orientation="h",
                    marker_color=COLORS,
                )
            )
            bar.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed"))
            st.plotly_chart(plotly_layout(bar, "Class probabilities"))
        uncertain_order = np.argsort(confidences)[:10]
        uncertain_rows = [
            {
                "building_id": int(index + 1),
                "predicted class": CLASSES[int(predicted_classes[index])],
                "confidence": float(confidences[index]),
                "real label": CLASSES[buildings[index]["real_label"]]
                if buildings[index]["real_label"] >= 0 else "n/a",
            }
            for index in uncertain_order
        ]
        st.subheader("10 most uncertain buildings")
        st.dataframe(pd.DataFrame(uncertain_rows), hide_index=True)

    with event_tab:
        if source == "Upload my own scene":
            st.info("Event summary works with the sample scenes only")
        else:
            scene_limit = st.slider("Number of scenes to analyze", 5, 60, 20)
            if st.button("Analyze event"):
                chosen_scenes = sorted(event_scenes)[:scene_limit]
                progress = st.progress(0.0)
                event_rows = []
                all_event_predictions: list[int] = []
                for scene_index, event_scene in enumerate(chosen_scenes):
                    event_result = predict_scene(str(data_path.resolve()), event_scene)
                    event_probabilities = score_scene(event_result, tau, prior)
                    event_predicted = event_probabilities.argmax(axis=1)
                    event_damaged = int(np.isin(event_predicted, [1, 2, 3]).sum())
                    count = len(event_predicted)
                    share = event_damaged / count if count else 0.0
                    event_severity, _ = severity_label(share)
                    event_rows.append({"scene": event_scene, "buildings": count, "damaged share": share,
                                       "severity": event_severity, "class_counts": counts_by_class(event_predicted)})
                    all_event_predictions.extend(event_predicted.tolist())
                    progress.progress((scene_index + 1) / len(chosen_scenes))
                st.session_state["event_summary"] = {"event": event, "rows": event_rows,
                    "all_predictions": all_event_predictions, "scenes": chosen_scenes}
            summary = st.session_state.get("event_summary")
            if summary and summary["event"] == event:
                event_rows = summary["rows"]
                total_buildings = sum(row["buildings"] for row in event_rows)
                total_damaged = sum(sum(row["class_counts"][1:]) for row in event_rows)
                event_damaged_share = total_damaged / total_buildings if total_buildings else 0.0
                card1, card2 = st.columns(2)
                with card1:
                    metric_card("Total buildings", f"{total_buildings:,}")
                with card2:
                    metric_card("Total damaged share", f"{event_damaged_share:.1%}", "#e74c3c")
                event_counts = counts_by_class(summary["all_predictions"])
                event_donut = go.Figure(go.Pie(labels=CLASSES, values=event_counts, hole=0.58, marker=dict(colors=COLORS)))
                st.plotly_chart(plotly_layout(event_donut, "Event predicted class share"))
                stacked = go.Figure()
                for class_index, class_name in enumerate(CLASSES):
                    stacked.add_bar(name=class_name, x=[row["scene"] for row in event_rows],
                                    y=[row["class_counts"][class_index] for row in event_rows], marker_color=COLORS[class_index])
                stacked.update_layout(barmode="stack")
                st.plotly_chart(plotly_layout(stacked, "Predicted class counts per scene"))
                event_table = pd.DataFrame([{key: row[key] for key in ("scene", "buildings", "damaged share", "severity")}
                                            for row in event_rows]).sort_values("damaged share", ascending=False)
                st.dataframe(event_table, hide_index=True)
                st.download_button("Download event table (CSV)", data=event_table.to_csv(index=False).encode("utf-8"),
                                   file_name=f"{event}_event_summary.csv", mime="text/csv")
            else:
                st.info("Select Analyze event to calculate the event summary.")

    with report_tab:
        results_path = ROOT / "test_results.json"
        if results_path.exists():
            with results_path.open(encoding="utf-8") as file:
                test_results = json.load(file)
            metric_columns = st.columns(2)
            accuracy_key = "balanced_accuracy_1000_per_class"
            f1_key = "balanced_macro_f1"
            if accuracy_key in test_results:
                with metric_columns[0]:
                    metric_card("Balanced accuracy", f"{test_results[accuracy_key]:.1%}")
            if f1_key in test_results:
                with metric_columns[1]:
                    metric_card("Macro-F1", f"{test_results[f1_key]:.3f}")
        else:
            st.info("Balanced test set: 75.0% accuracy, macro-F1 0.748")
        st.subheader("Balanced test-set per-class recall")
        st.dataframe(
            pd.DataFrame(
                {
                    "class": CLASSES,
                    "recall": ["72.5%", "62.2%", "75.5%", "89.9%"],
                }
            ),
            hide_index=True,
        )
        if has_real_labels:
            matrix, class_metrics = known_label_metrics(buildings, probabilities)
            heatmap = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=CLASSES,
                    y=CLASSES,
                    colorscale="Blues",
                    text=matrix,
                    texttemplate="%{text}",
                    hovertemplate="Real %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
                )
            )
            heatmap.update_layout(xaxis_title="Predicted", yaxis_title="Real")
            st.plotly_chart(plotly_layout(heatmap, "Current scene confusion matrix"))
            st.dataframe(class_metrics, hide_index=True)
            st.caption("These precision, recall, and confusion-matrix results describe this one scene, not the full test set.")
        curves = ROOT / "curves.png"
        if curves.exists():
            st.image(Image.open(curves), caption="Training curves")


if __name__ == "__main__":
    main()
