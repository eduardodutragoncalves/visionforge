"""Saved inference rules and box styles for a deployment package."""

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_CONFIDENCE = 0.25
BOX_SHAPES = {"rectangle": "Rectangle", "rounded": "Rounded rectangle", "ellipse": "Ellipse", "corners": "Corner brackets"}
FONT_DIR = Path(__file__).with_name("deployment_fonts")
LABEL_FONTS = {
    "sans": {"name": "DejaVu Sans", "file": "DejaVuSans.ttf"},
    "serif": {"name": "DejaVu Serif", "file": "DejaVuSerif.ttf"},
    "mono": {"name": "DejaVu Sans Mono", "file": "DejaVuSansMono.ttf"},
}
LABEL_FONT_SIZE = {"default": 18, "minimum": 8, "maximum": 96}
LIMIT_FIELDS = ("confidence", "min_box_area", "max_box_area")
MAX_SETTINGS_BYTES = 128 * 1024


def fraction(value, label):
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not 0 <= number <= 1:
        raise ValueError(f"{label} must be a number from 0 to 1.")
    return number


@dataclass(frozen=True)
class Limits:
    confidence: float = DEFAULT_CONFIDENCE
    min_box_area: float = 0
    max_box_area: float = 1

    def override(self, updates):
        values = asdict(self)
        for name, label in zip(LIMIT_FIELDS, ("Confidence", "Bounding-box area minimum", "Bounding-box area maximum"),
                               strict=True):
            if updates.get(name) is not None:
                values[name] = fraction(updates[name], label)
        if values["min_box_area"] > values["max_box_area"]:
            raise ValueError("Bounding-box area limits must satisfy 0 ≤ minimum ≤ maximum ≤ 1.")
        return Limits(**values)


@dataclass(frozen=True)
class BoxStyle:
    shape: str = "rectangle"
    color: str = "#2979ff"
    thickness: int = 2
    label: bool = True
    font_family: str = "sans"
    font_size: int = LABEL_FONT_SIZE["default"]

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or set(data) - cls.__dataclass_fields__.keys():
            raise ValueError("Expected box style settings with a supported shape, color, thickness and typography.")
        style = cls(**data)
        if not isinstance(style.shape, str) or style.shape not in BOX_SHAPES:
            raise ValueError("Choose a supported box shape.")
        if not isinstance(style.color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", style.color):
            raise ValueError("Box color must be a hexadecimal color, for example #2979ff.")
        if type(style.thickness) is not int or not 1 <= style.thickness <= 12:
            raise ValueError("Box thickness must be a whole number from 1 to 12 pixels.")
        if type(style.label) is not bool:
            raise ValueError("Box label must be true or false.")
        if not isinstance(style.font_family, str) or style.font_family not in LABEL_FONTS:
            raise ValueError("Choose a supported label font.")
        minimum, maximum = LABEL_FONT_SIZE["minimum"], LABEL_FONT_SIZE["maximum"]
        if type(style.font_size) is not int or not minimum <= style.font_size <= maximum:
            raise ValueError(f"Label size must be a whole number from {minimum} to {maximum} pixels.")
        return style


@dataclass(frozen=True)
class InferenceRules:
    defaults: Limits = Limits()
    classes: dict[int, dict] = field(default_factory=dict)

    @classmethod
    def parse(cls, data, names=None):
        if not isinstance(data, dict) or set(data) - {"defaults", "classes"}:
            raise ValueError("Expected inference defaults and class rules.")
        defaults, classes = data.get("defaults", {}), data.get("classes", {})
        if not isinstance(defaults, dict) or set(defaults) - set(LIMIT_FIELDS) or not isinstance(classes, dict):
            raise ValueError("Expected objects for inference defaults and class rules.")
        rules = cls(Limits().override(defaults))
        for key, rule in classes.items():
            if not isinstance(key, str) or not re.fullmatch(r"0|[1-9][0-9]{0,8}", key):
                raise ValueError("Class rules must use model class IDs.")
            class_id = int(key)
            if names is not None and class_id not in names:
                raise ValueError(f"Class {class_id} is missing from this model.")
            if not isinstance(rule, dict) or set(rule) - {*LIMIT_FIELDS, "box_style"}:
                raise ValueError(f"Invalid rule for class {class_id}.")
            parsed = {key: fraction(rule[key], key.replace("_", " ").capitalize())
                      for key in LIMIT_FIELDS if rule.get(key) is not None}
            if rule.get("box_style") is not None:
                parsed["box_style"] = asdict(BoxStyle.parse(rule["box_style"]))
            if parsed:
                rules.classes[class_id] = parsed
        rules.check_class_limits()
        return rules

    def check_class_limits(self):
        for class_id, rule in self.classes.items():
            if rule.get("min_box_area", self.defaults.min_box_area) > rule.get("max_box_area", self.defaults.max_box_area):
                raise ValueError(f"Minimum box area exceeds maximum box area for class {class_id}.")

    def with_defaults(self, updates):
        rules = InferenceRules(self.defaults.override(updates), self.classes)
        rules.check_class_limits()
        return rules

    @property
    def candidate_confidence(self):
        lowest_override = min((rule["confidence"] for rule in self.classes.values() if "confidence" in rule),
                              default=self.defaults.confidence)
        return min(self.defaults.confidence, lowest_override)

    def data(self):
        return {"defaults": asdict(self.defaults), "classes": {str(key): rule for key, rule in self.classes.items()}}

    def applied_filters(self, names):
        defaults = asdict(self.defaults)
        return {"defaults": defaults, "classes": [
            {"class_id": class_id, "class_name": names.get(class_id, f"Class {class_id}"),
             **{key: rule.get(key, default) for key, default in defaults.items()}}
            for class_id, rule in sorted(self.classes.items())
        ]}


def class_names(names):
    if isinstance(names, (list, tuple)):
        return dict(enumerate(map(str, names)))
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items() if str(key).isdigit()}
    return {}


class RulesStore:
    def __init__(self, package_dir, runtime=None):
        self.path = package_dir / "inference_rules.json"
        self.package_dir = package_dir
        self.runtime = runtime

    @cached_property
    def names(self):
        path = self.package_dir / "model.json"
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            packaged = class_names(metadata.get("classes")) if isinstance(metadata, dict) else {}
        except (OSError, ValueError):
            packaged = {}
        if packaged or self.runtime is None:
            return packaged
        return class_names(self.runtime()._model.names)

    def read(self):
        try:
            data = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return InferenceRules(), False
        return InferenceRules.parse(json.loads(data)), True

    def write(self, rules):
        body = json.dumps(rules.data(), indent=2, ensure_ascii=False) + "\n"
        if len(body.encode("utf-8")) > MAX_SETTINGS_BYTES:
            raise ValueError("The inference settings are too large.")
        staged = NamedTemporaryFile(dir=self.package_dir, encoding="utf-8", mode="w", delete=False)
        try:
            with staged:
                staged.write(body)
            os.replace(staged.name, self.path)
        finally:
            Path(staged.name).unlink(missing_ok=True)


def detection_boxes(result):
    boxes = getattr(result, "boxes", None)
    return boxes if boxes is not None else getattr(result, "obb", None)


def clipped_box_edges(boxes, image_shape):
    height, width = image_shape
    xyxy = boxes.xyxy
    xyxy = xyxy.float() if hasattr(xyxy, "float") else xyxy.astype("float32", copy=False)
    x = xyxy[:, (0, 2)].clip(0, width)
    y = xyxy[:, (1, 3)].clip(0, height)
    return x, y


def box_area_ratios(boxes, image_shape):
    """Area of each box visible within the original frame, as a fraction of that frame."""
    height, width = image_shape
    x, y = clipped_box_edges(boxes, image_shape)
    return ((x[:, 1] - x[:, 0]) * (y[:, 1] - y[:, 0])) / (width * height)


def yolo_box_rows(boxes, class_ids, image_shape):
    height, width = image_shape
    x, y = clipped_box_edges(boxes, image_shape)
    return [[int(class_id), (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
             (x2 - x1) / width, (y2 - y1) / height]
            for class_id, (x1, x2), (y1, y2) in zip(class_ids, x.tolist(), y.tolist(), strict=True)
            if x2 > x1 and y2 > y1]


def filter_detections(result, rules):
    boxes = detection_boxes(result)
    if boxes is None or not len(boxes):
        return result

    area = box_area_ratios(boxes, result.orig_shape)
    defaults = rules.defaults
    keep = (boxes.conf >= defaults.confidence) & (area >= defaults.min_box_area) & (area <= defaults.max_box_area)
    for class_id, rule in rules.classes.items():
        if any(key in rule for key in LIMIT_FIELDS):
            belongs = boxes.cls == class_id
            selected = (boxes.conf >= rule.get("confidence", defaults.confidence)) & (
                area >= rule.get("min_box_area", defaults.min_box_area)) & (area <= rule.get("max_box_area", defaults.max_box_area))
            keep = (keep & ~belongs) | (selected & belongs)
    return result[keep]


def draw_outline(image, xyxy, style):
    x0, y0, x1, y1 = map(round, xyxy)
    color = tuple(bytes.fromhex(style["color"][1:])[::-1])
    thickness = style["thickness"]
    shape = style["shape"]
    if shape == "ellipse":
        # The rotated-rectangle overload preserves the same bounds for odd dimensions.
        ellipse = (((x0 + x1) / 2, (y0 + y1) / 2), (float(x1 - x0), float(y1 - y0)), 0.0)
        cv2.ellipse(image, ellipse, color, thickness, cv2.LINE_AA)
    elif shape == "rounded":
        radius = max(0, round(min(x1 - x0, y1 - y0) * 0.18))
        corners = ((x1 - radius, y0 + radius, 270), (x1 - radius, y1 - radius, 0),
                   (x0 + radius, y1 - radius, 90), (x0 + radius, y0 + radius, 180))
        outline = np.concatenate([cv2.ellipse2Poly((x, y), (radius, radius), 0, angle, angle + 90, 10)
                                  for x, y, angle in corners])
        cv2.polylines(image, [outline], True, color, thickness, cv2.LINE_AA)
    elif shape == "corners":
        dx, dy = max(1, (x1 - x0) // 4), max(1, (y1 - y0) // 4)
        paths = [np.array([(x + sx * dx, y), (x, y), (x, y + sy * dy)], dtype=np.int32)
                 for x, sx in ((x0, 1), (x1, -1)) for y, sy in ((y0, 1), (y1, -1))]
        cv2.polylines(image, paths, False, color, thickness, cv2.LINE_AA)
    else:
        cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    return color


@lru_cache(maxsize=48)
def label_font(family, size):
    return ImageFont.truetype(str(FONT_DIR / LABEL_FONTS[family]["file"]), size)


@lru_cache(maxsize=128)
def label_patch(text, color, family, size):
    font = label_font(family, size)
    left, top, right, bottom = font.getbbox(text)
    pad_x, pad_y = max(2, round(size * .14)), max(1, round(size * .10))
    blue, green, red = color
    foreground = (11, 23, 42) if red * .299 + green * .587 + blue * .114 > 145 else (255, 255, 255)
    patch = Image.new("RGB", (right - left + pad_x * 2, bottom - top + pad_y * 2), (red, green, blue))
    ImageDraw.Draw(patch).text((pad_x - left, pad_y - top), text, font=font, fill=foreground)
    return np.asarray(patch)[..., ::-1]


def draw_label(image, xyxy, text, color, style):
    patch = label_patch(text, color, style["font_family"], style["font_size"])
    height, width = image.shape[:2]
    patch_height, patch_width = patch.shape[:2]
    x, box_top = map(round, xyxy[:2])
    x = max(0, min(x, width - patch_width))
    y = box_top - patch_height - 1 if box_top > patch_height else box_top
    y = max(0, min(y, height - patch_height))
    visible_height, visible_width = min(patch_height, height - y), min(patch_width, width - x)
    image[y:y + visible_height, x:x + visible_width] = patch[:visible_height, :visible_width]


def plot_detections(result, rules):
    styles = {key: rule["box_style"] for key, rule in rules.classes.items() if "box_style" in rule}
    boxes = detection_boxes(result)
    if not styles or boxes is None or not len(boxes):
        return result.plot()

    from ultralytics.utils.plotting import Annotator, colors

    image = result.plot(boxes=False)
    native_boxes = []
    labels = []
    # Bring the filtered boxes over together to avoid synchronizing the GPU per box.
    boxes = boxes.cpu() if hasattr(boxes, "cpu") else boxes
    for box in reversed(list(boxes)):
        cls, confidence = int(box.cls.item()), float(box.conf.item())
        label = f"{result.names[cls]} {confidence:.2f}"
        xyxy = box.xyxy.reshape(4).tolist()
        style = styles.get(cls)
        if style is None:
            coordinates = box.xyxyxyxy[0].tolist() if getattr(result, "obb", None) is not None else xyxy
            native_boxes.append((coordinates, label, colors(cls, True)))
            continue
        color = draw_outline(image, xyxy, style)
        if style["label"]:
            labels.append((xyxy, label, color, style))
    if native_boxes:
        annotator = Annotator(image, pil=True, example=str(result.names))
        for coordinates, label, color in native_boxes:
            annotator.box_label(coordinates, label, color=color)
        image = annotator.result()
    if labels and not image.flags.writeable:
        image = image.copy()
    for xyxy, text, color, style in labels:
        draw_label(image, xyxy, text, color, style)
    return image
