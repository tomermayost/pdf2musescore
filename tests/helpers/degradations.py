"""Deterministic scan and smartphone-photo degradations for OMR robustness testing.

Adapted for Windows (pure OpenCV + NumPy, zero extra dependencies, thread-safe
point tracking via ``contextvars``) from upstream ``liebharc/homr``'s
``validation/degradations.py``.

Every degradation is deterministic for a given ``np.random.Generator`` and keeps
all staves readable so ground-truth structure and notation remain valid.
"""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Callable, Sequence

import cv2
import numpy as np

NDArray = np.ndarray
Degradation = Callable[[NDArray, np.random.Generator], NDArray]

_POINTS_VAR: contextvars.ContextVar[NDArray | None] = contextvars.ContextVar(
    "degradations_points", default=None
)


def seed_for(page_id: str, variant: str) -> int:
    """Return a deterministic 32-bit seed for ``(page_id, variant)``."""
    digest = hashlib.sha256(f"{page_id}/{variant}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def degrade_with_points(
    degradation: Degradation,
    image: NDArray,
    rng: np.random.Generator,
    points: NDArray,
) -> tuple[NDArray, NDArray]:
    """Apply ``degradation`` and transform ``(N, 2)`` ``(x, y)`` coordinates along with it."""
    token = _POINTS_VAR.set(np.asarray(points, dtype=np.float64).copy())
    try:
        degraded = degradation(image, rng)
        moved = _POINTS_VAR.get()
        assert moved is not None
        return degraded, moved
    finally:
        _POINTS_VAR.reset(token)


def _move_points(move: Callable[[NDArray], NDArray]) -> None:
    pts = _POINTS_VAR.get()
    if pts is not None and len(pts) > 0:
        _POINTS_VAR.set(move(pts))


def _to_uint8(image: NDArray) -> NDArray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _sigmoid_mask(shape: tuple[int, int], sharpness: float, rng: np.random.Generator) -> NDArray:
    height, width = shape
    angle = float(rng.uniform(0, 2 * np.pi))
    cos_a = np.float32(np.cos(angle))
    sin_a = np.float32(np.sin(angle))
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    distance = (x - np.float32(width / 2.0)) * cos_a + (y - np.float32(height / 2.0)) * sin_a
    offset = np.float32(rng.uniform(-0.25, 0.25) * max(width, height))
    denom = np.float32(max(1e-6, sharpness * max(width, height)))
    z = np.clip(-(distance - offset) / denom, np.float32(-60.0), np.float32(60.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(z))).astype(np.float32)


def _content_box(image: NDArray) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 128)
    if len(xs) == 0:
        return 0, 0, image.shape[1], image.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# --- Light and exposure ---


def gray_background(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Underexposed photo: paper is gray instead of white."""
    paper = float(rng.uniform(135, 155))
    ink = float(rng.uniform(25, 40))
    return _to_uint8(ink + image.astype(np.float32) * (paper - ink) / 255.0)


def uneven_light(image: NDArray, rng: np.random.Generator) -> NDArray:
    """One side of the sheet is significantly darker than the other."""
    mask = _sigmoid_mask(image.shape[:2], sharpness=0.25, rng=rng)
    darkest = float(rng.uniform(0.35, 0.5))
    light = darkest + (1.0 - darkest) * mask
    return _to_uint8(image.astype(np.float32) * light[..., np.newaxis])


def hard_shadow(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Sharp phone/hand shadow cast across part of the page."""
    mask = _sigmoid_mask(image.shape[:2], sharpness=0.01, rng=rng)
    strength = float(rng.uniform(0.45, 0.6))
    light = 1.0 - strength * (1.0 - mask)
    return _to_uint8(image.astype(np.float32) * light[..., np.newaxis])


def glare(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Lamp reflection on glossy paper washing out local contrast."""
    height, width = image.shape[:2]
    cx = float(rng.uniform(0.2, 0.8)) * width
    cy = float(rng.uniform(0.2, 0.8)) * height
    sigma = max(1.0, float(rng.uniform(0.08, 0.14)) * width)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    spot = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2)) * float(
        rng.uniform(0.7, 0.85)
    )
    result = image.astype(np.float32)
    return _to_uint8(result + (255.0 - result) * spot[..., np.newaxis])


def color_cast(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Warm indoor bulb or cool daylight tint."""
    warm = np.array([0.62, 0.85, 1.0], dtype=np.float32)  # BGR
    cold = np.array([1.0, 0.93, 0.8], dtype=np.float32)
    tint = warm if rng.random() < 0.5 else cold
    return _to_uint8(image.astype(np.float32) * tint * float(rng.uniform(0.85, 0.95)))


def _dim(image: NDArray, rng: np.random.Generator, paper: float, noise: float) -> NDArray:
    ink = float(rng.uniform(20, 35))
    result = ink + image.astype(np.float32) * (paper - ink) / 255.0
    lum_noise = np.asarray(rng.normal(0, noise, image.shape[:2]), dtype=np.float32)
    col_noise = np.asarray(rng.normal(0, noise / 2.0, image.shape), dtype=np.float32)
    return _to_uint8(result + lum_noise[..., np.newaxis] + col_noise)


def low_light(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Dim room photo: dark, low-contrast, and sensor-noisy."""
    return _dim(image, rng, paper=float(rng.uniform(95, 115)), noise=9.0)


def slightly_dim(image: NDArray, rng: np.random.Generator) -> NDArray:
    return _dim(image, rng, paper=float(rng.uniform(130, 150)), noise=5.0)


# --- Paper and ink ---


def faded_ink(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Photocopied or faded ink with reduced contrast."""
    remaining = float(rng.uniform(0.4, 0.5))
    return _to_uint8(255.0 - (255.0 - image.astype(np.float32)) * remaining)


def yellowed_paper(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Aged, slightly textured cream/yellowed paper."""
    result = image.astype(np.float32) * np.array([0.72, 0.88, 0.97], dtype=np.float32)
    texture = cv2.resize(
        rng.normal(0, 1, (40, 40)).astype(np.float32),
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    return _to_uint8(result * (1.0 + 0.05 * texture[..., np.newaxis]))


def pencil_marks(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Handwritten pencil fingerings, circles, and strokes."""
    result = image.copy()
    height, width = image.shape[:2]
    for _ in range(int(rng.integers(15, 30))):
        shade = int(rng.integers(90, 140))
        color = (shade, shade, shade)
        thickness = max(1, round(width / 900))
        x = int(rng.uniform(0.05, 0.95) * width)
        y = int(rng.uniform(0.05, 0.95) * height)
        size = max(3, int(rng.uniform(0.01, 0.03) * width))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cv2.ellipse(result, (x, y), (size, max(2, int(size * 0.7))), 0, 0, 360, color, thickness)
        elif kind == 1:
            points = np.cumsum(rng.normal(0, size / 3.0, (6, 2)), axis=0) + (x, y)
            cv2.polylines(result, [points.astype(np.int32)], False, color, thickness)
        else:
            cv2.putText(
                result,
                str(int(rng.integers(1, 6))),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.3, size / 40.0),
                color,
                thickness,
            )
    return result


def stains(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Brownish water/coffee blots across the page."""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(int(rng.integers(3, 7))):
        center = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
        axes = (
            max(2, int(rng.uniform(0.03, 0.1) * width)),
            max(2, int(rng.uniform(0.03, 0.1) * width)),
        )
        cv2.ellipse(
            mask, center, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.3, 0.6)), -1
        )
    sigma = max(1.0, 0.01 * width)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    stain_color = np.array([0.55, 0.7, 0.85], dtype=np.float32)  # BGR
    factor = 1.0 - mask[..., np.newaxis] * (1.0 - stain_color)
    return _to_uint8(image.astype(np.float32) * factor)


# --- Surroundings helpers & Geometry ---


def desk_texture(shape: tuple[int, int], rng: np.random.Generator) -> NDArray:
    """Synthetic wooden desk texture with directional grain."""
    height, width = shape
    grain = cv2.resize(
        rng.normal(0, 1, (max(2, height // 6), 6)).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    base = np.array(
        [rng.uniform(40, 70), rng.uniform(80, 110), rng.uniform(120, 160)], dtype=np.float32
    )
    return _to_uint8(base * (1.0 + 0.15 * grain[..., np.newaxis]))


def room_texture(shape: tuple[int, int], rng: np.random.Generator) -> NDArray:
    """Blurry room background behind a music stand."""
    height, width = shape
    room = np.full((height, width, 3), float(rng.uniform(40, 80)), dtype=np.float32)
    for _ in range(int(rng.integers(6, 12))):
        x0, y0 = int(rng.uniform(0, width)), int(rng.uniform(0, height))
        x1 = x0 + int(rng.uniform(0.1, 0.5) * width)
        y1 = y0 + int(rng.uniform(0.1, 0.5) * height)
        color = rng.uniform(20, 230, 3).tolist()
        cv2.rectangle(room, (x0, y0), (x1, y1), color, -1)
    return _to_uint8(cv2.GaussianBlur(room, (0, 0), max(1.0, 0.01 * width)))


def _warp(image: NDArray, warp_fn: Callable[[NDArray], NDArray], rng: np.random.Generator) -> NDArray:
    background = desk_texture(image.shape[:2], rng)
    mask = warp_fn(np.full(image.shape[:2], 255, np.uint8))
    return np.where(mask[..., np.newaxis] > 0, warp_fn(image), background)


def perspective(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Smartphone photo taken at an oblique perspective angle."""
    height, width = image.shape[:2]
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    target = corners * 0.8 + np.array([width, height], dtype=np.float32) * 0.1
    shift = rng.uniform(-0.09, 0.09, (4, 2)).astype(np.float32) * np.array(
        [width, height], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(corners, (target + shift).astype(np.float32))
    size = (width, height)
    _move_points(
        lambda pts: cv2.perspectiveTransform(pts.astype(np.float32)[np.newaxis], matrix)[0].astype(
            np.float64
        )
    )
    return _warp(image, lambda img: cv2.warpPerspective(img, matrix, size), rng)


def rotation(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Rotated scan/photo (4–8 degrees)."""
    height, width = image.shape[:2]
    angle = float(rng.uniform(4.0, 8.0)) * float(rng.choice([-1, 1]))
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 0.85)
    _move_points(lambda pts: pts @ matrix[:, :2].T + matrix[:, 2])
    return _warp(image, lambda img: cv2.warpAffine(img, matrix, (width, height)), rng)


def page_curl(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Book page bending toward the spine with spine shading."""
    height, width = image.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    spine_left = bool(rng.random() < 0.5)
    curl_width = float(rng.uniform(0.3, 0.45))

    def curl_at(x_coord: NDArray) -> NDArray:
        dist = x_coord / width if spine_left else 1.0 - x_coord / width
        return np.clip(1.0 - dist / curl_width, 0.0, 1.0) ** 2

    curl = curl_at(x)
    strength = float(rng.uniform(0.12, 0.2))
    map_y = height / 2.0 + (y - height / 2.0) * (1.0 + strength * curl)

    def _move(pts: NDArray) -> NDArray:
        stretch = 1.0 + strength * curl_at(pts[:, 0])
        return np.stack([pts[:, 0], height / 2.0 + (pts[:, 1] - height / 2.0) / stretch], axis=1)

    _move_points(_move)
    curled = cv2.remap(image, x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    shading = 1.0 - 0.35 * curl
    curled = _to_uint8(curled.astype(np.float32) * shading[..., np.newaxis])
    page = np.full((height, width), 255, np.uint8)
    mask = cv2.remap(page, x, map_y, cv2.INTER_NEAREST, borderValue=0)
    background = desk_texture((height, width), rng)
    return np.where(mask[..., np.newaxis] > 0, curled, background)


def wrinkles(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Crumpled sheet with smooth displacements and crease shadows."""
    height, width = image.shape[:2]

    def _smooth_noise(cells: int) -> NDArray:
        noise = rng.normal(0, 1, (cells, cells)).astype(np.float32)
        return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)

    amplitude = 0.004 * width
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    shift_x = amplitude * _smooth_noise(12)
    shift_y = amplitude * _smooth_noise(12)

    def _move(pts: NDArray) -> NDArray:
        moved = pts
        for _ in range(3):
            col = np.clip(np.round(moved[:, 0]), 0, width - 1).astype(int)
            row = np.clip(np.round(moved[:, 1]), 0, height - 1).astype(int)
            moved = pts - np.stack([shift_x[row, col], shift_y[row, col]], axis=1)
        return moved

    _move_points(_move)
    warped = cv2.remap(image, x + shift_x, y + shift_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    creases = 1.0 - 0.2 * np.exp(-((_smooth_noise(8) / 0.025) ** 2))
    return _to_uint8(warped.astype(np.float32) * creases[..., np.newaxis])


# --- Optics ---


def defocus(image: NDArray, rng: np.random.Generator) -> NDArray:
    sigma = max(0.5, float(rng.uniform(0.0012, 0.0016)) * image.shape[1])
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _motion_blur(image: NDArray, rng: np.random.Generator, length: int) -> NDArray:
    length = max(3, int(length))
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    rot = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle, 1.0)
    rotated = cv2.warpAffine(kernel, rot, (length, length))
    total = float(rotated.sum())
    if total <= 0:
        return image.copy()
    return cv2.filter2D(image, -1, rotated / total)


def motion_blur(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Hand shake during photo capture."""
    return _motion_blur(image, rng, max(3, int(rng.uniform(0.006, 0.009) * image.shape[1])))


def slight_motion_blur(image: NDArray, rng: np.random.Generator) -> NDArray:
    return _motion_blur(image, rng, max(3, int(rng.uniform(0.002, 0.003) * image.shape[1])))


def low_resolution(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Downsampled sheet where music covers only part of the frame."""
    target_w = int(rng.uniform(650, 800))
    if image.shape[1] <= target_w:
        return image.copy()
    target_h = max(1, round(image.shape[0] * target_w / image.shape[1]))
    scale = np.array([target_w / image.shape[1], target_h / image.shape[0]], dtype=np.float64)
    _move_points(lambda pts: pts * scale)
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _jpeg(image: NDArray, quality: int) -> NDArray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:  # pragma: no cover - defensive OpenCV check
        raise ValueError("Failed to encode JPEG")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:  # pragma: no cover - defensive OpenCV check
        raise ValueError("Failed to decode JPEG")
    return decoded


def jpeg(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Heavy messenger/WhatsApp JPEG recompression (Q=15–24)."""
    return _jpeg(image, int(rng.integers(15, 25)))


def phone_jpeg(image: NDArray, rng: np.random.Generator) -> NDArray:
    return _jpeg(image, int(rng.integers(70, 85)))


# --- Surroundings ---


def _canvas_shape(image: NDArray, page_share: float) -> tuple[int, int]:
    height, width = image.shape[:2]
    return int(height / page_share), int(width / page_share)


def _place_on(
    image: NDArray, background: NDArray, rng: np.random.Generator
) -> tuple[NDArray, tuple[int, int]]:
    height, width = image.shape[:2]
    canvas_h, canvas_w = background.shape[:2]
    x = int(rng.uniform(0, max(1, canvas_w - width)))
    y = int(rng.uniform(0, max(1, canvas_h - height)))
    canvas = background.copy()
    canvas[y : y + height, x : x + width] = image
    _move_points(lambda pts: pts + np.array([x, y], dtype=np.float64))
    return canvas, (x, y)


def on_desk(image: NDArray, rng: np.random.Generator) -> NDArray:
    shape = _canvas_shape(image, float(rng.uniform(0.75, 0.85)))
    return _place_on(image, desk_texture(shape, rng), rng)[0]


def on_music_stand(image: NDArray, rng: np.random.Generator) -> NDArray:
    shape = _canvas_shape(image, float(rng.uniform(0.7, 0.8)))
    room = room_texture(shape, rng)
    canvas, (_x, y) = _place_on(image, room, rng)
    ledge_top = min(shape[0] - 1, y + image.shape[0])
    ledge_height = max(2, int(0.03 * shape[0]))
    cv2.rectangle(canvas, (0, ledge_top), (shape[1], ledge_top + ledge_height), (25, 25, 25), -1)
    return canvas


def book_spread(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Opposite book page visible beside the target page with gutter shadow."""
    height, width = image.shape[:2]
    visible = min(width, max(16, int(rng.uniform(0.2, 0.35) * width)))
    opposite = image[:, width - visible :] if rng.random() < 0.5 else image[:, :visible]
    shift = int(rng.uniform(0.03, 0.08) * height)
    opposite = np.vstack([np.full((shift, visible, 3), 255, np.uint8), opposite[: height - shift]])
    gutter_len = max(2, int(0.04 * width))
    gutter = np.linspace(0.55, 1.0, gutter_len, dtype=np.float32)
    if rng.random() < 0.5:
        spread, seam = np.hstack([opposite, image]), visible
        _move_points(lambda pts: pts + np.array([visible, 0.0], dtype=np.float64))
    else:
        spread, seam = np.hstack([image, opposite]), width
    shading = np.ones(spread.shape[1], dtype=np.float32)
    left_len = min(gutter_len, seam)
    right_len = min(gutter_len, spread.shape[1] - seam)
    shading[seam - left_len : seam] = gutter[::-1][-left_len:]
    shading[seam : seam + right_len] = gutter[:right_len]
    shaded = _to_uint8(spread.astype(np.float32) * shading[np.newaxis, :, np.newaxis])
    return on_desk(shaded, rng)


def objects_around(image: NDArray, rng: np.random.Generator) -> NDArray:
    """Clutter blobs (hand, pencil, dark object) beside the sheet."""
    shape = _canvas_shape(image, float(rng.uniform(0.7, 0.8)))
    canvas, (x, y) = _place_on(image, desk_texture(shape, rng), rng)
    x0, y0, x1, y1 = _content_box(image)
    music = (x + x0, y + y0, x + x1, y + y1)
    height, width = shape
    objects = [
        ((70, 100, 160), (0.05, 0.08)),
        ((30, 180, 220), (0.012, 0.15)),
        ((40, 45, 50), (0.15, 0.12)),
    ]
    for color, (rx, ry) in objects:
        for _ in range(20):
            cx, cy = int(rng.uniform(0, width)), int(rng.uniform(0, height))
            ax, ay = max(2, int(rx * width)), max(2, int(ry * width))
            radius = max(ax, ay)
            if (
                cx + radius < music[0]
                or cx - radius > music[2]
                or cy + radius < music[1]
                or cy - radius > music[3]
            ):
                cv2.ellipse(canvas, (cx, cy), (ax, ay), float(rng.uniform(0, 180)), 0, 360, color, -1)
                break
    return canvas


def compose(*degradations: Degradation) -> Degradation:
    """Compose multiple degradations sequentially."""

    def _composed(image: NDArray, rng: np.random.Generator) -> NDArray:
        out = image
        for fn in degradations:
            out = fn(out, rng)
        return out

    return _composed


GROUPS: dict[str, dict[str, Degradation]] = {
    "clean": {"clean": lambda image, _rng: image.copy()},
    "light": {
        "gray_background": gray_background,
        "uneven_light": uneven_light,
        "hard_shadow": hard_shadow,
        "glare": glare,
        "color_cast": color_cast,
        "low_light": low_light,
    },
    "paper": {
        "faded_ink": faded_ink,
        "yellowed_paper": yellowed_paper,
        "pencil_marks": pencil_marks,
        "stains": stains,
    },
    "geometry": {
        "perspective": perspective,
        "rotation": rotation,
        "page_curl": page_curl,
        "wrinkles": wrinkles,
    },
    "optics": {
        "defocus": defocus,
        "motion_blur": motion_blur,
        "low_resolution": low_resolution,
        "jpeg": jpeg,
    },
    "surroundings": {
        "on_desk": on_desk,
        "on_music_stand": on_music_stand,
        "book_spread": book_spread,
        "objects_around": objects_around,
    },
    "photos": {
        "phone_on_desk": compose(perspective, color_cast, uneven_light, defocus, phone_jpeg),
        "phone_music_stand_dim": compose(
            on_music_stand, rotation, slightly_dim, slight_motion_blur, phone_jpeg
        ),
        "old_print_photo": compose(
            yellowed_paper, faded_ink, stains, uneven_light, low_resolution, phone_jpeg
        ),
    },
}

VARIANTS: dict[str, Degradation] = {
    name: fn for group in GROUPS.values() for name, fn in group.items()
}


def resolve_variants(names: Sequence[str] | None) -> list[str]:
    """Expand group/variant names into an ordered list always starting with ``clean``."""
    if not names:
        return list(VARIANTS)
    result = ["clean"]
    for name in names:
        if name in GROUPS:
            result.extend(GROUPS[name])
        elif name in VARIANTS:
            result.append(name)
        else:
            choices = ", ".join([*GROUPS, *VARIANTS])
            raise ValueError(f"Unknown degradation variant or group {name!r}; choose from: {choices}")
    return list(dict.fromkeys(result))


def apply_variant(
    image: NDArray,
    variant: str,
    *,
    page_id: str = "page",
    seed: int | None = None,
) -> NDArray:
    """Apply a named degradation variant deterministically to a 3-channel BGR uint8 image."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"Expected 3-channel uint8 BGR image, got shape={image.shape} dtype={image.dtype}"
        )
    if variant not in VARIANTS:
        raise ValueError(f"Unknown degradation variant {variant!r}")
    rng = np.random.default_rng(seed_for(page_id, variant) if seed is None else seed)
    return VARIANTS[variant](image, rng)
