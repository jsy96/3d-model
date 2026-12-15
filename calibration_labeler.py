#!/usr/bin/env python3
"""Serve a local checkerboard detection and annotation page."""

from __future__ import annotations

import json
import mimetypes
import io
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse


ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "生产项目"
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
BOXES_PATH = ANNOTATIONS_DIR / "board_boxes.json"
ARTIFACTS_DIR = DATA_DIR / "calibration_artifacts"
HTML_PATH = ROOT / "calibration_labeler.html"
CALIBRATION_HTML_PATH = ROOT / "camera_calibration.html"
RIG_COMPARISON_HTML_PATH = ROOT / "rig_comparison.html"
CORRESPONDENCES_PATH = ANNOTATIONS_DIR / "rig_correspondences.json"
FOURTH_STEP_HTML_PATH = ROOT / "fourth_step.html"
FOURTH_STEP_ERRORS_HTML_PATH = ROOT / "fourth_step_errors.html"
HOST = "127.0.0.1"
PORT = 8765
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
SAVE_LOCK = threading.Lock()
CALIBRATION_LOCK = threading.Lock()
CALIBRATION_JOB = {"running": False, "message": "尚未计算", "error": None}
FOURTH_LOCK = threading.Lock()
FOURTH_JOB = {"running": False, "message": "尚未计算", "error": None}


def read_calibration_result() -> dict | None:
    path = ARTIFACTS_DIR / "web_camera_calibration.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_status() -> dict:
    from camera_calibration import source_fingerprint

    with SAVE_LOCK:
        annotations = read_annotations()
    with CALIBRATION_LOCK:
        job = dict(CALIBRATION_JOB)
    result = None if job["running"] else read_calibration_result()
    all_boxes = [box for values in annotations["boxes"].values() for box in values]
    return {
        **job,
        "input": {
            "images": sum(bool(values) for values in annotations["boxes"].values()),
            "boards": len(all_boxes), "corners": sum(len(box.get("corners", [])) for box in all_boxes),
            "partial_boards": sum(bool(box.get("partial")) for box in all_boxes), "square_size_mm": 10,
        },
        "result": result,
        "stale": bool(result and result.get("source_fingerprint") != source_fingerprint(annotations, IMAGE_DIR)),
    }


def read_correspondences() -> dict:
    if not CORRESPONDENCES_PATH.is_file():
        return {"version": 1, "sheets": 9, "boards_per_sheet": 4, "assignments": {}}
    try:
        value = json.loads(CORRESPONDENCES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("棋盘对应关系文件无法读取，请检查 rig_correspondences.json。") from exc
    if not isinstance(value, dict) or not isinstance(value.get("assignments"), dict):
        raise ValueError("棋盘对应关系文件格式不正确。")
    return value


def board_detection_ids(annotations: dict) -> set[str]:
    return {
        f"{name}::{index}"
        for name, boxes in annotations.get("boxes", {}).items()
        if isinstance(boxes, list)
        for index, _ in enumerate(boxes, 1)
    }


def validate_correspondences(payload: object, annotations: dict) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("assignments"), dict):
        raise ValueError("对应关系数据格式不正确。")
    raw = payload["assignments"]
    valid_ids = board_detection_ids(annotations)
    assignments: dict[str, dict[str, int]] = {}
    seen: set[tuple[str, int, int]] = set()
    if len(raw) > 10000:
        raise ValueError("对应关系数量过多。")
    for board_id, item in raw.items():
        if not isinstance(board_id, str) or board_id not in valid_ids:
            raise ValueError("对应关系包含不存在的棋盘标注，请刷新网页后重试。")
        if not isinstance(item, dict):
            raise ValueError("棋盘对应关系格式不正确。")
        try:
            sheet_id, slot_id = item.get("sheet_id"), item.get("slot_id")
        except AttributeError as exc:
            raise ValueError("棋盘对应关系格式不正确。") from exc
        if type(sheet_id) is not int or not 1 <= sheet_id <= 9:
            raise ValueError("A4 纸编号必须是 1 到 9。")
        if type(slot_id) is not int or not 1 <= slot_id <= 4:
            raise ValueError("纸上棋盘编号必须是 1 到 4。")
        image = board_id.rsplit("::", 1)[0]
        entity = (image, sheet_id, slot_id)
        if entity in seen:
            raise ValueError(f"同一张照片中，纸 {sheet_id} 的棋盘 {slot_id} 被重复指定。")
        seen.add(entity)
        assignments[board_id] = {"sheet_id": sheet_id, "slot_id": slot_id}
    return {"version": 1, "sheets": 9, "boards_per_sheet": 4, "assignments": assignments}


def save_correspondences(value: dict) -> None:
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CORRESPONDENCES_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CORRESPONDENCES_PATH)




def fourth_step_status() -> dict:
    from fourth_step_calibration import fourth_source_fingerprint

    with SAVE_LOCK:
        annotations = read_annotations()
        correspondences = read_correspondences()
    with FOURTH_LOCK:
        job = dict(FOURTH_JOB)
    result_path = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
    result = None if job["running"] or not result_path.is_file() else json.loads(result_path.read_text(encoding="utf-8"))
    assigned = len(correspondences.get("assignments", {}))
    total = sum(len(boxes) for boxes in annotations.get("boxes", {}).values() if isinstance(boxes, list))
    return {
        **job,
        "input": {"images": sum(bool(boxes) for boxes in annotations.get("boxes", {}).values()),
                  "boards": total, "assigned": assigned, "unassigned": max(0, total - assigned)},
        "result": result,
        "stale": bool(result and result.get("source_fingerprint") != fourth_source_fingerprint(annotations, correspondences, IMAGE_DIR)),
    }


def fourth_step_visualization() -> dict:
    """Join saved point residuals with canonical entity-grid coordinates."""
    import csv

    import numpy as np
    from PIL import Image

    from fourth_step_calibration import (
        IMAGE_DIR as CALIBRATION_IMAGE_DIR,
        POINTS_PATH,
        SQUARE_SIZE_MM,
        make_transform,
        project_points,
        read_json,
        symmetry_options,
    )

    result_path = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
    if not result_path.is_file() or not POINTS_PATH.is_file():
        raise ValueError("尚无第四步逐点误差结果，请先计算。")
    result = read_json(result_path)
    with SAVE_LOCK:
        annotations = read_annotations()

    camera_records = {}
    for item in result.get("per_image", []):
        camera_to_world = make_transform(
            np.asarray(item["camera_to_world_rotation_matrix"], dtype=np.float64),
            np.asarray(item["camera_center_world_mm"], dtype=np.float64),
        )
        camera_records[item["image"]] = np.linalg.inv(camera_to_world)
    entity_records = {}
    for item in result.get("per_entity", []):
        entity_records[item["entity_id"]] = make_transform(
            np.asarray(item["entity_to_world_rotation_matrix"], dtype=np.float64),
            np.asarray(item["entity_origin_world_mm"], dtype=np.float64),
        )

    intrinsics = result["intrinsics_px"]
    camera_params = np.asarray([
        np.log(float(intrinsics["fx"])), np.log(float(intrinsics["fy"])),
        float(intrinsics["cx"]), float(intrinsics["cy"]),
        *map(float, result["distortion_coefficients"]),
    ], dtype=np.float64)
    grouped: dict[str, list[dict]] = {}
    with POINTS_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            row = {
                "image": raw["image"], "board_id": raw["board_id"], "entity_id": raw["entity_id"],
                "corner_index": int(raw["corner_index"]),
                "grid_x": int(raw["grid_x"]), "grid_y": int(raw["grid_y"]),
            }
            for name in ("observed_x_px", "observed_y_px", "projected_x_px", "projected_y_px",
                         "dx_px", "dy_px", "error_px"):
                row[name] = float(raw[name])
            grouped.setdefault(row["board_id"], []).append(row)

    for board_id, rows in grouped.items():
        image_name = rows[0]["image"]
        entity_id = rows[0]["entity_id"]
        try:
            board_index = int(board_id.rsplit("::", 1)[1]) - 1
            box = annotations["boxes"][image_name][board_index]
            camera_from_world = camera_records[image_name]
            world_from_entity = entity_records[entity_id]
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"无法为 {board_id} 找到棋盘网格或位姿。") from exc

        grid = np.asarray([[row["grid_x"], row["grid_y"]] for row in rows], dtype=np.int64)
        local_points = np.column_stack([grid * SQUARE_SIZE_MM, np.zeros(len(grid))])
        observed = np.asarray([[row["observed_x_px"], row["observed_y_px"]] for row in rows])
        options = symmetry_options(box)
        best_points, best_error = None, float("inf")
        for symmetry in options:
            entity_points = (np.linalg.inv(symmetry[:3, :3]) @
                             (local_points - symmetry[:3, 3]).T).T
            predicted = project_points(entity_points, camera_from_world, world_from_entity, camera_params)
            error = float(np.mean(np.sum((predicted - observed) ** 2, axis=1)))
            if error < best_error:
                best_error, best_points = error, entity_points
        canonical_grid = np.rint(best_points[:, :2] / SQUARE_SIZE_MM).astype(int)
        for row, point in zip(rows, canonical_grid):
            row["entity_grid_x"], row["entity_grid_y"] = int(point[0]), int(point[1])

    image_names = sorted({row["image"] for rows in grouped.values() for row in rows})
    images = []
    board_boxes = {}
    board_crops = {}
    display_sizes = annotations.get("image_sizes", {})
    for name in image_names:
        path = CALIBRATION_IMAGE_DIR / name
        with Image.open(path) as image:
            raw_size = image.size
            orientation = int(image.getexif().get(274, 1))
        display_size = display_sizes.get(name)
        if not display_size:
            raise ValueError(f"缺少 {name} 的显示尺寸标注。")
        images.append({
            "name": name, "url": "/images/" + quote(name), "orientation": orientation,
            "raw_size": [raw_size[0], raw_size[1]],
            "display_size": [display_size["width"], display_size["height"]],
        })
        for row in (rows for rows in grouped.values() if rows and rows[0]["image"] == name):
            board_id = row[0]["board_id"]
            try:
                board_index = int(board_id.rsplit("::", 1)[1]) - 1
                points = annotations["boxes"][name][board_index]["points"]
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                raise ValueError(f"无法读取 {board_id} 的棋盘边界。") from exc
            board_boxes[board_id] = [[float(point["x"]) * display_size["width"],
                                     float(point["y"]) * display_size["height"]]
                                    for point in points]
            board_crops[board_id] = board_crop_rect(points, display_size["width"], display_size["height"])
    rows = [row for board_rows in grouped.values() for row in board_rows]
    return {"images": images, "rows": rows, "board_boxes": board_boxes, "board_crops": board_crops}


def board_crop_rect(points: list[dict], width: int, height: int) -> list[int]:
    xs = [float(point["x"]) * width for point in points]
    ys = [float(point["y"]) * height for point in points]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    margin_x, margin_y = (right-left) * 0.055, (bottom-top) * 0.055
    x0, y0 = max(0, int(left-margin_x)), max(0, int(top-margin_y))
    x1, y1 = min(width, int(right+margin_x+1)), min(height, int(bottom+margin_y+1))
    return [x0, y0, x1-x0, y1-y0]


def fourth_step_board_image(image_name: str, board_id: str) -> bytes:
    """Return a tightly cropped, EXIF-corrected image for one annotated board."""
    from PIL import Image, ImageOps

    if board_id.rsplit("::", 1)[0] != image_name:
        raise ValueError("照片与棋盘编号不匹配。")
    try:
        board_index = int(board_id.rsplit("::", 1)[1]) - 1
    except (IndexError, ValueError) as exc:
        raise ValueError("棋盘编号无效。") from exc
    with SAVE_LOCK:
        annotations = read_annotations()
    try:
        box = annotations["boxes"][image_name][board_index]
        display_size = annotations["image_sizes"][image_name]
        points = box["points"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("找不到该棋盘的图片标注。") from exc

    path = resolve_image(image_name)
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        expected_width = int(display_size["width"])
        expected_height = int(display_size["height"])
        if (width, height) != (expected_width, expected_height):
            raise ValueError("图片方向或尺寸与标注数据不一致。")
        x, y, crop_width, crop_height = board_crop_rect(points, width, height)
        crop_box = (x, y, x + crop_width, y + crop_height)
        cropped = image.crop(crop_box)
        output = io.BytesIO()
        cropped.save(output, format="JPEG", quality=90, optimize=True)
        return output.getvalue()


def start_fourth_step() -> None:
    with SAVE_LOCK:
        annotations = read_annotations()
        correspondences = read_correspondences()
    with CALIBRATION_LOCK:
        if CALIBRATION_JOB["running"]:
            raise RuntimeError("第二步标定正在运行，请等它完成后再开始第四步。")
    with FOURTH_LOCK:
        if FOURTH_JOB["running"]:
            raise RuntimeError("第四步正在计算，请等待本次完成。")
        FOURTH_JOB.update(running=True, message="正在准备第四步联合标定…", error=None)

    def progress(message: str) -> None:
        with FOURTH_LOCK:
            FOURTH_JOB["message"] = message

    def worker() -> None:
        try:
            from fourth_step_calibration import INITIAL_RESULT_PATH, calibrate_fourth, read_json, save_result

            initial = read_json(INITIAL_RESULT_PATH) if INITIAL_RESULT_PATH.is_file() else None
            result = calibrate_fourth(annotations, correspondences, IMAGE_DIR, initial, progress)
            save_result(result, ARTIFACTS_DIR)
            with FOURTH_LOCK:
                FOURTH_JOB.update(message=f"第四步完成，像素 RMS {result['pixel_error']['rms_px']:.4f} px", error=None)
        except Exception as exc:
            with FOURTH_LOCK:
                FOURTH_JOB.update(message="第四步计算失败", error=str(exc))
        finally:
            with FOURTH_LOCK:
                FOURTH_JOB["running"] = False

    threading.Thread(target=worker, daemon=True).start()


def start_calibration(excluded: object) -> None:
    if not isinstance(excluded, list) or len(excluded) > 10000 or any(not isinstance(item, str) or len(item) > 1000 for item in excluded):
        raise ValueError("排除棋盘列表格式无效。")
    with SAVE_LOCK:
        annotations = read_annotations()
    with CALIBRATION_LOCK:
        if CALIBRATION_JOB["running"]:
            raise RuntimeError("标定正在计算，请等待本次完成。")
        CALIBRATION_JOB.update(running=True, message="正在准备标定…", error=None)

    def progress(message: str) -> None:
        with CALIBRATION_LOCK:
            CALIBRATION_JOB["message"] = message

    def worker() -> None:
        try:
            from camera_calibration import calibrate_annotations, save_result

            result = calibrate_annotations(annotations, IMAGE_DIR, set(excluded), progress)
            save_result(result, ARTIFACTS_DIR)
            with CALIBRATION_LOCK:
                CALIBRATION_JOB.update(message=f"已完成，耗时 {result['elapsed_seconds']:g} 秒", error=None)
        except Exception as exc:
            with CALIBRATION_LOCK:
                CALIBRATION_JOB.update(message="标定失败", error=str(exc))
        finally:
            with CALIBRATION_LOCK:
                CALIBRATION_JOB["running"] = False

    threading.Thread(target=worker, daemon=True).start()


def list_images() -> list[Path]:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        (
            path for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )


def image_names() -> set[str]:
    return {path.name for path in list_images()}


def read_annotations() -> dict:
    if not BOXES_PATH.is_file():
        return {"version": 1, "coordinate_system": "normalized_image", "image_sizes": {}, "boxes": {}}
    try:
        value = json.loads(BOXES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "coordinate_system": "normalized_image", "image_sizes": {}, "boxes": {}}
    if not isinstance(value, dict) or not isinstance(value.get("boxes"), dict):
        return {"version": 1, "coordinate_system": "normalized_image", "image_sizes": {}, "boxes": {}}
    value.setdefault("version", 1)
    value.setdefault("coordinate_system", "normalized_image")
    value.setdefault("image_sizes", {})
    return value


def save_annotations(value: dict) -> None:
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = BOXES_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(BOXES_PATH)


def resolve_image(name: str) -> Path:
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("图片文件名无效。")
    path = IMAGE_DIR / name
    if not path.is_file() or path.resolve().parent != IMAGE_DIR.resolve():
        raise ValueError("找不到这张图片。")
    return path


def save_uploaded_image(name: str, body: bytes) -> str:
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("上传文件名无效。")
    suffix = Path(name).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError("只支持 JPG、PNG、BMP、TIF 或 WEBP 图片。")
    if not body or len(body) > MAX_UPLOAD_BYTES:
        raise ValueError("图片为空或超过 100 MB。")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(body)) as image:
            image.verify()
    except Exception as exc:
        raise ValueError("上传内容不是可读取的图片。") from exc

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    with SAVE_LOCK:
        candidate = name
        version = 2
        while (IMAGE_DIR / candidate).exists():
            candidate = f"{stem} ({version}){suffix}"
            version += 1
        temporary = IMAGE_DIR / f".{candidate}.uploading"
        temporary.write_bytes(body)
        temporary.replace(IMAGE_DIR / candidate)
    return candidate


def validate_boxes(boxes: object) -> list[dict]:
    if not isinstance(boxes, list) or len(boxes) > 1000:
        raise ValueError("框选数据格式不正确。")
    validated = []
    for box in boxes:
        if not isinstance(box, dict):
            raise ValueError("框选数据格式不正确。")
        if isinstance(box.get("points"), list):
            if not 3 <= len(box["points"]) <= 8:
                raise ValueError("棋盘轮廓必须包含 3 到 8 个顶点。")
            points = []
            for point in box["points"]:
                if not isinstance(point, dict):
                    raise ValueError("四边形顶点格式不正确。")
                try:
                    x, y = float(point["x"]), float(point["y"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("四边形顶点坐标格式不正确。") from exc
                if not 0 <= x <= 1 or not 0 <= y <= 1:
                    raise ValueError("四边形顶点必须在图片范围内。")
                points.append({"x": x, "y": y})
            item = {"points": points}
            seed_points = box.get("seed_points")
            if seed_points is not None:
                if not isinstance(seed_points, list) or not 3 <= len(seed_points) <= 8:
                    raise ValueError("原始框选区域必须包含 3 到 8 个顶点。")
                validated_seed = []
                for point in seed_points:
                    if not isinstance(point, dict):
                        raise ValueError("原始框选顶点格式不正确。")
                    try:
                        x, y = float(point["x"]), float(point["y"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError("原始框选顶点坐标格式不正确。") from exc
                    if not 0 <= x <= 1 or not 0 <= y <= 1:
                        raise ValueError("原始框选顶点必须在图片范围内。")
                    validated_seed.append({"x": x, "y": y})
                item["seed_points"] = validated_seed
            detected_squares = box.get("detected_squares")
            if (
                isinstance(detected_squares, list)
                and len(detected_squares) == 2
                and all(isinstance(value, int) and 2 <= value <= 100 for value in detected_squares)
            ):
                item["detected_squares"] = detected_squares
            for field in ("partial", "needs_review"):
                if field in box:
                    if not isinstance(box[field], bool):
                        raise ValueError("棋盘检测状态格式不正确。")
                    item[field] = box[field]
            if "confidence" in box:
                try:
                    value = float(box["confidence"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("置信度格式不正确。") from exc
                if not 0 <= value <= 1:
                    raise ValueError("置信度必须在 0 到 1 之间。")
                item["confidence"] = value
            if box.get("source") in ("automatic", "refined"):
                item["source"] = box["source"]
            corners, indices = box.get("corners"), box.get("grid_indices")
            if corners is not None or indices is not None:
                if not isinstance(corners, list) or not isinstance(indices, list) or not 12 <= len(corners) <= 88 or len(corners) != len(indices):
                    raise ValueError("角点与网格坐标数量不一致。")
                for corner, index in zip(corners, indices):
                    if not isinstance(corner, list) or len(corner) != 2 or any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in corner):
                        raise ValueError("角点坐标格式不正确。")
                    if not isinstance(index, list) or len(index) != 2 or any(type(v) is not int or not 0 <= v <= 11 for v in index):
                        raise ValueError("网格坐标格式不正确。")
                item["corners"], item["grid_indices"] = corners, indices
            validated.append(item)
            continue
        try:
            x, y, width, height = (float(box[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("框选坐标格式不正确。") from exc
        values = (x, y, width, height)
        if any(not 0 <= item <= 1 for item in values):
            raise ValueError("框选坐标必须在图片范围内。")
        if width <= 0 or height <= 0 or x + width > 1.000001 or y + height > 1.000001:
            raise ValueError("框选范围必须位于图片内。")
        validated.append({"x": x, "y": y, "w": width, "h": height})
    return validated


DETECTION_LOCK = threading.Lock()
DETECTION_CACHE: dict[tuple, dict] = {}


def detect_checkerboards(image_path: Path) -> dict:
    try:
        from checkerboard_detector import detect_image
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"缺少图像处理依赖：{exc.name}") from exc
    stat = image_path.stat()
    key = (str(image_path.resolve()), stat.st_mtime_ns, stat.st_size)
    with DETECTION_LOCK:
        if key not in DETECTION_CACHE:
            result = detect_image(image_path)
            while len(DETECTION_CACHE) >= 4:
                DETECTION_CACHE.pop(next(iter(DETECTION_CACHE)))
            DETECTION_CACHE[key] = result
        return DETECTION_CACHE[key]


def refine_checkerboard(image_path: Path, rough_points: object) -> dict:
    """Select the automatically detected board containing the original seed."""
    if not isinstance(rough_points, list) or not 3 <= len(rough_points) <= 8:
        raise ValueError("请先画一个矩形框。")
    points = []
    for point in rough_points:
        if not isinstance(point, dict):
            raise ValueError("矩形框顶点格式不正确。")
        try:
            x, y = float(point["x"]), float(point["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("矩形框顶点坐标格式不正确。") from exc
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("矩形框顶点必须在图片范围内。")
        points.append({"x": x, "y": y})
    result = detect_checkerboards(image_path)
    import cv2
    import numpy as np

    center = tuple(np.mean([[p["x"], p["y"]] for p in points], axis=0).tolist())
    candidates = []
    for box in result["boxes"]:
        contour = np.array([[p["x"], p["y"]] for p in box["points"]], np.float32)
        if cv2.pointPolygonTest(contour, center, False) >= 0:
            candidates.append(box)
    if not candidates:
        # One focused retry retains a useful role for manual seeds when global
        # thresholding misses a small or poorly lit board. No expansion loop.
        from checkerboard_detector import find_boards

        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        height, width = gray.shape
        seed = np.array([[p["x"] * width, p["y"] * height] for p in points])
        half_size = np.maximum(np.ptp(seed, axis=0) * 2, [width * 0.18, height * 0.18])
        pixel_center = np.array(center) * [width, height]
        x0, y0 = np.maximum(pixel_center - half_size, 0).astype(int)
        x1, y1 = np.minimum(pixel_center + half_size, [width, height]).astype(int)
        local_result = find_boards(gray[y0:y1, x0:x1])
        for local_box in local_result["boxes"]:
            contour = np.array([[p["x"], p["y"]] for p in local_box["points"]], np.float32)
            contour = (contour * [x1 - x0, y1 - y0] + [x0, y0]) / [width, height]
            if cv2.pointPolygonTest(contour.astype(np.float32), center, False) < 0:
                continue
            candidates.append({
                **local_box,
                "points": [{"x": float(x), "y": float(y)} for x, y in contour],
                "corners": ((np.array(local_box["corners"]) * [x1 - x0, y1 - y0] + [x0, y0]) / [width, height]).tolist(),
            })
    if not candidates:
        raise ValueError("此处没有检测到可靠的棋盘网格，请把框画在可见黑白格内部，或使用“自动检测本图”查看候选")
    best = max(candidates, key=lambda box: (len(box.get("corners", [])), box.get("confidence", 0)))
    return {**best, "seed_points": points, "source": "refined"}


class Handler(BaseHTTPRequestHandler):
    server_version = "CheckerboardTool/2.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def send_json(self, value: dict, status: int = 200, download: bool = False, filename: str = "board_boxes.json") -> None:
        body = json.dumps(value, ensure_ascii=False, indent=2 if download else None).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, content_type: str | None = None) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        try:
            if route in {"/", "/index.html"}:
                self.send_file(HTML_PATH, "text/html; charset=utf-8")
            elif route in {"/calibration", "/calibration.html"}:
                self.send_file(CALIBRATION_HTML_PATH, "text/html; charset=utf-8")
            elif route in {"/rig", "/comparison", "/rig-comparison"}:
                self.send_file(RIG_COMPARISON_HTML_PATH, "text/html; charset=utf-8")
            elif route in {"/fourth", "/fourth-step"}:
                self.send_file(FOURTH_STEP_HTML_PATH, "text/html; charset=utf-8")
            elif route in {"/fourth-step-errors", "/fourth-step-errors.html"}:
                self.send_file(FOURTH_STEP_ERRORS_HTML_PATH, "text/html; charset=utf-8")
            elif route == "/api/calibration":
                self.send_json(calibration_status())
            elif route == "/api/fourth-step":
                self.send_json(fourth_step_status())
            elif route == "/api/fourth-step/visualization":
                self.send_json(fourth_step_visualization())
            elif route == "/api/fourth-step/point-cloud.csv":
                result_path = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
                if not result_path.is_file():
                    self.send_json({"error": "尚无第四步结果，请先计算。"}, 404)
                else:
                    from fourth_step_calibration import point_cloud_csv, read_json

                    body = point_cloud_csv(read_json(result_path)).encode("utf-8-sig")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="fourth_step_point_cloud.csv"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
            elif route == "/api/fourth-step/point-cloud-data":
                result_path = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
                if not result_path.is_file():
                    self.send_json({"error": "尚无第四步结果，请先计算。"}, 404)
                else:
                    from fourth_step_calibration import point_cloud_rows, read_json
                    result = read_json(result_path)
                    self.send_json({"coordinate_frame": result.get("coordinate_frame", "world"),
                                    "entities": result.get("entities", 0), "images": result.get("images", 0),
                                    "points": point_cloud_rows(result)})
            elif route == "/api/fourth-step/board-image":
                query = parse_qs(urlparse(self.path).query)
                image_name = query.get("image", [""])[0]
                board_id = query.get("board", [""])[0]
                body = fourth_step_board_image(image_name, board_id)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif route == "/api/rig/correspondences":
                with SAVE_LOCK:
                    self.send_json(read_correspondences())
            elif route in {"/api/fourth-step/export.json", "/api/fourth-step/points.csv"}:
                result_path = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
                points_path = ARTIFACTS_DIR / "fourth_step_point_errors.csv"
                target = result_path if route.endswith(".json") else points_path
                if not target.is_file():
                    self.send_json({"error": "尚无第四步结果，请先计算。"}, 404)
                elif route.endswith(".json"):
                    self.send_json(json.loads(target.read_text(encoding="utf-8")), download=True,
                                   filename="fourth_step_bundle_adjustment.json")
                else:
                    body = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="fourth_step_point_errors.csv"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
            elif route in {"/api/calibration/export.json", "/api/calibration/points.csv"}:
                result = read_calibration_result()
                if result is None:
                    self.send_json({"error": "尚无标定结果，请先计算。"}, 404)
                elif route.endswith(".json"):
                    self.send_json(result, download=True, filename="camera_calibration.json")
                else:
                    from camera_calibration import points_csv

                    body = points_csv(result).encode("utf-8-sig")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="calibration_point_errors.csv"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
            elif route == "/api/data":
                annotations = read_annotations()
                names = image_names()
                boxes = {
                    name: value for name, value in annotations["boxes"].items()
                    if name in names and isinstance(value, list)
                }
                self.send_json({
                    "project": PROJECT_DIR.name,
                    "data_directory": DATA_DIR.name,
                    "images": [
                        {"name": path.name, "url": "/images/" + quote(path.name)}
                        for path in list_images()
                    ],
                    "boxes": boxes,
                    "image_sizes": annotations.get("image_sizes", {}),
                })
            elif route == "/api/export.json":
                self.send_json(read_annotations(), download=True)
            elif route.startswith("/images/"):
                name = unquote(route.removeprefix("/images/"))
                try:
                    path = resolve_image(name)
                except ValueError:
                    self.send_error(404)
                else:
                    self.send_file(path)
            else:
                self.send_error(404)
        except (OSError, ValueError, ImportError) as exc:
            self.send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        if route == "/api/fourth-step/run":
            try:
                start_fourth_step()
                self.send_json({"ok": True, "running": True}, 202)
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, 409)
            except (OSError, ValueError) as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        if route == "/api/rig/correspondences":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    raise ValueError("请求内容为空或过大。")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("请求数据格式不正确。")
                with SAVE_LOCK:
                    annotations = read_annotations()
                    value = validate_correspondences(payload, annotations)
                    save_correspondences(value)
                self.send_json({"ok": True, "assigned": len(value["assignments"])})
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, 409)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        if route == "/api/calibration":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("请求内容为空或过大。")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("请求数据格式不正确。")
                start_calibration(payload.get("excluded_boards", []))
                self.send_json({"ok": True, "running": True}, 202)
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, 409)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        if route == "/api/upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    raise ValueError("图片为空或超过 100 MB。")
                query = parse_qs(urlparse(self.path).query)
                name = query.get("name", [""])[0]
                saved_name = save_uploaded_image(name, self.rfile.read(length))
                self.send_json({"ok": True, "name": saved_name})
            except (OSError, ValueError) as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        if route in {"/api/refine", "/api/detect"}:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 100_000:
                    raise ValueError("请求内容为空或过大。")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("请求数据格式不正确。")
                name = payload.get("name")
                if not isinstance(name, str) or name not in image_names():
                    raise ValueError("找不到这张图片。")
                result = (detect_checkerboards(resolve_image(name)) if route == "/api/detect"
                          else refine_checkerboard(resolve_image(name), payload.get("points")))
                self.send_json({"ok": True, **result})
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, 500)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, 400)
            return
        if route != "/api/boxes":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("请求内容为空或过大。")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("请求数据格式不正确。")
            name = payload.get("name")
            if not isinstance(name, str) or name not in image_names():
                raise ValueError("找不到这张图片。")
            boxes = validate_boxes(payload.get("boxes"))
            try:
                width = int(payload.get("image_width"))
                height = int(payload.get("image_height"))
            except (TypeError, ValueError) as exc:
                raise ValueError("图片尺寸无效。") from exc
            if width <= 0 or height <= 0:
                raise ValueError("图片尺寸无效。")
            with SAVE_LOCK:
                annotations = read_annotations()
                annotations["boxes"][name] = boxes
                annotations.setdefault("image_sizes", {})[name] = {"width": width, "height": height}
                save_annotations(annotations)
            self.send_json({"ok": True, "name": name, "box_count": len(boxes)})
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, 400)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"棋盘格检测网页已启动：{url}")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n网页服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
