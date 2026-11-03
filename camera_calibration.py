"""Calibrate saved corner/index pairs, treating every board as its own plane."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


SQUARE_SIZE_MM = 10.0
DISTORTION_NAMES = ["k1", "k2", "p1", "p2", "k3"]
POINT_COLUMNS = [
    "grid_x", "grid_y", "observed_x_normalized", "observed_y_normalized",
    "projected_x_normalized", "projected_y_normalized", "dx_px", "dy_px",
    "error_px", "dx_mm", "dy_mm", "error_mm",
]


def source_fingerprint(annotations: dict, image_dir: Path) -> str:
    digest = hashlib.sha256(json.dumps(annotations, sort_keys=True, ensure_ascii=False).encode())
    for name in sorted(annotations.get("boxes", {})):
        if Path(name).name != name or "\\" in name:
            continue
        path = image_dir / name
        if path.is_file():
            stat = path.stat()
            digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def orientation_transform(width: int, height: int, orientation: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Map raw sensor pixel centers to the EXIF-oriented browser image."""
    transforms = {
        1: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        2: [[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]],
        3: [[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]],
        4: [[1, 0, 0], [0, -1, height - 1], [0, 0, 1]],
        5: [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        6: [[0, -1, height - 1], [1, 0, 0], [0, 0, 1]],
        7: [[0, -1, height - 1], [-1, 0, width - 1], [0, 0, 1]],
        8: [[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]],
    }
    if orientation not in transforms:
        raise ValueError("图片 EXIF 方向无效。")
    size = (height, width) if orientation >= 5 else (width, height)
    return np.asarray(transforms[orientation], dtype=np.float64), size


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.asarray(points).reshape(-1, 2) @ matrix[:2, :2].T + matrix[:2, 2]


def prepare_views(annotations: dict, image_dir: Path, excluded: set[str]) -> tuple[list[dict], list[dict], tuple[int, int]]:
    views, skipped = [], []
    raw_sizes = set()
    for name, boxes in sorted(annotations.get("boxes", {}).items()):
        if not boxes:
            continue
        if Path(name).name != name or "\\" in name:
            raise ValueError("标注包含无效图片文件名。")
        path = image_dir / name
        if not path.is_file() or path.resolve().parent != image_dir.resolve():
            raise ValueError(f"找不到标注对应的图片：{name}")
        with Image.open(path) as image:
            raw_size = image.size
            orientation = int(image.getexif().get(274, 1))
        transform, display_size = orientation_transform(*raw_size, orientation)
        saved_size = annotations.get("image_sizes", {}).get(name)
        if saved_size != {"width": display_size[0], "height": display_size[1]}:
            raise ValueError(f"{name} 的标注尺寸与显示尺寸不一致，请先在第一步打开并保存此图。")
        inverse = np.linalg.inv(transform)
        for index, box in enumerate(boxes, 1):
            board_id = f"{name}::{index}"
            reason = None
            if board_id in excluded:
                reason = "手动排除"
            else:
                try:
                    corners = np.asarray(box.get("corners", []), dtype=np.float64)
                    grid = np.asarray(box.get("grid_indices", []), dtype=np.float64)
                    if corners.ndim != 2 or corners.shape[1:] != (2,) or len(corners) < 6 or grid.shape != corners.shape:
                        reason = "至少需要 6 对角点和网格坐标"
                    elif not np.isfinite(corners).all() or not np.isfinite(grid).all() or (corners < 0).any() or (corners > 1).any():
                        reason = "角点或网格坐标无效"
                    elif not np.equal(grid, np.rint(grid)).all() or len(np.unique(grid, axis=0)) != len(grid) or len(np.unique(corners, axis=0)) != len(corners):
                        reason = "网格坐标必须为不重复的整数，角点不能重复"
                    elif np.linalg.matrix_rank(grid - grid.mean(axis=0)) < 2 or np.linalg.matrix_rank(corners - corners.mean(axis=0)) < 2:
                        reason = "角点不能全部共线"
                except (TypeError, ValueError):
                    reason = "角点或网格坐标格式无效"
            if reason:
                skipped.append({"board_id": board_id, "image": name, "board_index": index, "reason": reason})
                continue
            obj = np.zeros((len(grid), 3), np.float32)
            obj[:, :2] = grid * SQUARE_SIZE_MM
            raw_points = transform_points(corners * display_size, inverse)
            views.append({
                "board_id": board_id, "image": name, "board_index": index,
                "partial": bool(box.get("partial")), "needs_review": bool(box.get("needs_review")),
                "grid": grid.astype(int), "object_points": obj,
                "image_points": raw_points.astype(np.float32).reshape(-1, 1, 2),
                "observed_normalized": corners, "transform": transform,
                "display_size": display_size, "orientation": orientation,
            })
            raw_sizes.add(raw_size)
    if len(views) < 3:
        raise ValueError("至少需要 3 块有效棋盘，并具有不同的倾斜角度。")
    if len(raw_sizes) != 1:
        raise ValueError("照片的原始像素尺寸不同，无法直接共享同一组相机内参；请使用同一相机和拍摄分辨率。")
    return views, skipped, next(iter(raw_sizes))


def summarize(values, unit: str) -> dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0, **{f"{key}_{unit}": None for key in ("rms", "mean", "median", "p95", "max")}}
    return {
        "count": int(len(array)), f"rms_{unit}": float(np.sqrt(np.mean(array ** 2))),
        f"mean_{unit}": float(array.mean()), f"median_{unit}": float(np.median(array)),
        f"p95_{unit}": float(np.percentile(array, 95)), f"max_{unit}": float(array.max()),
    }


def plane_residuals(obj, measured, rvec, tvec, camera, distortion) -> np.ndarray:
    """Intersect each undistorted measured ray with this board's fitted plane.

    The returned XY difference is measured - ideal in that board's local mm
    frame. It is a model-based planar residual, not independent metrology.
    """
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-12)
    measured = np.asarray(measured, dtype=np.float64)
    if hasattr(cv2, "undistortPointsIter"):
        normalized = cv2.undistortPointsIter(measured, camera, distortion, None, None, criteria).reshape(-1, 2)
    else:  # OpenCV 5 merged the iterative overload into undistortPoints.
        normalized = cv2.undistortPoints(measured, camera, distortion, criteria=criteria).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    rotation, _ = cv2.Rodrigues(rvec)
    normal = rotation[:, 2]
    denominator = rays @ normal
    distance = float(normal @ tvec.reshape(3))
    valid = np.abs(denominator) > 1e-10
    scale = np.full(len(rays), np.nan)
    scale[valid] = distance / denominator[valid]
    valid &= scale > 0
    local = (rays * scale[:, None] - tvec.reshape(3)) @ rotation
    delta = local[:, :2] - obj[:, :2]
    delta[~valid] = np.nan
    # Check inverse distortion really recovered the observed image location.
    check, _ = cv2.projectPoints(np.column_stack([normalized, np.ones(len(normalized))]), np.zeros(3), np.zeros(3), camera, distortion)
    recovered = np.linalg.norm(check.reshape(-1, 2) - measured.reshape(-1, 2), axis=1)
    delta[recovered > 0.01] = np.nan
    return delta


def solve(views: list[dict], image_size: tuple[int, int]):
    return cv2.calibrateCameraExtended(
        [view["object_points"] for view in views], [view["image_points"] for view in views],
        image_size, None, None, flags=cv2.CALIB_USE_LU,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-8),
    )


def evaluate_view(view: dict, camera, distortion, rvec, tvec) -> dict:
    projected, _ = cv2.projectPoints(view["object_points"], rvec, tvec, camera, distortion)
    delta_px = view["image_points"].reshape(-1, 2) - projected.reshape(-1, 2)
    error_px = np.linalg.norm(delta_px, axis=1)
    delta_mm = plane_residuals(view["object_points"], view["image_points"], rvec, tvec, camera, distortion)
    error_mm = np.linalg.norm(delta_mm, axis=1)
    display_projected = transform_points(projected, view["transform"]) / view["display_size"]
    rows = np.column_stack([view["grid"], view["observed_normalized"], display_projected, delta_px, error_px, delta_mm, error_mm])
    return {
        "board_id": view["board_id"], "image": view["image"], "board_index": view["board_index"],
        "partial": view["partial"], "needs_review": view["needs_review"], "corners": len(error_px),
        "display_size_px": list(view["display_size"]), "exif_orientation": view["orientation"],
        "pixel_error": summarize(error_px, "px"), "plane_error": summarize(error_mm, "mm"),
        "rvec": rvec.reshape(-1).tolist(), "tvec_mm": tvec.reshape(-1).tolist(),
        "points": [[float(value) if np.isfinite(value) else None for value in row] for row in rows],
    }


def validate_by_photo(views: list[dict], image_size: tuple[int, int], progress) -> dict:
    names = sorted({view["image"] for view in views})
    if len(names) < 5:
        return {"status": "not_run", "reason": "按照片留出验证至少需要 5 张照片。"}
    count = max(1, math.ceil(len(names) * 0.2))
    test_names = {names[i] for i in np.linspace(0, len(names) - 1, count, dtype=int)}
    train = [view for view in views if view["image"] not in test_names]
    test = [view for view in views if view["image"] in test_names]
    if len(train) < 3:
        return {"status": "not_run", "reason": "训练部分有效棋盘少于 3 块。"}
    progress("正在用训练照片拟合内参，并验证留出的照片…")
    try:
        _, camera, distortion, *_ = solve(train, image_size)
        errors_px, errors_mm, per_board, failed = [], [], [], []
        for view in test:
            ok, rvec, tvec = cv2.solvePnP(view["object_points"], view["image_points"], camera, distortion)
            if not ok:
                failed.append(view["board_id"])
                continue
            result = evaluate_view(view, camera, distortion, rvec, tvec)
            errors_px.extend(row[8] for row in result["points"])
            errors_mm.extend(row[11] for row in result["points"] if row[11] is not None)
            per_board.append({key: result[key] for key in ("board_id", "image", "board_index", "pixel_error", "plane_error")})
        return {
            "status": "partial" if failed else "ok", "train_images": len(names) - len(test_names),
            "test_images": sorted(test_names), "train_boards": len(train), "test_boards": len(test),
            "evaluated_boards": len(per_board), "failed_boards": failed,
            "pixel_error": summarize(errors_px, "px"), "plane_error": summarize(errors_mm, "mm"),
            "per_board": per_board,
            "method": "按整张照片留出约 20%；仅用训练照片拟合内参和畸变，留出棋盘分别估计姿态后计算残差。",
        }
    except (cv2.error, ValueError) as exc:
        return {"status": "failed", "reason": str(exc)}


def calibrate_annotations(annotations: dict, image_dir: Path, excluded: set[str] | None = None, progress=None) -> dict:
    started = time.perf_counter()
    progress = progress or (lambda message: None)
    excluded = excluded or set()
    fingerprint = source_fingerprint(annotations, image_dir)
    progress("正在读取已保存角点，转换 EXIF 坐标…")
    views, skipped, size = prepare_views(annotations, image_dir, excluded)
    progress(f"正在联合标定 {len(views)} 块独立棋盘平面…")
    rms, camera, distortion, rvecs, tvecs, std_intrinsics, _, _ = solve(views, size)
    if not np.isfinite(camera).all() or not np.isfinite(distortion).all() or not math.isfinite(rms):
        raise ValueError("标定没有得到有限解，请检查角点和拍摄角度。")
    progress("正在计算每个角点的像素误差与棋盘平面毫米误差…")
    per_board = [evaluate_view(view, camera, distortion, rvec, tvec) for view, rvec, tvec in zip(views, rvecs, tvecs)]
    errors_px = [point[8] for board in per_board for point in board["points"]]
    errors_mm = [point[11] for board in per_board for point in board["points"] if point[11] is not None]
    per_image = []
    for name in sorted({view["image"] for view in views}):
        boards = [board for board in per_board if board["image"] == name]
        per_image.append({
            "image": name, "boards": len(boards), "corners": sum(board["corners"] for board in boards),
            "pixel_error": summarize([row[8] for board in boards for row in board["points"]], "px"),
            "plane_error": summarize([row[11] for board in boards for row in board["points"] if row[11] is not None], "mm"),
        })
    warnings = []
    if len(per_image) < 10:
        warnings.append("照片少于 10 张，建议增加不同倾角和画面位置的照片以检查参数稳定性。")
    if len(errors_mm) != len(errors_px):
        warnings.append(f"{len(errors_px) - len(errors_mm)} 个角点的反投影无有效交点或逆畸变未收敛，其毫米误差标为无效。")
    if not 0 <= camera[0, 2] < size[0] or not 0 <= camera[1, 2] < size[1]:
        warnings.append("估计主点位于图像外，建议检查角点对应关系和拍摄角度。")
    validation = validate_by_photo(views, size, progress)
    progress("正在保存标定结果…")
    return {
        "version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_fingerprint": fingerprint, "model": "OpenCV pinhole / Brown-Conrady (5 coefficients)",
        "coordinate_frame": "raw_sensor_pixels", "image_size_px": list(size),
        "square_size_mm": SQUARE_SIZE_MM, "images": len(per_image), "boards": len(views),
        "partial_boards": sum(view["partial"] for view in views), "corners": len(errors_px),
        "camera_matrix": camera.tolist(),
        "intrinsics_px": dict(zip(["fx", "fy", "cx", "cy"], map(float, [camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]]))),
        "distortion_order": DISTORTION_NAMES, "distortion_coefficients": distortion.reshape(-1).tolist(),
        "intrinsic_std_deviation": dict(zip(["fx", "fy", "cx", "cy"] + DISTORTION_NAMES, [float(value) if np.isfinite(value) else None for value in std_intrinsics.reshape(-1)[:9]])),
        "opencv_rms_px": float(rms), "pixel_error": summarize(errors_px, "px"),
        "plane_error": summarize(errors_mm, "mm"), "validation": validation,
        "point_columns": POINT_COLUMNS, "per_board": per_board, "per_image": per_image,
        "skipped": skipped, "excluded_boards": sorted(excluded), "warnings": warnings,
        "millimeter_error_definition": "将观测角点去畸变后的射线与对应棋盘拟合平面相交，减去理想 10 mm 网格位置；dx、dy 在各棋盘局部坐标系中。它是模型下的平面残差，实际测量精度需独立实测参照。",
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def points_csv(result: dict) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["image", "board_index", "partial", "point_index"] + result["point_columns"])
    for board in result["per_board"]:
        for index, row in enumerate(board["points"], 1):
            writer.writerow([board["image"], board["board_index"], board["partial"], index] + row)
    return buffer.getvalue()


def save_result(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "web_camera_calibration.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    csv_path = output / "web_calibration_point_errors.csv"
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    temporary_csv.write_text(points_csv(result), encoding="utf-8-sig")
    temporary_csv.replace(csv_path)
