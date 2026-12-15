"""Joint camera-and-rig bundle adjustment for the fourth calibration step."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
PROJECT_DATA = ROOT / "生产项目" / "data"
IMAGE_DIR = PROJECT_DATA / "images"
ANNOTATIONS_DIR = PROJECT_DATA / "annotations"
ARTIFACTS_DIR = PROJECT_DATA / "calibration_artifacts"
ANNOTATIONS_PATH = ANNOTATIONS_DIR / "board_boxes.json"
CORRESPONDENCES_PATH = ANNOTATIONS_DIR / "rig_correspondences.json"
INITIAL_RESULT_PATH = ARTIFACTS_DIR / "web_camera_calibration.json"
RESULT_PATH = ARTIFACTS_DIR / "fourth_step_bundle_adjustment.json"
POINTS_PATH = ARTIFACTS_DIR / "fourth_step_point_errors.csv"
SQUARE_SIZE_MM = 10.0


def load_scipy():
    """Use the project's bundled SciPy runtime without changing the install."""
    runtime = PROJECT_DATA / "rig_runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("第四步需要 SciPy；项目自带运行库未能加载。") from exc
    return least_squares


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 {path.name}：{exc}") from exc


def fourth_source_fingerprint(annotations: dict, correspondences: dict, image_dir: Path) -> str:
    digest = hashlib.sha256()
    for value in (annotations, correspondences):
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for name in sorted(annotations.get("boxes", {})):
        path = image_dir / name
        if path.is_file():
            stat = path.stat()
            digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return digest.hexdigest()


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return result


def pose_from_rvec(rvec, tvec) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return make_transform(rotation, np.asarray(tvec, dtype=np.float64).reshape(3))


def transform_rvec(transform: np.ndarray) -> list[float]:
    return cv2.Rodrigues(transform[:3, :3])[0].reshape(3).tolist()


def rotation_distance(first: np.ndarray, second: np.ndarray) -> float:
    cosine = (float(np.trace(first[:3, :3].T @ second[:3, :3])) - 1.0) / 2.0
    return math.acos(float(np.clip(cosine, -1.0, 1.0)))


def pose_distance(first: np.ndarray, second: np.ndarray) -> float:
    return rotation_distance(first, second) / math.radians(10) + float(np.linalg.norm(first[:3, 3] - second[:3, 3])) / 50.0


def average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("没有足够的位姿来初始化。")
    rotations = np.mean([item[:3, :3] for item in transforms], axis=0)
    u, _, vh = np.linalg.svd(rotations)
    fix = np.eye(3)
    fix[2, 2] = np.linalg.det(u @ vh)
    rotation = u @ fix @ vh
    translation = np.median([item[:3, 3] for item in transforms], axis=0)
    return make_transform(rotation, translation)


def symmetry_options(box: dict) -> list[np.ndarray]:
    """Map this observation's local lattice into the entity's canonical grid.

    The observed origin can be inside a clipped checkerboard. Enumerate all
    integer D4 mappings that keep the actual recorded grid points inside the
    canonical 8-by-11 inner-corner lattice. Each returned transform maps
    canonical entity coordinates to the observation's local grid coordinates.
    """
    grid = np.asarray(box.get("grid_indices", []), dtype=np.int64)
    if not len(grid):
        raise ValueError("棋盘缺少网格坐标。")
    canonical_max = np.array([7, 10], dtype=np.int64)
    options = []
    for transpose in (False, True):
        permutation = np.eye(2, dtype=np.int64) if not transpose else np.array([[0, 1], [1, 0]], dtype=np.int64)
        for sx in (-1, 1):
            for sy in (-1, 1):
                detected_to_entity = np.diag([sx, sy]) @ permutation
                transformed = grid @ detected_to_entity.T
                low, high = transformed.min(axis=0), transformed.max(axis=0)
                if np.any(high - low > canonical_max):
                    continue
                starts = [-int(low[axis]) for axis in range(2)]
                stops = [int(canonical_max[axis] - high[axis]) for axis in range(2)]
                for offset_x in range(starts[0], stops[0] + 1):
                    for offset_y in range(starts[1], stops[1] + 1):
                        offset = np.array([offset_x, offset_y], dtype=np.float64)
                        entity_to_detected = detected_to_entity.T
                        rotation = np.eye(3)
                        rotation[:2, :2] = entity_to_detected
                        rotation[2, 2] = int(round(np.linalg.det(entity_to_detected)))
                        translation = -entity_to_detected @ offset * SQUARE_SIZE_MM
                        options.append(make_transform(rotation, np.r_[translation, 0.0]))
    if not options:
        extent = tuple(np.ptp(grid, axis=0).tolist())
        raise ValueError(f"记录的网格点无法映射到实体棋盘 8×11 内角点：跨度 {extent}")
    return options


def prepare_observations(annotations: dict, correspondences: dict, image_dir: Path) -> tuple[list[dict], tuple[int, int], list[dict]]:
    from camera_calibration import orientation_transform, transform_points

    raw_assignments = correspondences.get("assignments", {})
    observations = []
    skipped = []
    image_sizes: set[tuple[int, int]] = set()
    for image_name, boxes in sorted(annotations.get("boxes", {}).items()):
        if not isinstance(boxes, list) or not boxes:
            continue
        image_path = image_dir / image_name
        if not image_path.is_file() or image_path.resolve().parent != image_dir.resolve():
            raise ValueError(f"找不到标注对应的图片：{image_name}")
        with Image.open(image_path) as image:
            raw_size = image.size
            orientation = int(image.getexif().get(274, 1))
        transform, display_size = orientation_transform(*raw_size, orientation)
        saved_size = annotations.get("image_sizes", {}).get(image_name)
        if saved_size != {"width": display_size[0], "height": display_size[1]}:
            raise ValueError(f"{image_name} 的图片尺寸与角点标注不一致，请先打开并保存该图。")
        inverse = np.linalg.inv(transform)
        image_sizes.add(raw_size)
        for board_index, box in enumerate(boxes, 1):
            board_id = f"{image_name}::{board_index}"
            assignment = raw_assignments.get(board_id)
            if assignment is None:
                skipped.append({"board_id": board_id, "reason": "未配对到实体棋盘"})
                continue
            try:
                corners = np.asarray(box.get("corners", []), dtype=np.float64)
                grid = np.asarray(box.get("grid_indices", []), dtype=np.float64)
                if corners.ndim != 2 or corners.shape[1:] != (2,) or len(corners) < 6 or grid.shape != corners.shape:
                    raise ValueError("角点和网格坐标至少需要 6 对")
                if not np.isfinite(corners).all() or not np.isfinite(grid).all() or (corners < 0).any() or (corners > 1).any():
                    raise ValueError("角点或网格坐标无效")
                if not np.equal(grid, np.rint(grid)).all() or len(np.unique(grid, axis=0)) != len(grid):
                    raise ValueError("网格坐标必须是不重复的整数")
                if (grid < 0).any() or (grid > 10).any():
                    raise ValueError("网格坐标超出棋盘范围")
                options = symmetry_options(box)
            except (TypeError, ValueError) as exc:
                skipped.append({"board_id": board_id, "reason": str(exc)})
                continue
            observed = transform_points(corners * display_size, inverse)
            grid_points = np.column_stack([grid * SQUARE_SIZE_MM, np.zeros(len(grid))])
            entity = f"S{int(assignment['sheet_id']):02d}-B{int(assignment['slot_id']):02d}"
            observations.append({
                "board_id": board_id,
                "image": image_name,
                "board_index": board_index,
                "entity_id": entity,
                "sheet_id": int(assignment["sheet_id"]),
                "slot_id": int(assignment["slot_id"]),
                "grid": grid.astype(int),
                "grid_points": grid_points,
                "image_points": observed.astype(np.float64),
                "options": options,
                "option_index": 0,
                "partial": bool(box.get("partial")),
                "needs_review": bool(box.get("needs_review")),
                "confidence": float(box.get("confidence", 1.0)),
                "orientation": orientation,
                "display_size": display_size,
            })
    if len(image_sizes) != 1:
        raise ValueError("标定照片必须具有相同的原始像素尺寸。")
    if len(observations) < 30:
        raise ValueError(f"有效实体棋盘观测太少：{len(observations)}。")
    entities = {item["entity_id"] for item in observations}
    images = {item["image"] for item in observations}
    if len(entities) < 3 or len(images) < 3:
        raise ValueError("至少需要 3 个实体棋盘和 3 张照片。")
    return observations, next(iter(image_sizes)), skipped


def load_initial_poses(observations: list[dict], initial_result: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    per_board = {
        (item.get("image"), int(item.get("board_index", -1))): item
        for item in initial_result.get("per_board", [])
    }
    views = {}
    for observation in observations:
        record = per_board.get((observation["image"], observation["board_index"]))
        if not record:
            raise ValueError(f"缺少初始标定位姿：{observation['board_id']}。请先完成第二步标定。")
        observation["initial_pose"] = pose_from_rvec(record["rvec"], record["tvec_mm"])
        views.setdefault(observation["image"], []).append(observation)
    camera = np.asarray(initial_result["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(initial_result["distortion_coefficients"], dtype=np.float64).reshape(5)
    return views, camera, distortion


def best_cluster(candidates: list[tuple[str, np.ndarray]], rotation_limit: float = math.radians(6), translation_limit: float = 35.0):
    if not candidates:
        return None, []
    rotations = np.asarray([item[1][:3, :3] for item in candidates])
    translations = np.asarray([item[1][:3, 3] for item in candidates])
    best_index, best_entities = 0, set()
    for index, (entity, transform) in enumerate(candidates):
        traces = np.einsum("ij,nij->n", transform[:3, :3], rotations)
        angles = np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0))
        shifts = np.linalg.norm(translations - transform[:3, 3], axis=1)
        support = {
            candidates[j][0]
            for j in np.flatnonzero((angles <= rotation_limit) & (shifts <= translation_limit))
        }
        if len(support) > len(best_entities):
            best_index, best_entities = index, support
    if len(best_entities) < 2:
        return None, []
    seed = candidates[best_index][1]
    selected = []
    for entity in sorted(best_entities):
        options = [value for key, value in candidates if key == entity]
        selected.append(min(options, key=lambda item: pose_distance(item, seed)))
    return average_transforms(selected), selected


def initialize_poses(observations: list[dict], views: dict[str, list[dict]]) -> tuple[dict, dict, dict]:
    """Align independent board poses into one camera/board pose graph."""
    full_by_entity: dict[str, dict[str, dict]] = defaultdict(dict)
    for observation in observations:
        grid = observation["grid"]
        if len(grid) < 70 or not np.array_equal(grid.min(axis=0), [0, 0]) or not np.array_equal(grid.max(axis=0), [7, 10]):
            if not (len(grid) >= 70 and np.array_equal(grid.min(axis=0), [0, 0]) and np.array_equal(grid.max(axis=0), [10, 7])):
                continue
        full_by_entity[observation["entity_id"]][observation["image"]] = observation
    entities = set(full_by_entity)
    if len(entities) < 3:
        raise ValueError("完整棋盘重复观测不足，无法稳定初始化相机位姿。")
    images = sorted(views)
    edges = []
    for first_index, first_image in enumerate(images):
        for second_image in images[first_index + 1:]:
            shared = [entity for entity, items in full_by_entity.items() if first_image in items and second_image in items]
            if len(shared) < 2:
                continue
            candidates = []
            for entity in shared:
                first, second = full_by_entity[entity][first_image], full_by_entity[entity][second_image]
                for first_option, first_symmetry in enumerate(first["options"]):
                    first_entity_pose = first["initial_pose"] @ first_symmetry
                    for second_option, second_symmetry in enumerate(second["options"]):
                        second_entity_pose = second["initial_pose"] @ second_symmetry
                        relative = second_entity_pose @ np.linalg.inv(first_entity_pose)
                        candidates.append((entity, relative))
            relative, selected = best_cluster(candidates)
            if relative is not None:
                weight = len(selected)
                edges.append((weight, first_image, second_image, relative))
    if not edges:
        raise ValueError("重复棋盘无法形成相机位姿连接图。")

    # Maximum spanning tree: T_c2_c1 maps points in camera 1 into camera 2.
    camera_poses = {images[0]: np.eye(4)}
    remaining = set(images[1:])
    while remaining:
        possible = []
        for weight, first, second, relative in edges:
            if first in camera_poses and second in remaining:
                possible.append((weight, first, second, relative))
            elif second in camera_poses and first in remaining:
                possible.append((weight, second, first, np.linalg.inv(relative)))
        if not possible:
            raise ValueError(f"重复棋盘图连接不完整，无法初始化照片：{len(remaining)} 张未连接。")
        weight, parent, child, relative = max(possible, key=lambda item: item[0])
        camera_poses[child] = relative @ camera_poses[parent]
        remaining.remove(child)

    entity_observations: dict[str, list[dict]] = defaultdict(list)
    for observation in observations:
        entity_observations[observation["entity_id"]].append(observation)

    board_poses = {}
    for entity in sorted(entity_observations):
        group = entity_observations[entity]
        full_group = [
            observation for observation in group
            if full_by_entity[entity].get(observation["image"]) is observation
        ]
        sources = full_group if len(full_group) >= 2 else group
        flat = []
        for observation in sources:
            camera_from_entity = [
                np.linalg.inv(camera_poses[observation["image"]]) @ observation["initial_pose"] @ symmetry
                for symmetry in observation["options"]
            ]
            flat.extend((observation["board_id"], pose) for pose in camera_from_entity)
        pose, _ = best_cluster(flat, math.radians(12), 60.0)
        if pose is None:
            raise ValueError(f"实体棋盘 {entity} 的重复观测无法形成一致的网格方向和原点映射。")
        board_poses[entity] = pose

    # Alternate discrete orientation selection and robust pose averaging.
    for _ in range(3):
        for entity, group in entity_observations.items():
            reference = board_poses[entity]
            selected = []
            for observation in group:
                candidates = [np.linalg.inv(camera_poses[observation["image"]]) @ observation["initial_pose"] @ symmetry
                              for symmetry in observation["options"]]
                choice = int(np.argmin([pose_distance(candidate, reference) for candidate in candidates]))
                observation["option_index"] = choice
                selected.append(candidates[choice])
            inliers = [candidate for candidate in selected if pose_distance(candidate, reference) < 8.0]
            if inliers:
                board_poses[entity] = average_transforms(inliers)
        camera_groups: dict[str, list[np.ndarray]] = defaultdict(list)
        for observation in observations:
            board_pose = board_poses[observation["entity_id"]]
            symmetry = observation["options"][observation["option_index"]]
            camera_groups[observation["image"]].append(
                observation["initial_pose"] @ symmetry @ np.linalg.inv(board_pose)
            )
        for image, candidates in camera_groups.items():
            reference = camera_poses[image]
            selected = [candidate for candidate in candidates if pose_distance(candidate, reference) < 8.0]
            if len(selected) >= 2:
                camera_poses[image] = average_transforms(selected)

    # Fix the world gauge by making the first entity's local frame the world frame.
    anchor_entity = sorted(board_poses)[0]
    world_rebase = np.linalg.inv(board_poses[anchor_entity])
    anchor_world_pose = np.linalg.inv(world_rebase)
    camera_poses = {image: pose @ anchor_world_pose for image, pose in camera_poses.items()}
    board_poses = {entity: world_rebase @ pose for entity, pose in board_poses.items()}
    board_poses[anchor_entity] = np.eye(4)
    return camera_poses, board_poses, entity_observations


def project_points(points: np.ndarray, camera_from_world: np.ndarray, world_from_entity: np.ndarray,
                   camera_params: np.ndarray) -> np.ndarray:
    log_fx, log_fy, cx, cy, k1, k2, p1, p2, k3 = camera_params
    fx, fy = math.exp(float(log_fx)), math.exp(float(log_fy))
    world = (world_from_entity[:3, :3] @ points.T).T + world_from_entity[:3, 3]
    camera_points = (camera_from_world[:3, :3] @ world.T).T + camera_from_world[:3, 3]
    z = camera_points[:, 2]
    safe_z = np.where(np.abs(z) < 1e-8, np.where(z < 0, -1e-8, 1e-8), z)
    x, y = camera_points[:, 0] / safe_z, camera_points[:, 1] / safe_z
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([fx * xd + cx, fy * yd + cy])


def pack_pose(transform: np.ndarray) -> np.ndarray:
    return np.r_[transform_rvec(transform), transform[:3, 3]]


def unpack_pose(values: np.ndarray) -> np.ndarray:
    return pose_from_rvec(values[:3], values[3:6])


def optimize_bundle(observations: list[dict], camera_poses: dict, board_poses: dict,
                    camera_matrix: np.ndarray, distortion: np.ndarray, image_size: tuple[int, int], progress):
    least_squares = load_scipy()
    images = sorted(camera_poses)
    entities = sorted(board_poses)
    anchor_entity = entities[0]
    camera_index = {name: index for index, name in enumerate(images)}
    board_index = {name: index for index, name in enumerate(entity for entity in entities if entity != anchor_entity)}
    camera_offset = 9
    board_offset = camera_offset + 6 * len(images)
    parameter_count = board_offset + 6 * len(board_index)
    params = np.zeros(parameter_count, dtype=np.float64)
    params[:9] = [math.log(camera_matrix[0, 0]), math.log(camera_matrix[1, 1]), camera_matrix[0, 2], camera_matrix[1, 2], *distortion]
    for image, index in camera_index.items():
        start = camera_offset + 6 * index
        params[start:start + 6] = pack_pose(camera_poses[image])
    for entity, index in board_index.items():
        start = board_offset + 6 * index
        params[start:start + 6] = pack_pose(board_poses[entity])

    residual_count = 2 * sum(len(item["image_points"]) for item in observations)
    try:
        from scipy.sparse import lil_matrix
    except ImportError as exc:
        raise RuntimeError("SciPy 稀疏矩阵模块未能加载。") from exc
    sparsity = lil_matrix((residual_count, parameter_count), dtype=np.int8)
    row = 0
    for observation in observations:
        count = len(observation["image_points"])
        block_rows = slice(row, row + 2 * count)
        sparsity[block_rows, :9] = 1
        cam_start = camera_offset + 6 * camera_index[observation["image"]]
        sparsity[block_rows, cam_start:cam_start + 6] = 1
        entity = observation["entity_id"]
        if entity in board_index:
            target_start = board_offset + 6 * board_index[entity]
            sparsity[block_rows, target_start:target_start + 6] = 1
        row += 2 * count
    sparsity = sparsity.tocsr()

    def unpack_all(values):
        intrinsics = values[:9]
        cameras = {
            image: unpack_pose(values[camera_offset + 6 * index:camera_offset + 6 * index + 6])
            for image, index in camera_index.items()
        }
        boards = {anchor_entity: np.eye(4)}
        for entity, index in board_index.items():
            start = board_offset + 6 * index
            boards[entity] = unpack_pose(values[start:start + 6])
        return intrinsics, cameras, boards

    def residual(values):
        intrinsics, cameras, boards = unpack_all(values)
        all_residuals = []
        for observation in observations:
            symmetry = observation["options"][observation["option_index"]]
            entity_points = (np.linalg.inv(symmetry[:3, :3]) @ (observation["grid_points"] - symmetry[:3, 3]).T).T
            predicted = project_points(entity_points, cameras[observation["image"]], boards[observation["entity_id"]], intrinsics)
            delta = predicted - observation["image_points"]
            all_residuals.append(delta.reshape(-1))
        return np.concatenate(all_residuals)

    width, height = image_size
    lower = np.full(parameter_count, -np.inf)
    upper = np.full(parameter_count, np.inf)
    lower[0:2] = math.log(100.0)
    upper[0:2] = math.log(max(width, height) * 10.0)
    lower[2:4] = [0.0, 0.0]
    upper[2:4] = [width, height]
    lower[4:9] = [-3.0, -3.0, -0.5, -0.5, -3.0]
    upper[4:9] = [3.0, 3.0, 0.5, 0.5, 3.0]

    progress("正在联合优化内参、畸变、24 张照片位姿和实体棋盘位姿…")
    started = time.monotonic()
    fit = least_squares(
        residual, params, jac_sparsity=sparsity, method="trf", tr_solver="lsmr",
        loss="soft_l1", f_scale=1.0, x_scale="jac", bounds=(lower, upper),
        max_nfev=45, ftol=1e-6, xtol=1e-6, gtol=1e-6,
    )
    elapsed = time.monotonic() - started
    intrinsics, cameras, boards = unpack_all(fit.x)
    return fit, intrinsics, cameras, boards, elapsed, residual


def project_with_result(observation: dict, cameras: dict, boards: dict, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    symmetry = observation["options"][observation["option_index"]]
    entity_points = (np.linalg.inv(symmetry[:3, :3]) @ (observation["grid_points"] - symmetry[:3, 3]).T).T
    predicted = project_points(entity_points, cameras[observation["image"]], boards[observation["entity_id"]], intrinsics)
    return predicted, entity_points


def choose_discrete_orientations(observations: list[dict], cameras: dict, boards: dict, intrinsics: np.ndarray) -> int:
    changes = 0
    for observation in observations:
        errors = []
        for option_index, symmetry in enumerate(observation["options"]):
            entity_points = (np.linalg.inv(symmetry[:3, :3]) @ (observation["grid_points"] - symmetry[:3, 3]).T).T
            predicted = project_points(entity_points, cameras[observation["image"]], boards[observation["entity_id"]], intrinsics)
            errors.append(float(np.mean(np.sum((predicted - observation["image_points"]) ** 2, axis=1))))
        best = int(np.argmin(errors))
        changes += best != observation["option_index"]
        observation["option_index"] = best
    return changes


def summarize_errors(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(values)),
        "rms_px": float(np.sqrt(np.mean(values * values))) if len(values) else None,
        "median_px": float(np.median(values)) if len(values) else None,
        "p95_px": float(np.percentile(values, 95)) if len(values) else None,
        "max_px": float(np.max(values)) if len(values) else None,
    }


def camera_pose_record(transform: np.ndarray) -> dict:
    camera_center = -transform[:3, :3].T @ transform[:3, 3]
    camera_to_world = np.linalg.inv(transform)
    return {
        "world_to_camera_rvec": transform_rvec(transform),
        "world_to_camera_tvec_mm": transform[:3, 3].tolist(),
        "camera_to_world_rotation_matrix": camera_to_world[:3, :3].tolist(),
        "camera_center_world_mm": camera_center.tolist(),
    }


def board_pose_record(transform: np.ndarray) -> dict:
    return {
        "entity_to_world_rvec": transform_rvec(transform),
        "entity_origin_world_mm": transform[:3, 3].tolist(),
        "entity_to_world_rotation_matrix": transform[:3, :3].tolist(),
    }


def calibrate_fourth(annotations: dict, correspondences: dict, image_dir: Path = IMAGE_DIR,
                     initial_result: dict | None = None, progress=lambda message: None) -> dict:
    from camera_calibration import calibrate_annotations, source_fingerprint

    started = time.monotonic()
    observations, image_size, skipped = prepare_observations(annotations, correspondences, image_dir)
    fingerprint = source_fingerprint(annotations, image_dir)
    if not initial_result or initial_result.get("source_fingerprint") != fingerprint:
        progress("第二步结果已过期，先更新独立棋盘标定作为初值…")
        initial_result = calibrate_annotations(annotations, image_dir, set(), progress)
    views, camera_matrix, distortion = load_initial_poses(observations, initial_result)
    progress("正在依据重复实体棋盘对齐照片位姿…")
    camera_poses, board_poses, entity_observations = initialize_poses(observations, views)
    fit_history = []
    stable_orientations = False
    for round_index in range(3):
        fit, intrinsics, camera_poses, board_poses, solve_seconds, residual = optimize_bundle(
            observations, camera_poses, board_poses, camera_matrix, distortion, image_size, progress,
        )
        camera_matrix = np.array([[math.exp(intrinsics[0]), 0, intrinsics[2]],
                                  [0, math.exp(intrinsics[1]), intrinsics[3]], [0, 0, 1]], dtype=np.float64)
        distortion = intrinsics[4:].copy()
        fit_history.append({
            "round": round_index + 1, "cost": float(fit.cost), "optimality": float(fit.optimality),
            "evaluations": int(fit.nfev), "status": int(fit.status), "message": str(fit.message),
            "elapsed_seconds": solve_seconds,
        })
        changes = choose_discrete_orientations(observations, camera_poses, board_poses, intrinsics)
        progress(f"联合优化第 {round_index + 1}/3 轮完成，方向修正 {changes} 个观测…")
        if changes == 0:
            stable_orientations = True
            break

    # The last orientation update, if any, gets one final fit.
    if fit_history and not stable_orientations and len(fit_history) < 3:
        fit, intrinsics, camera_poses, board_poses, solve_seconds, residual = optimize_bundle(
            observations, camera_poses, board_poses, camera_matrix, distortion, image_size, progress,
        )
        camera_matrix = np.array([[math.exp(intrinsics[0]), 0, intrinsics[2]],
                                  [0, math.exp(intrinsics[1]), intrinsics[3]], [0, 0, 1]], dtype=np.float64)
        distortion = intrinsics[4:].copy()
        fit_history.append({
            "round": len(fit_history) + 1, "cost": float(fit.cost), "optimality": float(fit.optimality),
            "evaluations": int(fit.nfev), "status": int(fit.status), "message": str(fit.message),
            "elapsed_seconds": solve_seconds,
        })

    image_errors: dict[str, list[float]] = defaultdict(list)
    entity_errors: dict[str, list[float]] = defaultdict(list)
    point_rows = []
    for observation in observations:
        predicted, entity_points = project_with_result(observation, camera_poses, board_poses, intrinsics)
        delta = observation["image_points"] - predicted
        errors = np.linalg.norm(delta, axis=1)
        image_errors[observation["image"]].extend(errors.tolist())
        entity_errors[observation["entity_id"]].extend(errors.tolist())
        for index, (grid, observed, projected, residual_px, error) in enumerate(zip(
            observation["grid"], observation["image_points"], predicted, delta, errors,
        )):
            point_rows.append({
                "image": observation["image"], "board_id": observation["board_id"],
                "entity_id": observation["entity_id"], "sheet_id": observation["sheet_id"],
                "slot_id": observation["slot_id"], "corner_index": index + 1,
                "grid_x": int(grid[0]), "grid_y": int(grid[1]),
                "observed_x_px": float(observed[0]), "observed_y_px": float(observed[1]),
                "projected_x_px": float(projected[0]), "projected_y_px": float(projected[1]),
                "dx_px": float(residual_px[0]), "dy_px": float(residual_px[1]), "error_px": float(error),
            })
    all_errors = np.asarray([row["error_px"] for row in point_rows])
    per_image = []
    for image in sorted(views):
        per_image.append({"image": image, **camera_pose_record(camera_poses[image]),
                          "pixel_error": summarize_errors(np.asarray(image_errors[image]))})
    per_entity = []
    for entity in sorted(board_poses):
        sheet, slot = map(int, entity[1:].split("-B"))
        per_entity.append({"entity_id": entity, "sheet_id": sheet, "slot_id": slot,
                           **board_pose_record(board_poses[entity]),
                           "pixel_error": summarize_errors(np.asarray(entity_errors[entity])),
                           "observations": len(entity_observations[entity])})
    return {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_fingerprint": fourth_source_fingerprint(annotations, correspondences, image_dir),
        "model": "Joint pinhole / Brown-Conrady bundle adjustment with fixed entity checkerboards",
        "coordinate_frame": "world frame is entity S01-B01 canonical checkerboard plane; +Z follows its chosen normal",
        "world_gauge_entity": sorted(board_poses)[0],
        "image_size_px": list(image_size),
        "square_size_mm": SQUARE_SIZE_MM,
        "observations": len(observations),
        "images": len(per_image),
        "entities": len(per_entity),
        "corners": len(point_rows),
        "unassigned_boxes": sum(item["reason"] == "未配对到实体棋盘" for item in skipped),
        "skipped": skipped,
        "camera_matrix": camera_matrix.tolist(),
        "intrinsics_px": {"fx": float(camera_matrix[0, 0]), "fy": float(camera_matrix[1, 1]),
                           "cx": float(camera_matrix[0, 2]), "cy": float(camera_matrix[1, 2])},
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "distortion_coefficients": distortion.tolist(),
        "pixel_error": summarize_errors(all_errors),
        "optimization": {"loss": "soft_l1", "f_scale_px": 1.0, "fit_history": fit_history,
                          "elapsed_seconds": time.monotonic() - started},
        "per_image": per_image,
        "per_entity": per_entity,
        "point_errors": point_rows,
    }


def points_csv(result: dict) -> str:
    import io
    output = io.StringIO(newline="")
    columns = ["image", "board_id", "entity_id", "sheet_id", "slot_id", "corner_index", "grid_x", "grid_y",
               "observed_x_px", "observed_y_px", "projected_x_px", "projected_y_px", "dx_px", "dy_px", "error_px"]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    # Point residual rows are attached by save_result's separate pass.
    writer.writerows(result.get("point_errors", []))
    return output.getvalue()


def point_cloud_rows(result: dict) -> list[dict]:
    """Return every canonical inner corner and camera center in world millimeters."""
    rows = []
    square = float(result.get("square_size_mm", SQUARE_SIZE_MM))
    for entity in result.get("per_entity", []):
        rotation = np.asarray(entity["entity_to_world_rotation_matrix"], dtype=np.float64)
        origin = np.asarray(entity["entity_origin_world_mm"], dtype=np.float64)
        for gy in range(11):
            for gx in range(8):
                point = rotation @ np.array([gx * square, gy * square, 0.0]) + origin
                rows.append({"type": "checkerboard_corner", "id": f"{entity['entity_id']}-G{gx:02d}-{gy:02d}",
                             "image": "", "entity_id": entity["entity_id"], "grid_x": gx, "grid_y": gy,
                             "x_world_mm": float(point[0]), "y_world_mm": float(point[1]), "z_world_mm": float(point[2])})
    for camera in result.get("per_image", []):
        center = camera["camera_center_world_mm"]
        rows.append({"type": "camera_center", "id": f"camera-{camera['image']}", "image": camera["image"],
                     "entity_id": "", "grid_x": "", "grid_y": "", "x_world_mm": float(center[0]),
                     "y_world_mm": float(center[1]), "z_world_mm": float(center[2])})
    return rows


def point_cloud_csv(result: dict) -> str:
    import io
    columns = ["type", "id", "image", "entity_id", "grid_x", "grid_y", "x_world_mm", "y_world_mm", "z_world_mm"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(point_cloud_rows(result))
    return output.getvalue()


def save_result(result: dict, output_dir: Path = ARTIFACTS_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / RESULT_PATH.name
    csv_path = output_dir / POINTS_PATH.name
    point_errors = result.pop("point_errors", [])
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path.write_text(points_csv({"point_errors": point_errors}), encoding="utf-8-sig")
    return json_path, csv_path


def run_from_disk(progress=lambda message: None) -> dict:
    annotations = read_json(ANNOTATIONS_PATH)
    correspondences = read_json(CORRESPONDENCES_PATH)
    initial = read_json(INITIAL_RESULT_PATH) if INITIAL_RESULT_PATH.is_file() else None
    result = calibrate_fourth(annotations, correspondences, IMAGE_DIR, initial, progress)
    save_result(result)
    return result


if __name__ == "__main__":
    answer = run_from_disk(lambda message: print(message, flush=True))
    print(json.dumps({key: answer[key] for key in ("images", "observations", "entities", "corners", "intrinsics_px", "distortion_coefficients", "pixel_error", "optimization")}, ensure_ascii=False, indent=2))
