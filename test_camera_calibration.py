"""Check geometry and calibration against known synthetic camera/plane data."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image, ImageOps

import camera_calibration as calibration
import calibration_labeler as labeler


def synthetic_dataset(root: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    camera = np.array([[1050., 0, 640.], [0, 1080., 480.], [0, 0, 1.]])
    distortion = np.array([.08, -.06, .001, -.002, .025])
    grid = np.mgrid[0:8, 0:11].T.reshape(-1, 2)
    annotations = {"boxes": {}, "image_sizes": {}, "coordinate_system": "normalized_image"}
    rng = np.random.default_rng(4)
    for photo in range(8):
        name = f"photo-{photo}.jpg"
        orientation = 6 if photo % 3 == 0 else 1
        exif = Image.Exif(); exif[274] = orientation
        Image.new("RGB", (1280, 960)).save(root / name, exif=exif)
        transform, size = calibration.orientation_transform(1280, 960, orientation)
        annotations["image_sizes"][name] = dict(zip(["width", "height"], size))
        boxes = []
        for board in range(4):
            # Different tilted planes in each photo; keep irregular partial grids.
            indices = grid if board % 2 == 0 else grid[grid[:, 0] + grid[:, 1] > 5]
            obj = np.column_stack([indices * 10., np.zeros(len(indices))]).astype(np.float32)
            rvec = np.array([rng.uniform(-.65, .65), rng.uniform(-.65, .65), rng.uniform(-.3, .3)])
            tvec = np.array([rng.uniform(-270, 180), rng.uniform(-180, 100), rng.uniform(650, 950)])
            raw, _ = cv2.projectPoints(obj, rvec, tvec, camera, distortion)
            corners = calibration.transform_points(raw, transform) / size
            boxes.append({"corners": corners.tolist(), "grid_indices": indices.tolist(), "partial": board % 2 == 1, "needs_review": board % 2 == 1})
        annotations["boxes"][name] = boxes
    return annotations, camera, distortion


class CalibrationGeometryTests(unittest.TestCase):
    def test_all_exif_orientations_match_pillow_pixel_centers(self):
        raw = np.arange(35, dtype=np.uint8).reshape(5, 7)
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                image = Image.fromarray(raw)
                image.getexif()[274] = orientation
                oriented = np.asarray(ImageOps.exif_transpose(image))
                transform, size = calibration.orientation_transform(7, 5, orientation)
                self.assertEqual(oriented.shape, (size[1], size[0]))
                points = np.array([[x, y] for y in range(5) for x in range(7)])
                mapped = calibration.transform_points(points, transform).astype(int)
                np.testing.assert_array_equal(oriented[mapped[:, 1], mapped[:, 0]], raw.reshape(-1))
                np.testing.assert_allclose(calibration.transform_points(mapped, np.linalg.inv(transform)), points)

    def test_millimeter_residual_recovers_known_offsets_on_tilted_plane(self):
        camera = np.array([[1300., 0, 800.], [0, 1250., 600.], [0, 0, 1.]])
        distortion = np.array([.12, -.08, .001, -.002, .03])
        obj = np.array([[0., 0, 0], [10, 0, 0], [20, 10, 0], [30, 20, 0], [40, 30, 0], [50, 40, 0]])
        offset = np.array([[.1, -.2], [-.3, .4], [.5, .6], [-.7, -.8], [.9, -.1], [.2, .3]])
        perturbed = obj.copy(); perturbed[:, :2] += offset
        rvec, tvec = np.array([.4, -.35, .12]), np.array([-80., -30, 650.])
        measured, _ = cv2.projectPoints(perturbed, rvec, tvec, camera, distortion)
        actual = calibration.plane_residuals(obj, measured, rvec, tvec, camera, distortion)
        np.testing.assert_allclose(actual, offset, atol=1e-7)

    def test_independent_planes_partial_boards_and_photo_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations, camera, distortion = synthetic_dataset(root)
            result = calibration.calibrate_annotations(annotations, root)
            self.assertEqual(result["boards"], 32)
            self.assertEqual(result["partial_boards"], 16)
            self.assertEqual(result["skipped"], [])
            np.testing.assert_allclose(result["camera_matrix"], camera, atol=.05)
            np.testing.assert_allclose(result["distortion_coefficients"], distortion, atol=.001)
            self.assertLess(result["pixel_error"]["rms_px"], .001)
            self.assertLess(result["plane_error"]["rms_mm"], .001)
            self.assertEqual(result["plane_error"]["count"], result["corners"])
            validation = result["validation"]
            self.assertEqual(validation["status"], "ok")
            self.assertEqual(validation["evaluated_boards"], 4 * len(validation["test_images"]))
            self.assertEqual(validation["train_boards"] + validation["test_boards"], 32)
            self.assertLess(validation["plane_error"]["rms_mm"], .001)
            for board in result["per_board"]:
                rows = np.asarray(board["points"])
                np.testing.assert_allclose(rows[:, 2:4], rows[:, 4:6], atol=1e-5)
                self.assertEqual(len(board["tvec_mm"]), 3)
            rows = list(csv.reader(io.StringIO(calibration.points_csv(result))))
            self.assertEqual(len(rows) - 1, result["corners"])
            self.assertEqual(rows[0][-3:], ["dx_mm", "dy_mm", "error_mm"])
            calibration.save_result(result, root / "output")
            saved = json.loads((root / "output/web_camera_calibration.json").read_text())
            self.assertEqual(saved["corners"], result["corners"])

    def test_invalid_pairs_are_explained_and_exclusions_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations, _, _ = synthetic_dataset(root)
            annotations["boxes"]["photo-0.jpg"][0]["grid_indices"][1] = [0, 0]
            annotations["boxes"]["photo-0.jpg"][1]["corners"][0] = [float("nan"), .5]
            views, skipped, _ = calibration.prepare_views(annotations, root, {"photo-1.jpg::2"})
            self.assertEqual(len(views), 29)
            self.assertEqual(len(skipped), 3)
            self.assertTrue(any(row["reason"] == "手动排除" for row in skipped))
            annotations["image_sizes"]["photo-0.jpg"] = {"width": 1280, "height": 960}
            with self.assertRaisesRegex(ValueError, "尺寸"):
                calibration.prepare_views(annotations, root, set())

    def test_api_runs_exports_and_marks_changed_annotations_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations, _, _ = synthetic_dataset(root)
            annotation_path = root / "boxes.json"
            annotation_path.write_text(json.dumps(annotations))
            with patch.multiple(labeler, IMAGE_DIR=root, BOXES_PATH=annotation_path, ARTIFACTS_DIR=root / "output", CALIBRATION_JOB={"running": False, "message": "尚未计算", "error": None}):
                with patch.object(labeler.Handler, "log_message", lambda *args: None):
                    server = labeler.ThreadingHTTPServer(("127.0.0.1", 0), labeler.Handler)
                    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
                    base = f"http://127.0.0.1:{server.server_port}"

                    def request(route, payload=None):
                        body = None if payload is None else json.dumps(payload).encode()
                        with urlopen(Request(base + route, data=body, headers={"Content-Type": "application/json"}), timeout=15) as response:
                            return response.read()

                    try:
                        self.assertIn("逐点误差".encode(), request("/calibration"))
                        with self.assertRaises(HTTPError) as missing:
                            request("/api/calibration/export.json")
                        self.assertEqual(missing.exception.code, 404)
                        self.assertIsNone(json.loads(request("/api/calibration"))["result"])
                        request("/api/calibration", {})
                        deadline = time.monotonic() + 15
                        while True:
                            status = json.loads(request("/api/calibration"))
                            if not status["running"] or time.monotonic() > deadline:
                                break
                            time.sleep(.05)
                        self.assertFalse(status["running"])
                        self.assertIsNone(status["error"])
                        self.assertFalse(status["stale"])
                        self.assertEqual(json.loads(request("/api/calibration/export.json"))["boards"], 32)
                        rows = list(csv.reader(io.StringIO(request("/api/calibration/points.csv").decode("utf-8-sig"))))
                        self.assertEqual(len(rows) - 1, status["result"]["corners"])
                        annotations["boxes"]["photo-0.jpg"].pop()
                        annotation_path.write_text(json.dumps(annotations))
                        self.assertTrue(json.loads(request("/api/calibration"))["stale"])
                    finally:
                        server.shutdown(); server.server_close(); worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
