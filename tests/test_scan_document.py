from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np


SCANNER = Path(__file__).resolve().parents[1] / "document_scanning" / "scan_document.py"
MARKER_HALF_SIZE = 11


def make_page_photo(width, height, corners):
    page = np.full((height, width, 3), 245, dtype=np.uint8)
    # The squares start seven pixels in from the paper edges.
    left, right = 18, width - 19
    top, bottom = 18, height - 19
    center_x, center_y = width // 2, height // 2
    markers = {
        "top left": (left, top), "top edge": (center_x, top), "top right": (right, top),
        "left edge": (left, center_y), "right edge": (right, center_y),
        "bottom left": (left, bottom), "bottom edge": (center_x, bottom),
        "bottom right": (right, bottom),
    }
    for x, y in markers.values():
        cv2.rectangle(
            page, (x - MARKER_HALF_SIZE, y - MARKER_HALF_SIZE),
            (x + MARKER_HALF_SIZE, y + MARKER_HALF_SIZE), (15, 30, 220), thickness=-1,
        )
    cv2.circle(page, (center_x, center_y), 75, (215, 70, 20), thickness=-1)
    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(source, np.float32(corners))
    photo = cv2.warpPerspective(page, matrix, (1200, 1000), borderValue=(30, 38, 42))
    return photo, markers


class ScanDocumentTests(unittest.TestCase):
    def run_scan(self, photo, *options):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "photo.png"
            output = Path(directory) / "scan.png"
            source.write_bytes(cv2.imencode(".png", photo)[1].tobytes())
            command = [sys.executable, str(SCANNER), "-i", str(source), "-o", str(output), *options]
            result = subprocess.run(command, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            return cv2.imdecode(np.frombuffer(output.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

    def assert_page_content(self, scan, page_width, page_height, markers):
        height, width = scan.shape[:2]
        scale_x, scale_y = width / page_width, height / page_height
        marker_size = 2 * MARKER_HALF_SIZE + 1
        expected_area = marker_size**2 * scale_x * scale_y
        red = cv2.inRange(scan, (0, 0, 150), (90, 100, 255))
        for name, (x, y) in markers.items():
            with self.subTest(marker=name):
                x, y = round(x * scale_x), round(y * scale_y)
                window = red[max(0, y - 32):y + 33, max(0, x - 32):x + 33]
                self.assertGreaterEqual(cv2.countNonZero(window), 0.87 * expected_area)
                _, _, mark_width, mark_height = cv2.boundingRect(window)
                self.assertGreaterEqual(mark_width, 0.88 * marker_size * scale_x)
                self.assertGreaterEqual(mark_height, 0.88 * marker_size * scale_y)

        blue = cv2.inRange(scan, (150, 0, 0), (255, 125, 80))
        _, _, diameter_x, diameter_y = cv2.boundingRect(blue)
        self.assertGreater(diameter_y, 0)
        self.assertAlmostEqual(diameter_x / diameter_y, 1.0, delta=0.04)

    def test_paper_sizes_preserve_page_content(self):
        portrait = [(360, 118), (837, 175), (894, 768), (224, 811)]
        landscape = [(230, 207), (918, 123), (1048, 689), (124, 760)]
        cases = [
            (630, 891, portrait, ["--paper", "a4"]),
            (891, 630, landscape, ["--paper", "a4", "--orientation", "landscape"]),
            (680, 880, portrait, ["--paper", "letter", "--orientation", "portrait"]),
            (880, 680, landscape, ["--paper", "letter", "--orientation", "landscape"]),
        ]
        for width, height, corners, options in cases:
            with self.subTest(options=options):
                photo, markers = make_page_photo(width, height, corners)
                scan = self.run_scan(photo, *options)
                out_height, out_width = scan.shape[:2]
                self.assertLessEqual(abs(out_width - out_height * width / height), 0.5)
                self.assert_page_content(scan, width, height, markers)

    def test_estimated_size_is_still_available(self):
        corners = [(360, 118), (837, 175), (894, 768), (224, 811)]
        photo, _ = make_page_photo(630, 891, corners)
        scan = self.run_scan(photo)
        height, width = scan.shape[:2]
        self.assertAlmostEqual(width, 671, delta=8)
        self.assertAlmostEqual(height, 706, delta=8)

    def test_invalid_options_report_errors(self):
        for options, message in (
            (["--paper", "legal"], "invalid choice: 'legal'"),
            (["--orientation", "square"], "invalid choice: 'square'"),
            (["--orientation", "landscape"], "--orientation requires --paper"),
        ):
            with self.subTest(options=options):
                result = subprocess.run(
                    [sys.executable, str(SCANNER), *options],
                    capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
