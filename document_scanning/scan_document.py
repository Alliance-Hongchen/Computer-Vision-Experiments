import argparse
from pathlib import Path

import cv2
import numpy as np


PAPER_SIZES = {"a4": (210, 297), "letter": (8.5, 11)}


def resize_to_height(image, height):
    original_height, original_width = image.shape[:2]
    width = max(1, round(original_width * height / original_height))
    interpolation = cv2.INTER_AREA if height < original_height else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def show_images(**images):
    for title, image in images.items():
        cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def find_document_contour(edges):
    # Bridge small gaps in the detected edges so the page forms a closed contour.
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(corners) == 4 and cv2.isContourConvex(corners):
            return corners
    return None


def four_point_transform(image, points, aspect_ratio=None):
    # Sort clockwise, starting with the corner nearest the top-left.
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    ordered = points[np.argsort(angles)]
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)
    if aspect_ratio is None:
        top_left, top_right, bottom_right, bottom_left = ordered
        top_width = np.linalg.norm(top_right - top_left)
        bottom_width = np.linalg.norm(bottom_right - bottom_left)
        left_height = np.linalg.norm(bottom_left - top_left)
        right_height = np.linalg.norm(bottom_right - top_right)
        width = max(2, round(max(top_width, bottom_width)))
        height = max(2, round(max(left_height, right_height)))
    else:
        # Use the captured page area as the pixel budget, independent of its target ratio.
        area = cv2.contourArea(ordered)
        height = max(2, round(np.sqrt(area / aspect_ratio)))
        width = max(2, round(height * aspect_ratio))
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def main():
    parser = argparse.ArgumentParser(description="Correct the perspective of a document photo.")
    parser.add_argument("-i", "--image", type=Path, default=Path("picture.jpg"),
                        help="path to the image to scan")
    parser.add_argument("-o", "--output", type=Path,
                        help="save the scan to this path without opening windows")
    parser.add_argument(
        "--paper", choices=PAPER_SIZES,
        help="use the A4 or US Letter aspect ratio; without this option, estimated dimensions "
             "may not match the actual paper proportions",
    )
    parser.add_argument(
        "--orientation", choices=("portrait", "landscape"),
        help="paper orientation (requires --paper; default: portrait)",
    )
    args = parser.parse_args()

    if args.orientation is not None and args.paper is None:
        parser.error("--orientation requires --paper")
    aspect_ratio = None
    if args.paper is not None:
        paper_width, paper_height = PAPER_SIZES[args.paper]
        if args.orientation == "landscape":
            paper_width, paper_height = paper_height, paper_width
        aspect_ratio = paper_width / paper_height

    try:
        image_bytes = np.frombuffer(args.image.read_bytes(), dtype=np.uint8)
        original = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        original = None
    if original is None:
        parser.exit(1, f"Error: could not read input image '{args.image}'.\n")

    preview = resize_to_height(original, min(original.shape[0], 500))
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 200)

    if args.output is None:
        print("STEP 1: Edge detection")
        show_images(Image=preview, Edged=edges)

    contour = find_document_contour(edges)
    if contour is None:
        parser.exit(1, "Error: no four-sided document contour found.\n")

    if args.output is None:
        print("STEP 2: Find the document outline")
        cv2.drawContours(preview, [contour], -1, (0, 255, 0), 2)
        show_images(Outline=preview)

    scale = np.array(
        [original.shape[1] / preview.shape[1], original.shape[0] / preview.shape[0]],
        dtype=np.float32,
    )
    points = contour.reshape(4, 2).astype(np.float32) * scale
    scanned = four_point_transform(original, points, aspect_ratio)

    if args.output is None:
        print("STEP 3: Apply perspective transform")
        show_images(Original=resize_to_height(original, 650),
                    Scanned=resize_to_height(scanned, 650))
        return

    try:
        encoded, buffer = cv2.imencode(args.output.suffix, scanned)
        if not encoded:
            parser.exit(1, f"Error: could not encode output image '{args.output}'.\n")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(buffer.tobytes())
    except (OSError, cv2.error):
        parser.exit(1, f"Error: could not write output image '{args.output}'.\n")


if __name__ == "__main__":
    main()
