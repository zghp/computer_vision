"""
Put a Santa hat on every face found in a photo (dlib + OpenCV)

Steps:
    1. detect the faces with dlib (HOG + linear SVM)
    2. find the outer eye corners with the 5 landmark model -> centre of the face
    3. resize the hat according to the face width
    4. use a binary mask to cut a hole in the ROI and add the hat in it

Files needed in the same folder as this script:
    face_photo.jpeg (or give another one with --photo)
    caciula.jpg (the hat on a black background)
    shape_predictor_5_face_landmarks.dat (downloaded automatically on the first run)

Usage:
    python santa_hat.py
    python santa_hat.py --photo me.png --width 2.5 --drop 0.65 --shift 0.4
"""
import argparse
import bz2
import os
import sys
import urllib.request

import cv2
import dlib
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HAT_PATH = os.path.join(HERE, "caciula.jpg")
MODEL_PATH = os.path.join(HERE, "shape_predictor_5_face_landmarks.dat")
RESULT_PATH = os.path.join(HERE, "result.jpg")
# official dlib models repository
MODEL_URL = ("https://raw.githubusercontent.com/davisking/dlib-models/master/"
             "shape_predictor_5_face_landmarks.dat.bz2")

MAX_SIDE = 1600  # bigger photos (phone camera) are scaled down, otherwise detection is slow


# ------------------------------- settings you can change ---------------------------------
HAT_WIDTH = 2.45    # hat width / face width (bigger = bigger hat)
HAT_HEIGHT = 0.55   # hat height / hat width (bigger = taller hat)
HAT_DROP = 0.68     # bigger = hat moves down
HAT_SHIFT = 0.43    # bigger = hat moves left

WINDOW_SIZE = (9, 7)          # width, height in inches
ROW_HEIGHTS = [1, 0.75, 0.75, 2]  # relative height of the 4 rows, the last one is the result
RESULT_GAP = 0.2              # empty space above the result (bigger = more space)
ALIGN = "C"                   # "W" = left, "C" = centre, "E" = right


# ------------------------------- loading ---------------------------------
def read_image(path):
    """read a BGR image; works with any path name, stops if the file is missing or broken"""
    image = None
    if os.path.isfile(path):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        sys.exit("Cannot read the image: " + path)
    return image


def limit_size(image):
    """scale the photo down if its longest side is bigger than MAX_SIDE"""
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def download_model():
    """download the landmark model and unzip it next to the script"""
    print("Downloading the landmark model...")
    with urllib.request.urlopen(MODEL_URL) as response:
        data = bz2.decompress(response.read())
    with open(MODEL_PATH, "wb") as file:
        file.write(data)


# ------------------------------- processing ---------------------------------
def make_hat_mask(hat):
    """binary mask: white = hat, black = background"""
    gray = cv2.cvtColor(hat, cv2.COLOR_BGR2GRAY)
    # 20 instead of 1 -> removes most of the dark outline left by the jpg compression
    _ret, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    return mask


def add_hat(photo, face, shape, hat, mask, args):
    """
    add the hat for one face, directly on the photo
    returns the intermediate images (for the plot) or None if the hat is completely outside
    """
    face_width = face.width()

    # outer eye corners (points 0 and 2) -> centre of the face
    right_eye = shape.part(0)
    left_eye = shape.part(2)
    center_x = (right_eye.x + left_eye.x) // 2

    # the hat size depends only on the face size, so it works for any photo
    hat_width = int(face_width * args.width)
    hat_height = int(hat_width * args.height)
    hat_resized = cv2.resize(hat, (hat_width, hat_height))
    mask_resized = cv2.resize(mask, (hat_width, hat_height), interpolation=cv2.INTER_NEAREST)

    # where the hat goes in the photo (these can be outside the photo)
    x1 = center_x - int(hat_width * args.shift)
    y2 = face.top() + int(face_width * args.drop)
    x2 = x1 + hat_width
    y1 = y2 - hat_height

    # keep only the part which is inside the photo
    photo_h, photo_w = photo.shape[:2]
    left, top = max(x1, 0), max(y1, 0)
    right, bottom = min(x2, photo_w), min(y2, photo_h)
    if left >= right or top >= bottom:
        return None

    roi = photo[top:bottom, left:right]
    roi_copy = roi.copy()
    # cut the same part from the hat and from the mask
    hat_part = hat_resized[top - y1:bottom - y1, left - x1:right - x1]
    mask_part = mask_resized[top - y1:bottom - y1, left - x1:right - x1]
    mask_inv = cv2.bitwise_not(mask_part)

    # background with a black hole + only the hat pixels
    background = cv2.bitwise_and(roi, roi, mask=mask_inv)
    foreground = cv2.bitwise_and(hat_part, hat_part, mask=mask_part)
    combined = cv2.add(background, foreground)

    # put the ROI back in the photo
    photo[top:bottom, left:right] = combined

    return {"Resized hat": hat_resized, "Mask": mask_resized, "Inverted mask": mask_inv,
            "ROI": roi_copy, "Masked ROI": background, "Hat added in ROI": combined}


# ------------------------------- display ---------------------------------
def show_steps(original, steps, result):
    """plot the intermediate images on 4 rows, the final result being the biggest"""
    rows = [
        {"Original": original},
        {name: steps[name] for name in ("Resized hat", "Mask", "Inverted mask")},
        {name: steps[name] for name in ("ROI", "Masked ROI", "Hat added in ROI")},
        {"Happy Holidays!": result},
    ]
    fig = plt.figure(figsize=WINDOW_SIZE, constrained_layout=True)
    # 3 columns; the row heights come from ROW_HEIGHTS
    # an extra empty row before the last one makes the space above the result
    heights = ROW_HEIGHTS[:3] + [RESULT_GAP] + ROW_HEIGHTS[3:]
    grid = fig.add_gridspec(len(heights), 3, height_ratios=heights)
    for row, images in zip((0, 1, 2, 4), rows):  # grid row 3 stays empty
        for column, (title, image) in enumerate(images.items()):
            # a row with a single image uses the whole width
            cell = grid[row, :] if len(images) == 1 else grid[row, column]
            ax = fig.add_subplot(cell)
            if image.ndim == 2:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.set_anchor(ALIGN)
            ax.axis("off")
    plt.show()


# ------------------------------- main ---------------------------------
def main():
    parser = argparse.ArgumentParser(description="Add a Santa hat to a photo")
    parser.add_argument("--photo", default=os.path.join(HERE, "face_photo.jpeg"))
    # parameters to adjust until the hat fits
    parser.add_argument("--width", type=float, default=HAT_WIDTH, help="hat width / face width")
    parser.add_argument("--height", type=float, default=HAT_HEIGHT, help="hat height / hat width")
    parser.add_argument("--drop", type=float, default=HAT_DROP,
                        help="how far the hat goes down over the face (bigger = lower)")
    parser.add_argument("--shift", type=float, default=HAT_SHIFT,
                        help="part of the hat left of the face centre (bigger = hat moves left)")
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        download_model()

    original = limit_size(read_image(args.photo))
    hat = read_image(HAT_PATH)
    mask = make_hat_mask(hat)

    # dlib works with RGB images
    rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(MODEL_PATH)
    faces = detector(rgb, 1)  # 1 = upsample the image once before detection
    print("Number of faces detected:", len(faces))
    if len(faces) == 0:
        sys.exit("No face found, try a photo where you look at the camera.")

    result = original.copy()
    steps = None
    for face in faces:
        shape = predictor(rgb, face)
        face_steps = add_hat(result, face, shape, hat, mask, args)
        steps = face_steps or steps

    cv2.imencode(".jpg", result)[1].tofile(RESULT_PATH)
    print("Saved:", RESULT_PATH)

    if steps is not None:
        show_steps(original, steps, result)


if __name__ == "__main__":
    main()
