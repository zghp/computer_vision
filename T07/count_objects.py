"""
Count the main objects in an image (PyQt5 + Qt Designer).
"""
import os
import sys

import cv2
import numpy as np
from PyQt5 import uic
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QFileDialog, QMainWindow

UI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "count_objects.ui")


# ------------------------------- processing ---------------------------------
def is_light_background(gray):
    """look at the pixels on the image border: if tehy are mostly bright then the background is light"""
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return border.mean() > 127


def make_binary(image, blur, threshold, dilate, background):
    """grayscale -> blur -> threshold -> dilate; the resutl must have a black background
    background: 0 = auto detect, 1 = light, 2 = dark"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if background == 0:
        invert = is_light_background(gray)
    else:
        invert = background == 1
    if blur > 1:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    # light background (like the toys picture) -> THRESH_BINARY_INV, dark background -> THRESH_BINARY
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _ret, binary = cv2.threshold(gray, threshold, 255, mode)
    if dilate > 0:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=dilate)
    return binary


def find_objects(binary, min_area):
    """outer contours only and the small ones are ignored"""
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def draw_objects(shape, contours):
    """new black image: each contour filled with a colour + its number in the center"""
    result = np.zeros((shape[0], shape[1], 3), np.uint8)
    np.random.seed(1)  # same colours every time
    for i, c in enumerate(contours):
        colour = tuple(int(v) for v in np.random.randint(50, 256, 3))
        cv2.drawContours(result, contours, i, colour, -1)  # thickness -1 = filled

    for i, c in enumerate(contours):
        (x, y), _radius = cv2.minEnclosingCircle(c)
        text = str(i + 1)
        # move the text so its middle (not its corner) sits on the centre of the circle
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        position = (int(x - w / 2), int(y + h / 2))
        cv2.putText(result, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return result


def to_pixmap(image):
    """convert an OpenCV image (gray or BGR) to a QPixmap"""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


# ------------------------------- window ---------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi(UI_FILE, self)
        self.photo = None
        self.result = None

        self.btnLoad.clicked.connect(self.on_btn_load)
        self.btnSave.clicked.connect(self.on_btn_save)
        self.comboBackground.currentIndexChanged.connect(self.update_result)
        for slider in (self.sliderBlur, self.sliderThreshold, self.sliderDilate, self.sliderArea):
            slider.valueChanged.connect(self.update_result)

    def odd_blur_size(self):
        """the Gaussian kernel size must be odd (1, 3, 5, ...)"""
        k = self.sliderBlur.value()
        if k % 2 == 0:
            k = k + 1
        return k

    def update_result(self):
        # values next to the sliders
        self.labelBlur.setText(str(self.odd_blur_size()))
        self.labelThreshold.setText(str(self.sliderThreshold.value()))
        self.labelDilate.setText(str(self.sliderDilate.value()))
        self.labelArea.setText(str(self.sliderArea.value()))
        if self.photo is None:
            return

        binary = make_binary(self.photo, self.odd_blur_size(), self.sliderThreshold.value(),
                             self.sliderDilate.value(), self.comboBackground.currentIndex())
        contours = find_objects(binary, self.sliderArea.value())
        self.result = draw_objects(self.photo.shape, contours)

        self.labelCount.setText("Objects found: " + str(len(contours)))
        self.show_image(self.photo, self.labelOriginal)
        self.show_image(binary, self.labelBinary)
        self.show_image(self.result, self.labelResult)

    @staticmethod
    def show_image(image, label):
        label.setPixmap(to_pixmap(image).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ------------------------------- buttons ---------------------------------
    def on_btn_load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load image", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # works with any path name
        if image is not None:
            self.photo = image
            self.update_result()

    def on_btn_save(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save", "counted.png", "PNG (*.png);;JPG (*.jpg)")
        if path:
            cv2.imwrite(path, self.result)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
