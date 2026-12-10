"""
Draw on a live webcam stream with a coloured object (PyQt5 + Qt Designer).

Find teh object by its colour in HSV space.
Its centre is followed from frame to frame and the path is drawn as a line.
Writing can be turned on/off with a checkbox nd a button deletes the whole drawing.
"""

import os
import sys

import cv2
import numpy as np
from PyQt5 import uic
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QMainWindow

UI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "draw_on_webcam.ui")
WIDTH, HEIGHT = 640, 480   # working frame size
LINE_COLOUR = (255, 0, 0)  # blue (B, G, R)
LINE_THICKNESS = 5
MIN_AREA = 150             # smaller blobs are treated as noise
MAX_JUMP = 100             # pixels; a bigger jump between 2 frames is not connected


# ------------------------------- processing ---------------------------------
def make_mask(frame, low, high):
    """BGR -> HSV -> keep only the chosen colour; returns 255 = object, 0 = rest"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # remove dots
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # close gaps
    return mask


def find_object_centre(mask):
    """centre of the biggest blob (from image moments), or None if nothing big enough"""
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < MIN_AREA:
        return None
    m = cv2.moments(biggest)
    return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])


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
        self.camera = None
        self.last_point = None
        # the drawing is kept separately from the video: 255 = a line pixel
        self.drawing = np.zeros((HEIGHT, WIDTH), np.uint8)

        self.btnOpen.clicked.connect(self.on_btn_open)
        self.btnDelete.clicked.connect(self.on_btn_delete)
        for name in ("LowH", "HighH", "LowS", "HighS", "LowV", "HighV"):
            slider = getattr(self, "slider" + name)
            label = getattr(self, "label" + name)
            slider.valueChanged.connect(label.setNum)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

    def next_frame(self):
        ok, frame = self.camera.read()
        if not ok:
            return
        frame = cv2.resize(cv2.flip(frame, 1), (WIDTH, HEIGHT))   # mirror image

        # 1. find the coloured object
        low = (self.sliderLowH.value(), self.sliderLowS.value(), self.sliderLowV.value())
        high = (self.sliderHighH.value(), self.sliderHighS.value(), self.sliderHighV.value())
        mask = make_mask(frame, low, high)
        centre = find_object_centre(mask)

        # 2. add a line segment to the drawing
        self.update_drawing(centre)

        # 3. put the drawing on top of the video and display
        result = frame.copy()
        result[self.drawing > 0] = LINE_COLOUR
        if centre is not None:
            cv2.circle(result, centre, 5, (255, 255, 255), -1)   # shows the "pen tip"
        self.show_image(result, self.labelResult)
        self.show_image(frame, self.labelCamera)
        self.show_image(mask, self.labelMask)

    def update_drawing(self, centre):
        """connect the previous position with the current one, only if writing is enabled"""
        if centre is None or not self.checkWriting.isChecked():
            self.last_point = None   # "pen up": the next line starts from a new place
            return
        if self.last_point is not None:
            jump = np.hypot(centre[0] - self.last_point[0], centre[1] - self.last_point[1])
            if jump <= MAX_JUMP:
                cv2.line(self.drawing, self.last_point, centre, 255, LINE_THICKNESS)
        self.last_point = centre

    @staticmethod
    def show_image(image, label):
        label.setPixmap(to_pixmap(image).scaled(label.size(), Qt.KeepAspectRatio))

    # ------------------------------- buttons ---------------------------------
    def on_btn_open(self):
        if self.timer.isActive():
            return
        # on Windows DirectShow opens the webcam much faster than the default
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.camera = cv2.VideoCapture(0, backend)
        if not self.camera.isOpened():
            self.labelResult.setText("No camera found (is it used by another app?)")
            return
        self.timer.start(30)   # abt 30 frames per second

    def on_btn_delete(self):
        self.drawing[:] = 0
        self.last_point = None

    def closeEvent(self, event):
        self.timer.stop()
        if self.camera is not None:
            self.camera.release()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
