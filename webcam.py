"""A local, opt-in OpenCV demo. Images and labels stay in memory for this session."""

import argparse
from pathlib import Path

import cv2
import numpy as np

SIZE = (128, 128)
MIN_SAMPLES = 5
MAX_SAMPLES = 30


def prepare(gray, box):
    """Crop the detected face, resize it and reduce changes in lighting."""
    x, y, w, h = box
    crop = gray[y:y + h, x:x + w]
    return cv2.equalizeHist(cv2.resize(crop, SIZE, interpolation=cv2.INTER_AREA))


class Gallery:
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.samples = {}
        self.model = None

    def add(self, label, patch):
        samples = self.samples.setdefault(label, [])
        if len(samples) >= MAX_SAMPLES:
            return False
        samples.append(patch.copy())
        self.model = None
        return True

    def train(self):
        if not self.samples or min(map(len, self.samples.values())) < MIN_SAMPLES:
            raise ValueError(f"Collect {MIN_SAMPLES} images per enrolled label first")
        faces, labels = [], []
        for label, patches in sorted(self.samples.items()):
            faces.extend(patches)
            labels.extend([label] * len(patches))
        self.model = cv2.face.LBPHFaceRecognizer_create()
        self.model.train(faces, np.array(labels, dtype=np.int32))

    def match(self, patch):
        if self.model is None:
            raise ValueError("Train the model first")
        label, distance = self.model.predict(patch)
        return (label if distance <= self.cutoff else None), distance


def run(camera, cutoff):
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(xml))
    if detector.empty() or not hasattr(cv2, "face"):
        raise RuntimeError("Install opencv-contrib-python in a fresh environment")
    capture = cv2.VideoCapture(camera)
    gallery = Gallery(cutoff)
    message = "Press 1-5 to add an example. T trains. R resets. Q exits."
    title = "Webcam lab"
    try:
        if not capture.isOpened():
            raise RuntimeError("Camera unavailable. Check access or try --camera 1.")
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = detector.detectMultiScale(gray, 1.15, 5, minSize=(70, 70))
            patch = None
            status = "Show exactly one face"
            if len(boxes) == 1:
                x, y, w, h = boxes[0]
                patch = prepare(gray, boxes[0])
                status = "Ready to collect"
                if gallery.model is not None:
                    label, distance = gallery.match(patch)
                    name = "Unknown" if label is None else f"Label {label}"
                    status = f"{name}   distance {distance:.1f}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 210, 170), 2)
            counts = "   ".join(f"{k}: {len(v)}" for k, v in sorted(gallery.samples.items()))
            for i, line in enumerate([status, counts, message]):
                pos = (12, 24 + i * 22)
                cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
                cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            cv2.imshow(title, frame)
            key = cv2.waitKey(20) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                gallery = Gallery(cutoff)
                message = "Reset. Use 1-5 to collect new samples."
            elif ord("1") <= key <= ord("5"):
                if patch is None:
                    message = "Skipped. Only collect with one face in the frame."
                elif gallery.add(key - ord("0"), patch):
                    message = "Sample added. T trains the model. R resets."
                else:
                    message = f"Limit of {MAX_SAMPLES} samples per label reached."
            elif key == ord("t"):
                try:
                    gallery.train()
                    message = "Live matching. Lower distance means a closer match."
                except ValueError as error:
                    message = str(error)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cutoff", type=float, default=60, help="Experimental LBPH distance limit")
    args = parser.parse_args()
    if not np.isfinite(args.cutoff) or args.cutoff < 0:
        parser.error("Use a finite, non-negative cutoff")
    run(args.camera, args.cutoff)
