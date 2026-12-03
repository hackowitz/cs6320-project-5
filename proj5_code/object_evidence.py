'''Turning a frozen object detector's output into evidence about the whole scene.

Parts 1 to 3 of this project answer "which scene is this?" straight from the pixels.
This part takes the other route: find the objects first, then decide the scene from
what was found. Nothing in this file is trained -- the detector's weights are frozen
and we never backpropagate through it.
'''

import os

import numpy as np
import torch

# The detector was trained on COCO, which has 80 object categories. That label space
# is fixed: it is what the detector knows how to find, and it has nothing to do with
# the 15 scene categories we are trying to predict.
NUM_DETECTOR_CLASSES = 80


def iou(box_a, box_b) -> float:
  '''Intersection over union of two axis-aligned boxes.

  Both boxes are given as [x1, y1, x2, y2] with x1 < x2 and y1 < y2, in pixels.

  IoU is the standard way of asking "are these two boxes talking about the same
  thing?". It is the area the boxes share divided by the area they cover together,
  so it is 1.0 for identical boxes, 0.0 for boxes that do not touch, and scale
  invariant -- two big boxes overlapping half-and-half score the same as two small
  ones doing the same.

  Watch out for two things. Boxes that miss each other entirely give a negative
  width or height if you subtract blindly, so clamp each at zero before
  multiplying. And a degenerate box with zero area makes the union zero, so guard
  the division.

  Args:
  -   box_a: array-like of 4 numbers, [x1, y1, x2, y2]
  -   box_b: array-like of 4 numbers, [x1, y1, x2, y2]
  Returns:
  -   the IoU as a float in [0, 1]
  '''
  ############################################################################
  # Student code begin
  ############################################################################

  raise NotImplementedError(
      'object_evidence function not implemented')

  ############################################################################
  # Student code end
  ############################################################################


def merge_duplicates(boxes, scores, labels, iou_threshold: float = 0.7):
  '''Drop detections that sit on top of a higher-scoring detection of another class.

  The detector has already run non-maximum suppression *within* each class, so you
  will not see two overlapping "chair" boxes. What it does not do is suppress
  across classes, so a single object often comes back under two or three labels at
  once -- the same armchair reported as chair, couch and bench. For counting
  objects that is double counting, and it inflates whichever classes the detector
  confuses.

  Walk the detections from the highest score to the lowest. Keep a detection if it
  does not overlap any already-kept detection by more than `iou_threshold`;
  otherwise drop it. This is class-agnostic: the comparison ignores the labels.

  Args:
  -   boxes: (N, 4) array of [x1, y1, x2, y2]
  -   scores: (N,) array of confidences
  -   labels: (N,) integer array of class ids
  -   iou_threshold: overlap above which the lower-scoring box is dropped
  Returns:
  -   keep: (M,) integer array of indices into the input arrays, in descending
      score order, with M <= N
  '''
  boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
  scores = np.asarray(scores, dtype=np.float64).reshape(-1)
  labels = np.asarray(labels).reshape(-1)

  ############################################################################
  # Student code begin
  ############################################################################

  raise NotImplementedError(
      'object_evidence function not implemented')

  ############################################################################
  # Student code end
  ############################################################################


def detections_to_feature(boxes, scores, labels, image_hw=None) -> np.ndarray:
  '''Summarize one image's detections as a fixed-length vector of class evidence.

  The classifier that comes next is linear and needs every image described by a
  vector of the same length, but images have different numbers of detections. So
  throw away *where* the objects are and keep only *what* was found and how
  strongly, per class.

  Build a vector of length 3 * NUM_DETECTOR_CLASSES by concatenating, in this
  order:

    1. count[c]    -- how many detections of class c there are
    2. maxconf[c]  -- the highest confidence among detections of class c, or 0.0
                      if there are none
    3. area[c]     -- the summed box area of class c as a fraction of the image
                      area, or 0.0 if there are none. Pass `image_hw` as
                      (height, width) to get this; if it is None, leave the whole
                      block at zero.

  Why three blocks rather than just counts: a count says a television is present, a
  confidence says how sure the detector is, and an area says whether it fills the
  frame or is a speck in the corner. A television that fills the frame suggests a
  living room; one the size of a thumbnail could be anywhere.

  Args:
  -   boxes: (N, 4) array of [x1, y1, x2, y2]
  -   scores: (N,) array of confidences
  -   labels: (N,) integer array of class ids in [0, NUM_DETECTOR_CLASSES)
  -   image_hw: optional (height, width) of the image the detections came from
  Returns:
  -   feature: (3 * NUM_DETECTOR_CLASSES,) float32 array
  '''
  boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
  scores = np.asarray(scores, dtype=np.float64).reshape(-1)
  labels = np.asarray(labels).astype(np.int64).reshape(-1)

  ############################################################################
  # Student code begin
  ############################################################################

  raise NotImplementedError(
      'object_evidence function not implemented')

  ############################################################################
  # Student code end
  ############################################################################


# ---------------------------------------------------------------------------
# Everything below is provided. You do not need to change it.
# ---------------------------------------------------------------------------

def load_detector(weights_path: str = '../yolo11n.pt'):
  '''Load the frozen detector that ships with this project.

  The weights file is in the repo so that nothing has to be downloaded. The model
  is used for inference only; it is never trained here.
  '''
  from ultralytics import YOLO

  assert os.path.exists(weights_path), (
    'detector weights not found at {}. They ship with the project; re-extract '
    'proj5_6320.zip if the file is missing.'.format(weights_path))
  os.environ.setdefault('YOLO_VERBOSE', 'False')
  return YOLO(weights_path)


def detect_one(detector, pil_image, conf_threshold: float = 0.25, imgsz: int = 480):
  '''Run the detector on a single PIL image.

  Note that the scene images are grayscale and the detector was trained on colour. The
  conversion to RGB just repeats the single channel three times, which is the best that
  can be done here, and is part of why the detector finds less than it would on colour
  photographs.

  Returns:
  -   boxes: (N, 4) float array of [x1, y1, x2, y2] in pixels
  -   scores: (N,) float array
  -   labels: (N,) int array of COCO class ids
  '''
  result = detector.predict(pil_image, imgsz=imgsz, conf=conf_threshold,
                              verbose=False)[0]
  b = result.boxes
  return (b.xyxy.cpu().numpy().astype(np.float64),
      b.conf.cpu().numpy().astype(np.float64),
      b.cls.cpu().numpy().astype(np.int64))


def fit_linear_classifier(x_train, y_train, x_test, y_test, seed: int = 0):
  '''Fit a multinomial logistic regression and report accuracy.

  A linear model is the point: if a linear decision rule on "which objects are
  present" separates the scenes, then the object list already carries the scene
  information and no further vision is needed to extract it.

  Returns:
  -   train_accuracy, test_accuracy, predictions on the test set
  '''
  from sklearn.linear_model import LogisticRegression
  from sklearn.preprocessing import StandardScaler

  scaler = StandardScaler().fit(x_train)
  clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
  clf.fit(scaler.transform(x_train), y_train)

  pred_test = clf.predict(scaler.transform(x_test))
  train_accuracy = float(clf.score(scaler.transform(x_train), y_train))
  test_accuracy = float((pred_test == y_test).mean())
  return train_accuracy, test_accuracy, pred_test
