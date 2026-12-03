import glob
import os

from typing import Tuple

import numpy as np

from PIL import Image
from sklearn.preprocessing import StandardScaler
from proj5_code.image_loader import ImageLoader

def compute_mean_and_std(dir_name: str) -> Tuple[np.ndarray, np.ndarray]:
  '''
  Compute the mean and the standard deviation of the dataset.

  Compute this over the TRAINING split only. The test images stand in for data the
  model has never seen, so their pixel values should not leak into a statistic that is
  then applied to every input.

  Note: convert the image to grayscale and scale it to [0,1] before accumulating. You
  want one mean and one standard deviation over all pixels of all images, so the feature
  dimension you hand to the scaler is 1.

  Tip: StandardScaler.partial_fit lets you do this without holding every pixel in memory
  at once.

  Args:
  -   dir_name: the path of the root dir
  Returns:
  -   mean: mean value of the dataset (np.array containing a scalar value)
  -   std: standard deviation of th dataset (np.array containing a scalar value)
  '''

  mean = None
  std = None

  ############################################################################
  # Student code begin
  ############################################################################

  raise NotImplementedError('compute_mean_and_std not implemented')

  ############################################################################
  # Student code end
  ############################################################################
  return mean, std
