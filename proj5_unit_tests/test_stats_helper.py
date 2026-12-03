from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from proj5_code.stats_helper import compute_mean_and_std


def test_mean_and_variance():
  """Check pixel weighting, scaling, and exclusion of the test split."""
  with TemporaryDirectory() as directory:
    root = Path(directory)
    train = root / 'train' / 'Bedroom'
    test = root / 'test' / 'Bedroom'
    train.mkdir(parents=True)
    test.mkdir(parents=True)
    Image.new('L', (3, 1), 0).save(train / 'black.jpg')
    Image.new('L', (1, 1), 255).save(train / 'white.jpg')
    Image.new('L', (3, 1), 255).save(test / 'white.jpg')
    mean, std = compute_mean_and_std(directory)

  assert np.asarray(mean).size == 1, \
      'Expected a single scalar mean over all pixels, got shape {}'.format(np.shape(mean))
  assert np.asarray(std).size == 1, \
      'Expected a single scalar std over all pixels, got shape {}'.format(np.shape(std))

  training_pixels = [0.0, 0.0, 0.0, 1.0]
  assert np.allclose(mean, np.mean(training_pixels), atol=1e-6)
  assert np.allclose(std, np.std(training_pixels), atol=1e-6)
