from proj5_code.data_transforms import (get_fundamental_transforms,
                                        get_data_augmentation_transforms)
from proj5_unit_tests.paths import fixture_path

import numpy as np
import torch
import torchvision.transforms as transforms

from PIL import Image


def _sample_image():
  # The fixture is stored as whitespace-separated floats. Parsing it straight into uint8
  # works on NumPy 1.x but raises on NumPy 2, which will not read '1.59e+02' as an
  # integer, so read it as float and cast afterwards.
  arr = np.loadtxt(fixture_path('transform_inp.txt')).astype(np.uint8)
  return Image.fromarray(arr)


def test_fundamental_transforms():
  """Checks the fundamental transforms against a stored reference output."""
  tf = get_fundamental_transforms(
      inp_size=(100, 50), pixel_mean=[0.5], pixel_std=[0.3])

  output_img = tf(_sample_image())
  expected_output = torch.load(fixture_path('transform_out.pt'), weights_only=True)

  assert output_img.shape == expected_output.shape, \
      'Expected shape {}, got {}. Check the order of Resize and ToTensor, and remember '\
      'that Resize takes (height, width).'.format(tuple(expected_output.shape),
                                                  tuple(output_img.shape))
  assert torch.allclose(expected_output, output_img)


def test_data_augmentation_transforms():
  """Checks that the augmented pipeline adds randomness but keeps the core transforms.

  The augmentation is random, so the test cannot compare against a stored tensor. It
  checks the three things that do have to hold: the composed pipeline contains a flip and
  a jitter, the output shape and normalization still match the fundamental pipeline, and
  repeated calls on the same image do not always agree.
  """
  inp_size = (100, 50)
  aug = get_data_augmentation_transforms(
      inp_size=inp_size, pixel_mean=[0.5], pixel_std=[0.3])

  present = {t.__class__.__name__ for t in aug.transforms}
  for required in ('Resize', 'ToTensor', 'Normalize'):
    assert required in present, \
        'get_data_augmentation_transforms must still include {}. Start from your '\
        'fundamental pipeline and insert the augmentations into it.'.format(required)
  assert 'RandomHorizontalFlip' in present, 'Add a random horizontal flip'
  assert 'ColorJitter' in present, 'Add a colour/brightness jitter'

  names = [t.__class__.__name__ for t in aug.transforms]
  assert names.index('ToTensor') > max(names.index('RandomHorizontalFlip'),
                                       names.index('ColorJitter')), \
      'RandomHorizontalFlip and ColorJitter operate on PIL images, so they must come '\
      'before ToTensor()'

  img = _sample_image()
  out = aug(img)
  assert out.shape == (1, inp_size[0], inp_size[1]), \
      'Expected shape {}, got {}'.format((1,) + inp_size, tuple(out.shape))

  # A sane jitter should not be so violent that it saturates the image.
  assert out.abs().max() < 50, \
      'The augmented output is extreme ({:.1f}). Check the strength of your '\
      'ColorJitter.'.format(out.abs().max())

  torch.manual_seed(0)
  draws = [aug(img) for _ in range(12)]
  assert any(not torch.allclose(draws[0], d) for d in draws[1:]), \
      'Twelve draws were identical: the augmentation does not appear to be random'
