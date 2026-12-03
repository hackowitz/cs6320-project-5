from proj5_code.image_loader import ImageLoader
from proj5_code.data_transforms import get_fundamental_transforms
from proj5_unit_tests.paths import data_dir, fixture_path

import numpy as np
import torch

def _transforms():
  # Built lazily rather than at import time: before get_fundamental_transforms() is
  # implemented this raises NotImplementedError, and at module scope that would abort
  # collection of the whole file instead of failing one test.
  return get_fundamental_transforms(
      inp_size=(64, 64), pixel_mean=np.array([0.01]), pixel_std=np.array([1.001]))


# The class folders sorted alphabetically, which is the order get_classes() must use so
# that the same folder maps to the same label on every machine.
EXPECTED_CLASSES = {
    'Bedroom': 0,
    'Coast': 1,
    'Forest': 2,
    'Highway': 3,
    'Industrial': 4,
    'InsideCity': 5,
    'Kitchen': 6,
    'LivingRoom': 7,
    'Mountain': 8,
    'Office': 9,
    'OpenCountry': 10,
    'Store': 11,
    'Street': 12,
    'Suburb': 13,
    'TallBuilding': 14,
}


def test_dataset_length():
  train_loader = ImageLoader(root_dir=data_dir(), split='train', transform=_transforms())
  test_loader = ImageLoader(root_dir=data_dir(), split='test', transform=_transforms())

  assert len(train_loader) == 2985, \
      'Expected 2985 training images, got {}. A count that is slightly too high usually '\
      'means a hidden file such as .DS_Store was picked up as an image.'.format(len(train_loader))
  assert len(test_loader) == 1500, \
      'Expected 1500 test images, got {}.'.format(len(test_loader))


def test_unique_vals():
  train_loader = ImageLoader(root_dir=data_dir(), split='train', transform=_transforms())

  item1 = train_loader[10]
  item2 = train_loader[25]

  assert not torch.allclose(item1[0], item2[0])


def test_class_values():
  test_loader = ImageLoader(root_dir=data_dir(), split='test', transform=_transforms())
  class_labels = test_loader.class_dict

  assert len(class_labels) == 15, \
      'Expected 15 classes, got {}: {}. Only sub-directories are classes.'.format(
          len(class_labels), sorted(class_labels))
  assert class_labels == EXPECTED_CLASSES, \
      'Class names must be sorted alphabetically before labels are assigned. Got {}'.format(
          sorted(class_labels.items(), key=lambda kv: kv[1]))


def test_getitem_returns_label():
  train_loader = ImageLoader(root_dir=data_dir(), split='train', transform=_transforms())
  img, label = train_loader[0]

  assert isinstance(img, torch.Tensor), '__getitem__ must apply the transforms'
  assert img.shape == (1, 64, 64), 'Expected a (1, 64, 64) tensor, got {}'.format(tuple(img.shape))
  assert isinstance(label, int) and 0 <= label < 15


def test_load_img_from_path():
  loader = ImageLoader(root_dir=data_dir(), split='train', transform=_transforms())
  img = loader.load_img_from_path(data_dir() + 'train/Bedroom/image_0003.jpg')

  im_np = np.asarray(img)
  assert im_np.ndim == 2, 'The image must be loaded as grayscale, got shape {}'.format(im_np.shape)
  assert im_np.max() > 1.0, 'Do not normalize the image to [0, 1] here'

  expected = np.loadtxt(fixture_path('sample_inp.txt'))
  assert np.allclose(expected, im_np)
