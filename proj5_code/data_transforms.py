'''Contains functions with different data transforms'''

from typing import Tuple

import numpy as np
import torch
import torchvision.transforms as transforms


def get_fundamental_transforms(
        inp_size: Tuple[int, int],
        pixel_mean: np.array,
        pixel_std: np.array,
) -> transforms.Compose:
    '''Return the core transforms needed to feed the images to our model

    Args:
    - inp_size: tuple denoting the dimensions for input to the model
    - pixel_mean: the mean  of the raw dataset
    - pixel_std: the standard deviation of the raw dataset
    Returns:
    - fundamental_transforms: transforms.Compose with the fundamental transforms
    '''
    return transforms.Compose([
        transforms.Resize((100, 50)),
        transforms.PILToTensor(),
        transforms.ConvertImageDtype(torch.float),
        transforms.Normalize(mean=[0.5], std=[0.3]),
    ])


def get_data_augmentation_transforms(inp_size: Tuple[int, int],
                                     pixel_mean: np.array,
                                     pixel_std: np.array) -> transforms.Compose:
  '''
  Returns the data augmentation + core transforms needed to be applied on the
  train set

  Args:
  - inp_size: tuple denoting the dimensions for input to the model
  - pixel_mean: the mean  of the raw dataset
  - pixel_std: the standard deviation of the raw dataset
  Returns:
  - aug_transforms: transforms.Compose with all the transforms
  '''

  aug_transforms = None

  #############################################################################
  # Student code begin
  #############################################################################

  raise NotImplementedError('get_data_augmentation_transforms not implemented')

  #############################################################################
  # Student code end
  #############################################################################
  return aug_transforms
