'''
Shared helpers for the model tests.
'''

import torch.nn as nn

from collections import Counter


def flatten_layers(layers):
  '''
  Recursively flattens nested nn.Sequential containers into a single list.
  '''
  flattened_layers = list()

  recurse = False
  for elem in layers:
    if isinstance(elem, nn.Sequential):
      recurse = True
      flattened_layers += list(elem.children())
    else:
      flattened_layers.append(elem)

  if recurse:
    return flatten_layers(flattened_layers)

  return flattened_layers


def extract_model_layers(model: nn.Module):
  '''
  Summarises a model for the architecture tests.

  Returns:
  - layers: the flattened list of layers in cnn_layers followed by fc_layers
  - output_dim: the out_features of the LAST Linear layer. Taking the last layer
    outright breaks if the network ends in a ReLU or a Dropout, which is a legal thing
    to write and should not crash the test with an AttributeError.
  - layers_count: a Counter over layer class names
  - num_params_grad / num_params_nograd: trainable and frozen parameter counts
  '''
  for attr in ('cnn_layers', 'fc_layers'):
    assert hasattr(model, attr), \
        'The model must expose an attribute named {}'.format(attr)

  layers = flatten_layers(list(model.cnn_layers.children()) +
                          list(model.fc_layers.children()))

  linear_layers = [x for x in layers if isinstance(x, nn.Linear)]
  assert linear_layers, 'The model has no nn.Linear layers'
  output_dim = linear_layers[-1].out_features

  layers_count = Counter(x.__class__.__name__ for x in layers)

  num_params_grad = 0
  num_params_nograd = 0
  for param in model.parameters():
    if param.requires_grad:
      num_params_grad += param.numel()
    else:
      num_params_nograd += param.numel()

  return layers, output_dim, layers_count, num_params_grad, num_params_nograd
