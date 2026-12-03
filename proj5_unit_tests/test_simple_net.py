from proj5_code.simple_net import SimpleNet
from proj5_unit_tests.test_models import extract_model_layers


def test_simple_net():
  """SimpleNet has the required layers and the right output width."""
  net = SimpleNet()

  _, output_dim, counter, *_ = extract_model_layers(net)

  assert counter['Conv2d'] == 2, \
      'Part 1 asks for exactly two convolutional layers, found {}'.format(counter['Conv2d'])
  assert counter['Linear'] >= 2, 'Expected at least two fully connected layers'
  assert counter['ReLU'] >= 2, 'Expected at least two ReLU activations'
  assert counter['MaxPool2d'] >= 1, 'Expected at least one max-pooling layer'
  assert output_dim == 15, \
      'The last Linear layer must output 15 scores, one per class, got {}'.format(output_dim)
  assert net.loss_criterion is not None, 'Set loss_criterion in __init__'


def test_simple_net_forward():
  """A batch of 64x64 grayscale images flows through to 15 scores."""
  import torch

  net = SimpleNet()
  out = net(torch.randn(4, 1, 64, 64))

  assert out.shape == (4, 15), \
      'Expected output shape (4, 15), got {}. Check the flattened size between the '\
      'convolutional stack and the first Linear layer.'.format(tuple(out.shape))
