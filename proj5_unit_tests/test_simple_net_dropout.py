from proj5_code.simple_net_dropout import SimpleNetDropout
from proj5_unit_tests.test_models import extract_model_layers


def test_simple_net_dropout():
  """SimpleNetDropout is SimpleNet plus at least one dropout layer."""
  net = SimpleNetDropout()

  _, output_dim, counter, *_ = extract_model_layers(net)

  assert counter['Dropout'] >= 1, 'Add at least one nn.Dropout layer'
  assert counter['Conv2d'] == 2, \
      'Keep the same two convolutional layers as SimpleNet, found {}'.format(counter['Conv2d'])
  assert output_dim == 15
  assert net.loss_criterion is not None, 'Set loss_criterion in __init__'


def test_dropout_is_disabled_in_eval():
  """Dropout must be off at evaluation time, which nn.Dropout handles via model.eval()."""
  import torch

  net = SimpleNetDropout()
  x = torch.randn(4, 1, 64, 64)

  net.eval()
  with torch.no_grad():
    assert torch.allclose(net(x), net(x)), \
        'Two forward passes in eval mode gave different answers. Use nn.Dropout rather '\
        'than dropping activations by hand, so that model.eval() switches it off.'
