from proj5_code.my_alexnet import MyAlexNet
from proj5_unit_tests.test_models import extract_model_layers


def test_my_alexnet():
  """The AlexNet head is replaced and everything else is frozen."""
  net = MyAlexNet()

  _, output_dim, counter, num_params_grad, num_params_nograd = extract_model_layers(net)

  assert output_dim == 15, \
      'The final Linear layer must output 15 scores, got {}'.format(output_dim)
  assert num_params_grad < 70000, \
      'Only the new final layer should be trainable (about 61k parameters), but {} are. '\
      'Freeze the weight AND the bias of every layer you did not replace.'.format(num_params_grad)
  assert num_params_nograd > 4e7, \
      'Only {} parameters are frozen. Did the pretrained weights load?'.format(num_params_nograd)


def test_my_alexnet_forward():
  """A batch of 224x224 grayscale images flows through to 15 scores."""
  import torch

  net = MyAlexNet()
  out = net(torch.randn(2, 1, 224, 224))

  assert out.shape == (2, 15), \
      'Expected output shape (2, 15), got {}'.format(tuple(out.shape))
