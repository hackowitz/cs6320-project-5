import torch
import torch.nn as nn

from proj5_code.dl_utils import predict_labels, compute_loss


class DummyModel(nn.Module):
  """A fixed 5-in, 5-out linear model, so the expected numbers can be written down.

  Named DummyModel rather than TestModel because pytest tries to collect any class whose
  name begins with 'Test' and then warns that it cannot, since this one takes __init__
  arguments.
  """

  def __init__(self):
    super().__init__()
    self.net = nn.Linear(5, 5, bias=False)
    self.net.weight = nn.Parameter(
        torch.arange(25, dtype=torch.float32).reshape(5, 5) - 12)
    self.loss_criterion = nn.CrossEntropyLoss(reduction='sum')

  def forward(self, x):
    return self.net(x)


X = torch.FloatTensor([+1.4, -1.4, -0.7, 2.3, 0.3]).reshape(1, -1)


def test_predict_labels():
  """Label prediction on a dummy net."""
  net = DummyModel()
  labels = predict_labels(net, X)

  assert labels.shape == (1,), 'Expected one label per image, got shape {}'.format(
      tuple(labels.shape))
  assert labels.item() == 4


def test_compute_loss():
  """Loss computation on dummy data."""
  net = DummyModel()

  assert torch.allclose(compute_loss(net, net(X), torch.LongTensor([4])),
                        torch.FloatTensor([7.486063259420916e-05]), atol=5e-7)
  assert torch.allclose(compute_loss(net, net(X), torch.LongTensor([3])),
                        torch.FloatTensor([9.500075340270996]), atol=1e-3)


def test_compute_loss_reduction():
  """is_normalize must switch between the mean and the sum over the batch.

  With a batch of one these two are identical, which is why the checks above cannot tell
  them apart. Here the batch holds four copies of the same example, so the summed loss
  must be four times the mean.
  """
  net = DummyModel()
  batch = X.repeat(4, 1)
  targets = torch.LongTensor([3, 3, 3, 3])

  mean_loss = compute_loss(net, net(batch), targets, is_normalize=True)
  sum_loss = compute_loss(net, net(batch), targets, is_normalize=False)

  assert torch.allclose(sum_loss, mean_loss * 4, rtol=1e-4), \
      'is_normalize=True should average over the batch and is_normalize=False should '\
      'sum over it. Got mean={:.4f}, sum={:.4f}'.format(float(mean_loss), float(sum_loss))
