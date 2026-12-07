import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNet(nn.Module):
  def __init__(self):
    '''
    Init function to define the layers and loss function.

    Notes:
    - Keep the attribute names cnn_layers, fc_layers and loss_criterion. The unit tests
      and the Trainer both look for them.
    - Use exactly two nn.Conv2d layers. Add the ReLU, pooling and fully connected layers
      needed to turn a (N, 1, 64, 64) batch into (N, 15) raw scores.
    - loss_criterion should expect raw scores and an integer class index per example. Do
      not apply a softmax inside forward(); the loss applies one internally.
    - dl_utils.compute_loss() sets the reduction on this criterion every time it is
      called, so you do not need to choose one here.
    '''
    super().__init__()

    # 1*64*64
    self.cnn_layers = nn.Sequential(
        nn.Conv2d(1, c:=10, (5, 5)),  # 10*60*60
        nn.ReLU(),
        nn.MaxPool2d(3),              # 10*20*20
        nn.Conv2d(c, c:=20, (5, 5)),  # 20*16*16
        nn.ReLU(),
        nn.MaxPool2d(3),              # 20*5*5
    )
    # 20*5*5 == 500
    self.fc_layers = nn.Sequential(
        nn.Linear(c*5*5, c:= 100),    # 500->100
        nn.ReLU(),
        nn.Linear(c, c := 15),        # 100->15 (n classes)
    )
    self.loss_criterion = nn.CrossEntropyLoss()

  def forward(self, x: torch.tensor) -> torch.tensor:
    """Perform a forward pass with the net

    Args:
    -   x: the input image [Dim: (N,C,H,W)]
    Returns:
    -   y: the output (raw scores) of the net [Dim: (N,15)]
    """
    return self.fc_layers(self.cnn_layers(x).flatten(1))
