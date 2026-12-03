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

    self.cnn_layers = nn.Sequential()
    self.fc_layers = nn.Sequential()
    self.loss_criterion = None

    ###########################################################################
    # Student code begin
    ###########################################################################

    raise NotImplementedError('__init__ not implemented')

    ###########################################################################
    # Student code end
    ###########################################################################

  def forward(self, x: torch.tensor) -> torch.tensor:
    '''
    Perform the forward pass with the net

    Args:
    -   x: the input image [Dim: (N,C,H,W)]
    Returns:
    -   y: the output (raw scores) of the net [Dim: (N,15)]
    '''
    model_output = None
    ###########################################################################
    # Student code begin
    ###########################################################################

    raise NotImplementedError('forward not implemented')

    ###########################################################################
    # Student code end
    ###########################################################################
    return model_output
