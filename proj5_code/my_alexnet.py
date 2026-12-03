import torch
import torch.nn as nn

try:
    from torchvision.models import alexnet, AlexNet_Weights
    _NEW_API = True
except ImportError:
    from torchvision.models import alexnet
    _NEW_API = False


class MyAlexNet(nn.Module):
  def __init__(self):
    '''
    Init function to define the layers and loss function.

    Steps:
    1. Load the pretrained AlexNet with torchvision's API. The import block above sets
       _NEW_API depending on which torchvision you have; use it to pick the right
       keyword. The first call downloads about 240 MB and caches it.
    2. Store the pretrained model's features, avgpool and classifier as cnn_layers,
       avgpool and fc_layers. The unit tests look for those names.
    3. Freeze every layer you are keeping: set requires_grad = False on both the weight
       and the bias of each convolutional layer and of the first two linear layers.
    4. Replace the final nn.Linear so that it outputs 15 scores instead of 1000. Do this
       AFTER freezing: a newly constructed layer arrives with requires_grad=True, which
       is what you want for the one layer you are training.
    5. Set loss_criterion as in SimpleNet.

    Sanity check: sum(p.numel() for p in self.parameters() if p.requires_grad) should be
    about 61,000, not 61,000,000.
    '''
    super().__init__()

    self.cnn_layers = nn.Sequential()
    self.avgpool = None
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

    Same three steps as SimpleNet -- convolutions, flatten, fully connected -- with
    the avgpool in between. Use torch.flatten(x, 1) rather than a hard-coded size.

    Args:
    -   x: the input image [Dim: (N,1,224,224)]
    Returns:
    -   y: the output (raw scores) of the net [Dim: (N,15)]
    '''

    model_output = None
    x = x.repeat(1, 3, 1, 1)  # AlexNet was trained on colour, so repeat the gray channel

    ###########################################################################
    # Student code begin
    ###########################################################################
    raise NotImplementedError('forward not implemented')

    ###########################################################################
    # Student code end
    ###########################################################################
    return model_output