import torch.nn as nn
from .simple_net import SimpleNet

class SimpleNetDropout(SimpleNet):

    def __init__(self):
        super().__init__()
        self.fc_layers.insert(2, nn.Dropout(0.2))
        self.fc_layers.insert(0, nn.Dropout(0.2))
