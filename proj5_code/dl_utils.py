'''
Utilities to be used along with the deep model
'''

import torch


def predict_labels(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    '''Perform the forward pass and extract the labels from the model output

    Args:
    -   model: a model (which inherits from nn.Module)
    -   x: the input image [Dim: (N,C,H,W)]
    Returns:
    -   predicted_labels: the predicted class index per image [Dim: (N,)]
    '''
    return model(x).argmax(dim=-1)


def compute_loss(
        model: torch.nn.Module,
        model_output: torch.Tensor,
        target_labels: torch.Tensor,
        is_normalize: bool = True,
) -> torch.Tensor:
    '''Compute the loss between the model output and the target labels

    Args:
    -   model: a model (which inherits from nn.Module)
    -   model_output: the raw scores output by the net
    -   target_labels: the ground truth class labels
    -   is_normalize: True returns the mean loss over the batch, False the sum. Set the
      reduction on model.loss_criterion accordingly; the Trainer relies on both.
    Returns:
    -   the loss value
    '''
    # why don't we just set the loss criterion in the constructor instead of
    # hundreds of times for every training batch?
    model.loss_criterion.reduction ='mean' if is_normalize else 'sum'
    return model.loss_criterion(model_output, target_labels)
