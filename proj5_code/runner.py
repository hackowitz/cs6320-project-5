import os

import matplotlib.pyplot as plt
import torch
import torch.utils.data

from proj5_code.image_loader import ImageLoader
from proj5_code.dl_utils import predict_labels, compute_loss


class Trainer:
  '''
  Wraps the dataloaders, the training loop and the bookkeeping so the notebook can train
  a model in two lines.

  A note on naming: this project has a train split and a test split, and no validation
  split. The histories below are named for the split they are actually measured on. The
  test numbers are reported every epoch so you can watch generalization as training
  proceeds, but see the written questions about what that does and does not entitle you
  to conclude.
  '''

  def __init__(self,
               data_dir,
               model,
               optimizer,
               model_dir,
               train_data_transforms,
               test_data_transforms,
               batch_size=100,
               load_from_disk=True,
               cuda=False
               ):
    self.model_dir = model_dir
    self.model = model

    self.cuda = cuda
    if cuda:
      self.model.cuda()

    dataloader_args = {'num_workers': 1, 'pin_memory': True} if cuda else {}

    self.train_dataset = ImageLoader(
        data_dir, split='train', transform=train_data_transforms)
    self.train_loader = torch.utils.data.DataLoader(
        self.train_dataset, batch_size=batch_size, shuffle=True, **dataloader_args)

    self.test_dataset = ImageLoader(
        data_dir, split='test', transform=test_data_transforms)
    self.test_loader = torch.utils.data.DataLoader(
        self.test_dataset, batch_size=batch_size, shuffle=False, **dataloader_args)

    self.optimizer = optimizer

    self.train_loss_history = []
    self.test_loss_history = []
    self.train_accuracy_history = []
    self.test_accuracy_history = []

    os.makedirs(self.model_dir, exist_ok=True)

    # Resume from a checkpoint only if one is actually on disk.
    checkpoint_path = os.path.join(self.model_dir, 'checkpoint.pt')
    if load_from_disk and os.path.exists(checkpoint_path):
      checkpoint = torch.load(checkpoint_path, weights_only=True)
      self.model.load_state_dict(checkpoint['model_state_dict'])
      self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
      print('Resumed from {}'.format(checkpoint_path))

    self.model.train()

  def save_model(self):
    '''
    Saves the model and optimizer state into self.model_dir.
    '''
    torch.save({
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict()
    }, os.path.join(self.model_dir, 'checkpoint.pt'))

  def train(self, num_epochs, save_every=None):
    '''
    The main training loop.

    Args:
    - num_epochs: how many passes to make over the training set
    - save_every: if set to an integer n, write a checkpoint every n epochs
    '''
    self.model.train()

    for epoch_idx in range(num_epochs):
      # Accumulate the loss over the whole epoch rather than keeping only the last
      # mini-batch, so that the training curve is comparable with the test curve.
      epoch_loss_sum = 0.0
      epoch_examples = 0

      for batch in self.train_loader:
        if self.cuda:
          input_data, target_data = batch[0].cuda(), batch[1].cuda()
        else:
          input_data, target_data = batch[0], batch[1]

        output_data = self.model(input_data)
        loss = compute_loss(self.model, output_data, target_data, is_normalize=True)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        batch_size = input_data.shape[0]
        epoch_loss_sum += loss.item() * batch_size
        epoch_examples += batch_size

      self.train_loss_history.append(epoch_loss_sum / epoch_examples)

      self.model.eval()
      self.test_loss_history.append(self.eval_on_test())
      self.test_accuracy_history.append(self.get_accuracy(split='test'))
      self.train_accuracy_history.append(self.get_accuracy(split='train'))
      self.model.train()

      print('Epoch:{}, Train loss:{:.4f}, Test loss:{:.4f}, Train acc:{:.3f}, '
            'Test acc:{:.3f}'.format(epoch_idx + 1,
                                     self.train_loss_history[-1],
                                     self.test_loss_history[-1],
                                     self.train_accuracy_history[-1],
                                     self.test_accuracy_history[-1]))

      if save_every is not None and (epoch_idx + 1) % save_every == 0:
        self.save_model()

  def eval_on_test(self):
    '''
    Average loss per example on the test split.
    '''
    test_loss = 0.0
    num_examples = 0

    with torch.no_grad():
      for batch in self.test_loader:
        if self.cuda:
          input_data, target_data = batch[0].cuda(), batch[1].cuda()
        else:
          input_data, target_data = batch[0], batch[1]

        num_examples += input_data.shape[0]
        output_data = self.model(input_data)
        # is_normalize=False gives the summed loss, which we divide by the total number
        # of examples at the end. 
        test_loss += float(compute_loss(self.model, output_data, target_data,
                                        is_normalize=False))

    return test_loss / num_examples

  def get_accuracy(self, split='test'):
    '''
    Classification accuracy on the requested split, evaluated in eval mode so that
    dropout is switched off.
    '''
    was_training = self.model.training
    self.model.eval()

    loader = self.test_loader if split == 'test' else self.train_loader
    num_examples = 0
    num_correct = 0

    with torch.no_grad():
      for batch in loader:
        if self.cuda:
          input_data, target_data = batch[0].cuda(), batch[1].cuda()
        else:
          input_data, target_data = batch[0], batch[1]

        num_examples += input_data.shape[0]
        predicted_labels = predict_labels(self.model, input_data)
        num_correct += torch.sum(predicted_labels == target_data).cpu().item()

    if was_training:
      self.model.train()

    return float(num_correct) / float(num_examples)

  def plot_loss_history(self):
    '''
    Plots the per-example loss on both splits against the epoch number.
    '''
    plt.figure()
    ep = range(1, len(self.train_loss_history) + 1)

    plt.plot(ep, self.train_loss_history, '-b', label='train')
    plt.plot(ep, self.test_loss_history, '-r', label='test')
    plt.title('Loss history')
    plt.legend()
    plt.ylabel('Loss per example')
    plt.xlabel('Epoch')
    plt.show()

  def plot_accuracy(self):
    '''
    Plots the accuracy on both splits against the epoch number.
    '''
    plt.figure()
    ep = range(1, len(self.train_accuracy_history) + 1)

    plt.plot(ep, self.train_accuracy_history, '-b', label='train')
    plt.plot(ep, self.test_accuracy_history, '-r', label='test')
    plt.title('Accuracy history')
    plt.legend()
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.ylim(0, 1)
    plt.show()
