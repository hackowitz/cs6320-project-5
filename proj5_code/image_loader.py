"""
Script with Pytorch's dataloader class
"""

from pathlib import Path
from typing import Tuple, List

import torch
import torch.utils.data as data
import torchvision

from PIL import Image


class ImageLoader(data.Dataset):
    """Class for data loading"""

    train_folder = 'train'
    test_folder = 'test'

    def __init__(
            self,
            root_dir: str,
            split: str = 'train',
            transform: torchvision.transforms.Compose = None,
    ):
        """Init function for the class

        Args:
        - root_dir: the dir path which contains the train and test folder
        - split: 'test' or 'train' split
        - transforms: the transforms to be applied to the data
        """
        self.root = Path(root_dir).expanduser()
        self.transform = transform
        self.split = split

        if split == 'train':
            self.curr_folder = self.root / self.train_folder
        elif split == 'test':
            self.curr_folder = self.root / self.test_folder
        else:
            raise ValueError(split)

        self.class_dict = self.get_classes()
        self.dataset = self.load_imagepaths_with_labels(self.class_dict)

    def load_imagepaths_with_labels(self, class_labels) -> List[Tuple[str, int]]:
        """Fetch all image paths along with labels

        Note: some file systems drop hidden files such as .DS_Store into image folders.
        Skip anything that is not an image file, or your dataset length will not match the
        expected count.

        Args:
        - class_labels: the class labels dictionary, with keys being the classes
            in this dataset
        Returns:
        - list[(filepath, int)]: a list of filepaths and their class indices
        """

        return [
            (file, class_labels[file.parent.name])
            for file in self.curr_folder.glob('./*/*.jpg')
        ]

    def get_classes(self) -> dict:
        """Get the classes (which are folder names in self.curr_folder)

        Note: only sub-directories are classes. Skip plain files such as .DS_Store, and sort
        the class names so that the same folder always maps to the same integer label on
        every machine.

        Returns:
        - Dict of class names (string) to integer labels
        """
        return {
            path.name: index
            for index, path in enumerate(sorted(self.curr_folder.glob('./*/')))
        }

    def load_img_from_path(self, path: str) -> Image.Image:
        """Load the image as grayscale (using Pillow)

        Note: do not normalize the image to [0,1]

        Args:
        - path: the path of the image
        Returns:
        - image: grayscale image loaded using pillow (Use 'L' flag while converting using Pillow's function)
        """
        return Image.open(path).convert('L')

    def __getitem__(self, index: int) -> Tuple[torch.tensor, int]:
        """Fetch the item (image, label) at a given index

        Note: Do not forget to apply the transforms, if they exist

        Hint:
        1) get info from self.dataset
        2) use load_img_from_path
        3) apply transforms if valid

        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        uri, class_idx = self.dataset[index]
        img = self.load_img_from_path(uri)
        if self.transform is None:
            return img, class_idx
        return self.transform(img), class_idx

    def __len__(self) -> int:
        """Return the number of items in the dataset

        Returns:
            int: length of the dataset
        """
        return len(self.dataset)
