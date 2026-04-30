import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class LungSegmentationDataset(Dataset):
    def __init__(self, images_path, masks_path=None, transform=None):
        self.images_path = images_path
        self.masks_path = masks_path
        self.transform = transform

        self.images = sorted(os.listdir(images_path))

        if masks_path is not None:
            self.masks = sorted(os.listdir(masks_path))
        else:
            self.masks = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_name = self.images[idx]
        img_path = os.path.join(self.images_path, image_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.masks_path is not None:
            mask_name = self.masks[idx]
            mask_path = os.path.join(self.masks_path, mask_name)

            mask = Image.open(mask_path).convert("L")

            if self.transform:
                mask = self.transform(mask)

            return image, mask

        return image, image_name


def get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])


def get_data_loader(images_path, masks_path=None, batch_size=16, shuffle=True):
    dataset = LungSegmentationDataset(
        images_path=images_path,
        masks_path=masks_path,
        transform=get_transform()
    )

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataset, data_loader