import torchvision.transforms as transforms
from PIL import Image
import random
import numpy as np


class RandomCutout:
    def __init__(self, p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3)):
        self.p = p
        self.erase = transforms.RandomErasing(p=p, scale=scale, ratio=ratio, value=0)

    def __call__(self, tensor):
        return self.erase(tensor)


def get_forensic_augmentations(image_size: int = 224, p_cutout: float = 0.25):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=p_cutout, scale=(0.02, 0.15), value=0)
    ])
