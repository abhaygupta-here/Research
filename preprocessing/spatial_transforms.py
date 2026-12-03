import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class Denormalize:
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __call__(self, tensor):
        device = tensor.device
        denorm = tensor.clone() * self.std.to(device) + self.mean.to(device)
        return torch.clamp(denorm, 0.0, 1.0)


def get_training_transforms(image_size: int = 224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], augmentation_config=None, normalize=True):
    options = augmentation_config or {}
    jitter = options.get("color_jitter", {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1})
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(p=options.get("horizontal_flip_prob", 0.5)),
        transforms.ColorJitter(**jitter),
        transforms.ToTensor(),
        *([transforms.Normalize(mean=mean, std=std)] if normalize else [])
    ])


def get_validation_transforms(image_size: int = 224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], normalize=True):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        *([transforms.Normalize(mean=mean, std=std)] if normalize else [])
    ])


def get_unnormalized_transforms(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor()
    ])
