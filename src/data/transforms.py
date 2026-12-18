"""Image preparation for CUB classification, captioning and colorization."""

from torchvision import transforms

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(img_size: int = 224, gentle_crop=False) -> transforms.Compose:
    """Return training-time augmentation pipeline."""
    return transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.RandomResizedCrop(
            img_size, scale=(0.9 if gentle_crop else 0.8, 1.0),
            ratio=(0.6, 5 / 3) if gentle_crop else (0.75, 4 / 3),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_crop(img_size: int = 224) -> transforms.Compose:
    """Keep the same field of view across models with different normalization."""
    return transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.CenterCrop(img_size),
    ])


def get_val_transforms(img_size: int = 224) -> transforms.Compose:
    """Return validation-time transform pipeline."""
    return transforms.Compose([
        get_eval_crop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_test_transforms(img_size: int = 224) -> transforms.Compose:
    """Return test-time transform pipeline (identical to validation)."""
    return get_val_transforms(img_size)


def get_color_transforms(img_size, training):
    """Keep RGB targets in [0, 1] with no color jitter or normalization."""
    crop = transforms.RandomCrop(img_size) if training else transforms.CenterCrop(img_size)
    return transforms.Compose([transforms.Resize(img_size + 32), crop, transforms.ToTensor()])
