# src/data/augmentation.py
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(img_size=640):
    return A.Compose([
        A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.6, 1.0), p=0.8),
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=0.6),
            A.GaussianBlur(blur_limit=7, p=0.2),
            A.MedianBlur(blur_limit=5, p=0.2),
        ], p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.5),
        A.Normalize(),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))

def get_val_transforms(img_size=640):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
