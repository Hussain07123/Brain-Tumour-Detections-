import os
import glob
from torch.utils.data import DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandAffined,
    ToTensord,
)
from monai.data import Dataset, CacheDataset

def get_train_transforms():
    """Transforms for training data preprocessing and augmentation."""
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
            # Assuming standard MRI intensity ranges; this might need adjustment based on specific dataset
            ScaleIntensityRanged(
                keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True,
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            # Randomly crop 3D patches for training to fit in GPU memory
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=(96, 96, 96),
                pos=1,
                neg=1,
                num_samples=4,
                image_key="image",
                image_threshold=0,
            ),
            # Data Augmentation
            RandAffined(
                keys=['image', 'label'],
                mode=('bilinear', 'nearest'),
                prob=0.5,
                spatial_size=(96, 96, 96),
                rotate_range=(0, 0, 0),
                scale_range=(0.1, 0.1, 0.1)
            ),
            ToTensord(keys=["image", "label"]),
        ]
    )

def get_val_transforms():
    """Transforms for validation data preprocessing."""
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
            ScaleIntensityRanged(
                keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True,
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            ToTensord(keys=["image", "label"]),
        ]
    )

def get_inference_transforms():
    """Transforms for running inference on a single test image."""
    return Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            ScaleIntensityRanged(
                keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True,
            ),
            ToTensord(keys=["image"]),
        ]
    )


def create_dataloader(data_dir, batch_size=1, train=True):
    """
    Creates a DataLoader for a given dataset directory.
    Assumes standard directory structure where images and labels are matched.
    For simplicity, assumes `imagesTr` and `labelsTr` subdirectories.
    """
    images = sorted(glob.glob(os.path.join(data_dir, "imagesTr", "*.nii.gz")))
    labels = sorted(glob.glob(os.path.join(data_dir, "labelsTr", "*.nii.gz")))

    if not images:
        print(f"Warning: No NIfTI files found in {data_dir}/imagesTr. Returning empty list.")
        return None

    data_dicts = [{"image": image_name, "label": label_name} for image_name, label_name in zip(images, labels)]

    if train:
        transforms = get_train_transforms()
        dataset = CacheDataset(data=data_dicts, transform=transforms, cache_rate=1.0, num_workers=4)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    else:
        transforms = get_val_transforms()
        dataset = Dataset(data=data_dicts, transform=transforms)
        loader = DataLoader(dataset, batch_size=1, num_workers=4)

    return loader
