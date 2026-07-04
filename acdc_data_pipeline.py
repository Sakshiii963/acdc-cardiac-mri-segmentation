import os
import random
import shutil
import numpy as np
from typing import List, Tuple

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# =========================
# 1. ORGANIZE DATASET FOLDERS
# =========================

def prepare_dataset_folders(
    source_image_dir="processed_ACDC/images",
    source_mask_dir="processed_ACDC/masks",
    dataset_root="dataset",
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42,
) -> None:
    
    # Set the random seed so that the split is reproducible
    random.seed(seed)

    # Make sure source folders exist
    if not os.path.isdir(source_image_dir):
        raise FileNotFoundError(f"Source image directory not found: {source_image_dir}")
    if not os.path.isdir(source_mask_dir):
        raise FileNotFoundError(f"Source mask directory not found: {source_mask_dir}")

    # Collect all image filenames (only .png files)
    image_files = sorted(
        [f for f in os.listdir(source_image_dir) if f.lower().endswith(".png")]
    )

    # Keep only files that have a corresponding mask file
    paired_files: List[str] = []
    for img_name in image_files:
        mask_name = img_name.replace("img_", "mask_")
        mask_path = os.path.join(source_mask_dir, mask_name)
        if os.path.exists(mask_path):
            paired_files.append(img_name)

    if not paired_files:
        raise RuntimeError("No image–mask pairs found. Check your processed_ACDC folders.")

    # Shuffle paired_files and split into train, test and validation sets
    # Shuffle
    random.shuffle(paired_files)

    total = len(paired_files)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    train_files = paired_files[:train_end]
    val_files = paired_files[train_end:val_end]
    test_files = paired_files[val_end:]

    # Define the target folders
    images_train_dir = os.path.join(dataset_root, "images", "train")
    images_val_dir = os.path.join(dataset_root, "images", "val")
    images_test_dir = os.path.join(dataset_root, "images", "test")
    masks_train_dir = os.path.join(dataset_root, "masks", "train")
    masks_val_dir = os.path.join(dataset_root, "masks", "val")
    masks_test_dir = os.path.join(dataset_root, "masks", "test")

    # Create all target folders if they do not exist
    os.makedirs(images_train_dir, exist_ok=True)
    os.makedirs(images_val_dir, exist_ok=True)
    os.makedirs(images_test_dir, exist_ok=True)
    os.makedirs(masks_train_dir, exist_ok=True)
    os.makedirs(masks_val_dir, exist_ok=True)
    os.makedirs(masks_test_dir, exist_ok=True)

    # Helper function to copy a single pair (image + mask)
    def copy_pair(filename_list: List[str], target_img_dir: str, target_mask_dir: str) -> None:
        for img_name in filename_list:
            mask_name = img_name.replace("img_", "mask_")

            src_img = os.path.join(source_image_dir, img_name)
            src_mask = os.path.join(source_mask_dir, mask_name)

            dst_img = os.path.join(target_img_dir, img_name)
            dst_mask = os.path.join(target_mask_dir, mask_name)

            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_mask, dst_mask)

    # Copy training and validation pairs
    copy_pair(train_files, images_train_dir, masks_train_dir)
    copy_pair(val_files, images_val_dir, masks_val_dir)
    copy_pair(test_files, images_test_dir, masks_test_dir)

    print("Dataset folders prepared.")
    print(f"Total pairs: {len(paired_files)}")
    print(f"Train pairs: {len(train_files)}")
    print(f"Test pairs : {len(test_files)}")
    print(f"Val pairs  : {len(val_files)}")


# =========================
# 2. CUSTOM DATASET CLASS
# =========================

class SegmentationDataset(Dataset):
    """
    A simple Dataset for image segmentation.

    It:
    - Loads images and corresponding masks from two folders.
    - Ensures that image and mask filenames match.
    - Applies transforms to images (and optionally to masks).
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_transform=None,
        mask_transform=None,
    ):
        # Save the folder paths
        self.images_dir = images_dir
        self.masks_dir = masks_dir

        # List all image files
        self.image_files = sorted(
            [f for f in os.listdir(images_dir) if f.lower().endswith(".png")]
        )

        if not self.image_files:
            raise RuntimeError(f"No images found in {images_dir}")

        # Keep only files that have a corresponding mask
        self.paired_files: List[Tuple[str, str]] = []
        for img_name in self.image_files:
            # Here we assume mask names follow the processed ACDC pattern
            mask_name = img_name.replace("img_", "mask_")
            mask_path = os.path.join(masks_dir, mask_name)
            if os.path.exists(mask_path):
                self.paired_files.append((img_name, mask_name))

        if not self.paired_files:
            raise RuntimeError("No matching image–mask pairs found in the dataset folders.")

        # Transforms for image and mask
        self.image_transform = image_transform
        self.mask_transform = mask_transform

    def __len__(self) -> int:
        # Number of image–mask pairs
        return len(self.paired_files)

    def __getitem__(self, idx: int):
        img_name, mask_name = self.paired_files[idx]

        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, mask_name)

        image = Image.open(img_path).convert("L")
        mask = Image.open(mask_path)

        if self.image_transform is not None:
            image = self.image_transform(image)

        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        # ✅ Convert mask to long for loss functions
        mask = mask.squeeze(0).long()

        return image, mask


# =========================
# 3. DATALOADERS
# =========================

def create_dataloaders(
    dataset_root: str = "dataset",
    batch_size: int = 24,
    img_width: int = 256,
    img_height: int = 224,
):
    """
    Create PyTorch DataLoaders for train and validation sets.

    - Images will be resized (if needed), converted to tensors, and normalized.
    - Masks will be resized and converted to tensors, but NOT normalized.
    """

    # Paths to the train/val folders
    train_images_dir = os.path.join(dataset_root, "images", "train")
    val_images_dir = os.path.join(dataset_root, "images", "val")
    test_images_dir = os.path.join(dataset_root, "images", "test")
    test_masks_dir = os.path.join(dataset_root, "masks", "test")
    train_masks_dir = os.path.join(dataset_root, "masks", "train")
    val_masks_dir = os.path.join(dataset_root, "masks", "val")

    # Basic transforms for images
    image_transform = transforms.Compose(
        [
            transforms.Resize((img_height, img_width)),  # (H, W)
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    # For masks, we:
    # - Resize with NEAREST interpolation to avoid creating new label values.
    # - Convert to tensor (will be float, but still contain the original label indices).
    mask_transform = transforms.Compose(
        [
            transforms.Resize((img_height, img_width), interpolation=Image.NEAREST),
            transforms.PILToTensor(),  # keeps labels intact
        ]
    )

    # Create train and validation datasets
    train_dataset = SegmentationDataset(
        images_dir=train_images_dir,
        masks_dir=train_masks_dir,
        image_transform=image_transform,
        mask_transform=mask_transform,
    )

    val_dataset = SegmentationDataset(
        images_dir=val_images_dir,
        masks_dir=val_masks_dir,
        image_transform=image_transform,
        mask_transform=mask_transform,
    )
    test_dataset = SegmentationDataset(
    images_dir=test_images_dir,
    masks_dir=test_masks_dir,
    image_transform=image_transform,
    mask_transform=mask_transform,
    )

    # Wrap datasets in DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # set >0 for speed if your system supports it
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    
    test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    )
    return train_loader, val_loader, test_loader


# =========================
# 4. TEST SCRIPT
# =========================

def test_dataloaders():
    """
    Small test:
    - Prepare dataset folders (if not already done).
    - Create DataLoaders.
    - Load one batch and print shapes.
    - Show one image and its mask for quick visual check.
    """

    # Step 1: Organize dataset on disk.
    # If you have already run this once and the dataset/ folder exists,
    # you can comment out the next line.
    prepare_dataset_folders()

    # Step 2: Create DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders()

    # Step 3: Get one batch from the training loader
    batch = next(iter(train_loader))
    images, masks = batch

    print("Images batch shape:", images.shape)  # [B, C, H, W]
    print("Masks batch shape :", masks.shape)   # [B, 1, H, W]

    # Step 4: Visualize the first image–mask pair in the batch
    print("Searching for non-empty mask...")

    for images, masks in train_loader:
        img = images[0]
        mask = masks[0]

        img = img * 0.5 + 0.5

        img_np = img.squeeze(0).cpu().numpy()
        mask_np = mask.squeeze(0).cpu().numpy()

        print("Unique values:", np.unique(mask_np))

        if len(np.unique(mask_np)) > 1:
            print("Found non-empty mask:", np.unique(mask_np))

            plt.figure(figsize=(8, 4))

            plt.subplot(1, 2, 1)
            plt.imshow(img_np, cmap="gray")
            plt.title("Image")
            plt.axis("off")

            plt.subplot(1, 2, 2)
            plt.imshow(mask_np, vmin=0, vmax=3, cmap="jet")
            plt.colorbar()
            plt.title("Mask")
            plt.axis("off")

            plt.tight_layout()
            plt.show()
            break


if __name__ == "__main__":
    # Running this file directly will:
    # 1) Organize the dataset,
    # 2) Build DataLoaders,
    # 3) Load a batch and visualize it.
    test_dataloaders()

