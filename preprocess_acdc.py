import os
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm

# =========================
# PATHS
# =========================

dataset_path = "ACDC/training"
output_image_path = "processed_ACDC/images"
output_mask_path = "processed_ACDC/masks"

os.makedirs(output_image_path, exist_ok=True)
os.makedirs(output_mask_path, exist_ok=True)

# =========================
# PARAMETERS
# =========================

IMG_WIDTH = 256
IMG_HEIGHT = 224

# =========================
# NORMALIZATION FUNCTION
# =========================

def normalize_image(img):
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return img

# =========================
# PROCESS DATASET
# =========================

image_counter = 0

patients = os.listdir(dataset_path)

for patient in tqdm(patients):

    patient_folder = os.path.join(dataset_path, patient)

    if not os.path.isdir(patient_folder):
        continue

    files = os.listdir(patient_folder)

    image_files = [f for f in files if "_gt" not in f and f.endswith(".nii.gz")]

    for img_file in image_files:

        img_path = os.path.join(patient_folder, img_file)
        mask_path = img_path.replace(".nii.gz", "_gt.nii.gz")

        if not os.path.exists(mask_path):
            continue

        # =========================
        # LOAD NIFTI FILES
        # =========================

        img_nifti = nib.load(img_path)
        mask_nifti = nib.load(mask_path)

        image = img_nifti.get_fdata()
        mask = mask_nifti.get_fdata()

        # =========================
        # CONVERT 3D → 2D SLICES
        # =========================

        num_slices = image.shape[2]

        for i in range(num_slices):

            img_slice = image[:, :, i]
            mask_slice = mask[:, :, i]

            # Skip empty masks
            if np.sum(mask_slice) == 0:
                continue

            # =========================
            # RESIZE
            # =========================
            img_slice = cv2.resize(img_slice, (IMG_WIDTH, IMG_HEIGHT))
            mask_slice = cv2.resize(mask_slice, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)

            # =========================
            # NORMALIZE
            # =========================
            img_slice = normalize_image(img_slice)

            # Convert to 0-255
            img_slice = (img_slice * 255).astype(np.uint8)
            mask_slice = mask_slice.astype(np.uint8)

            # =========================
            # SAVE FILES
            # =========================
            img_name = f"img_{image_counter:04d}.png"
            mask_name = f"mask_{image_counter:04d}.png"

            cv2.imwrite(os.path.join(output_image_path, img_name), img_slice)
            cv2.imwrite(os.path.join(output_mask_path, mask_name), mask_slice)

            image_counter += 1

print("Preprocessing Completed")
print("Total slices saved:", image_counter)
