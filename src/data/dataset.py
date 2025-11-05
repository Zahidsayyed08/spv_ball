# src/data/dataset.py
import os
import shutil
import random
from sklearn.model_selection import train_test_split
from typing import List, Tuple
from PIL import Image
import json

RAW_DIR = os.path.join("data", "raw", "train")
PROCESSED_DIR = os.path.join("data", "processed")
IMG_DIRNAME = "images"
LBL_DIRNAME = "labels"
IMG_EXTS = (".jpg", ".jpeg", ".png")

def list_images(imgs_dir: str) -> List[str]:
    return sorted([f for f in os.listdir(imgs_dir) if f.lower().endswith(IMG_EXTS)])

def split_dataset(seed: int = 42, test_size: float = 0.2) -> Tuple[int,int,int]:
    imgs_dir = os.path.join(RAW_DIR, IMG_DIRNAME)
    labels_dir = os.path.join(RAW_DIR, LBL_DIRNAME)
    assert os.path.exists(imgs_dir), f"{imgs_dir} not found"
    images = list_images(imgs_dir)
    if len(images) == 0:
        raise RuntimeError("No images found in " + imgs_dir)
    train, temp = train_test_split(images, test_size=test_size, random_state=seed)
    val, test = train_test_split(temp, test_size=0.5, random_state=seed)

    def copy_split(name, items):
        out_img = os.path.join(PROCESSED_DIR, name, IMG_DIRNAME)
        out_lbl = os.path.join(PROCESSED_DIR, name, LBL_DIRNAME)
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)
        for img in items:
            base = os.path.splitext(img)[0]
            src_img = os.path.join(imgs_dir, img)
            src_lbl = os.path.join(labels_dir, base + ".txt")
            shutil.copy2(src_img, out_img)
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, out_lbl)
            else:
                # create empty label if missing (optional)
                open(os.path.join(out_lbl, base + ".txt"), "w").close()
                print(f"WARNING: missing label for {img} — created empty label.")

    copy_split("train", train)
    copy_split("val", val)
    copy_split("test", test)

    # Save split summary
    summary = {
        "train": len(train),
        "val": len(val),
        "test": len(test)
    }
    with open(os.path.join(PROCESSED_DIR, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Split done. Summary:", summary)
    return len(train), len(val), len(test)

# Utility to read YOLO labels and return boxes in pixel coords
def read_yolo_label(label_path: str, img_size: Tuple[int,int]) -> List[Tuple[int,int,int,int,int]]:
    # returns list of (cls, x1, y1, x2, y2)
    boxes = []
    w_img, h_img = img_size
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw/2) * w_img)
            y1 = int((yc - bh/2) * h_img)
            x2 = int((xc + bw/2) * w_img)
            y2 = int((yc + bh/2) * h_img)
            boxes.append((cls, x1, y1, x2, y2))
    return boxes

if __name__ == "__main__":
    split_dataset()
