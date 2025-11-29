import os
import json
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


class PageDataset(Dataset):
    """Dataset for page-level images with ground-truth boxes and texts.

    Expects `meta.json` produced by `gen_paragraphs.py` in the folder containing `images/` and `labels_yolo/`.
    Each entry in meta.json should contain: {"image": "...,", "lines": [{"bbox": [l,t,r,b], "text": "..."}, ...]}
    """

    def __init__(self, meta_path, images_dir):
        meta_path = os.path.abspath(meta_path)
        images_dir = os.path.abspath(images_dir)
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(meta_path)
        with open(meta_path, 'r', encoding='utf-8') as fh:
            meta = json.load(fh)

        self.items = meta.get('items', [])
        self.images_dir = images_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img_name = it['image']
        img_path = os.path.join(self.images_dir, img_name)
        img = Image.open(img_path).convert('L')
        img_np = np.array(img, dtype=np.float32) / 255.0
        # make tensor CHW
        img_t = torch.from_numpy(img_np).unsqueeze(0)

        # boxes and texts
        boxes = []
        texts = []
        for line in it.get('lines', []):
            l, t, r, b = line['bbox']
            boxes.append([l, t, r, b])
            texts.append(line.get('text', ''))

        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)

        return img_t, boxes, texts
