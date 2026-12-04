###
# Copyright (2026) Hewlett Packard Enterprise Development LP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###

"""Minimal COCO (val2017_no_person) validation data pipeline for YOLOv9-C.

Loads the prebuilt cache, letterboxes each image to 640x640, and returns targets
scaled to that space -- matching the original validation path (no augmentation,
no dynamic shape, no reverse-tensor un-padding during evaluation).
"""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def tensorlize(data):
    img_paths, bboxes, img_ratios = zip(*data)
    max_box = max(bbox.size(0) for bbox in bboxes)
    padded_bbox_list = []
    for bbox in bboxes:
        padding = torch.full((max_box, 5), -1, dtype=torch.float32)
        padding[: bbox.size(0)] = bbox
        padded_bbox_list.append(padding)
    return np.array(img_paths), np.stack(padded_bbox_list), np.array(img_ratios)


class PadAndResize:
    """Letterbox-resize an image to the target size and remap normalized boxes."""

    def __init__(self, image_size, background_color=(114, 114, 114)):
        self.target_width, self.target_height = image_size
        self.background_color = background_color

    def __call__(self, image, boxes):
        img_width, img_height = image.size
        scale = min(self.target_width / img_width, self.target_height / img_height)
        new_width, new_height = int(img_width * scale), int(img_height * scale)

        resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        pad_left = (self.target_width - new_width) // 2
        pad_top = (self.target_height - new_height) // 2
        padded_image = Image.new("RGB", (self.target_width, self.target_height), self.background_color)
        padded_image.paste(resized_image, (pad_left, pad_top))

        boxes[:, [1, 3]] = (boxes[:, [1, 3]] * new_width + pad_left) / self.target_width
        boxes[:, [2, 4]] = (boxes[:, [2, 4]] * new_height + pad_top) / self.target_height

        rev_tensor = torch.tensor([scale, pad_left, pad_top, pad_left, pad_top])
        return padded_image, boxes, rev_tensor


class YoloValDataset(Dataset):
    def __init__(self, cache_path, image_size=(640, 640)):
        data = torch.load(cache_path, weights_only=False)
        self.img_paths, self.bboxes, self.ratios = tensorlize(data)
        self.image_size = image_size
        self.pad_resize = PadAndResize(image_size)

    def __len__(self):
        return len(self.bboxes)

    def get_data(self, idx):
        img_path, bboxes = self.img_paths[idx], self.bboxes[idx]
        valid_mask = bboxes[:, 0] != -1
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        return img, torch.from_numpy(bboxes[valid_mask]), img_path

    def __getitem__(self, idx):
        img, bboxes, img_path = self.get_data(idx)
        img, bboxes, rev_tensor = self.pad_resize(img, bboxes)
        img = TF.to_tensor(img)
        bboxes[:, [1, 3]] *= self.image_size[0]
        bboxes[:, [2, 4]] *= self.image_size[1]
        return img, bboxes, rev_tensor, img_path


def collate_fn(batch):
    batch_size = len(batch)
    target_sizes = [item[1].size(0) for item in batch]
    batch_targets = torch.zeros(batch_size, min(max(target_sizes), 100), 5)
    batch_targets[:, :, 0] = -1
    for idx, target_size in enumerate(target_sizes):
        batch_targets[idx, : min(target_size, 100)] = batch[idx][1][:100]

    batch_images, _, batch_reverse, batch_path = zip(*batch)
    batch_images = torch.stack(batch_images)
    batch_reverse = torch.stack(batch_reverse)
    return batch_size, batch_images, batch_targets, batch_reverse, batch_path
