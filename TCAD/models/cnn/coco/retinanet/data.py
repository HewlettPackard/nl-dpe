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

"""Minimal COCO (val2017_no_person) validation pipeline for RetinaNet."""
import os

import torch
import torchvision
import torchvision.transforms.v2 as T
from torchvision.datasets import wrap_dataset_for_transforms_v2


COCO_ROOT = "data/coco_dataset"
VAL_IMAGES = "images/val2017_no_person"
VAL_ANN = "annotations/instances_val2017_no_person.json"


class DetectionPresetEval:
    def __init__(self):
        self.transforms = T.Compose([T.ToImage(), T.ToDtype(torch.float, scale=True), T.ToPureTensor()])

    def __call__(self, img, target):
        return self.transforms(img, target)


def get_coco_val():
    img_folder = os.path.join(COCO_ROOT, VAL_IMAGES)
    ann_file = os.path.join(COCO_ROOT, VAL_ANN)
    dataset = torchvision.datasets.CocoDetection(img_folder, ann_file, transforms=DetectionPresetEval())
    return wrap_dataset_for_transforms_v2(dataset, target_keys=["boxes", "labels", "image_id"])


def collate_fn(batch):
    return tuple(zip(*batch))
