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

"""YOLOv9-C (inference only).

Note: This model is not configurable. All configuration is hard-coded for the
single model (v9-c) and dataset (coco val2017_no_person) this project evaluates.
"""
import torch
from torchmetrics.detection import MeanAveragePrecision

from .model import YOLOv9C
from .postprocess import Vec2Box, PostProcess, to_metrics_format
from .data import YoloValDataset, collate_fn


# ----------------------------- hard-coded config ----------------------------- #
IMAGE_SIZE = [640, 640]
STRIDES = [8, 16, 32]
REG_MAX = 16
CLASS_NUM = 80
NMS = {"min_confidence": 0.0001, "min_iou": 0.7, "max_bbox": 1000}
WEIGHTS_PATH = "weights/coco_yolov9/fp_checkpoint.th"
VAL_CACHE_PATH = "data/coco_dataset/val2017_no_person.cache"
# ----------------------------------------------------------------------------- #


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def yolo(pretrained=True):
    model = YOLOv9C(num_classes=CLASS_NUM, reg_max=REG_MAX).to(device)
    if pretrained:
        state = torch.load(WEIGHTS_PATH, weights_only=False, map_location=device)
        missing, _ = model.load_state_dict(state, strict=False) # strict=False: ignore missing weights for training-only layers
        assert not missing, f"missing weights for inference path: {missing[:8]}"

    converter = Vec2Box(IMAGE_SIZE, device, STRIDES)
    post_process = PostProcess(converter, **NMS)

    metric = MeanAveragePrecision(iou_type="bbox", box_format="xyxy", backend="faster_coco_eval")
    metric.warn_on_many_detections = False

    return model, post_process, metric, to_metrics_format


def prepare_coco_data_for_yolo(batch_size):
    val_dataset = YoloValDataset(VAL_CACHE_PATH, IMAGE_SIZE)
    return None, val_dataset, collate_fn
