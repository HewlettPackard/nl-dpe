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

from .yolo import yolo, prepare_coco_data_for_yolo
from .retinanet import retinanet, prepare_coco_data_for_retinanet


def get_coco_model_yolo(batch_size, pretrained=True):
    model, post_process, metric, to_metrics_format = yolo(pretrained)
    train_dataset, val_dataset, collate_fn = prepare_coco_data_for_yolo(batch_size)

    return model, post_process, metric, to_metrics_format, train_dataset, val_dataset, collate_fn


def get_coco_model_retinanet(pretrained=True):
    model = retinanet(pretrained)
    train_dataset, val_dataset, collate_fn = prepare_coco_data_for_retinanet()

    return model, train_dataset, val_dataset, collate_fn
