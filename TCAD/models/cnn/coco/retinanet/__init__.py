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

"""RetinaNet (inference only).

Note: This model is not configurable. 
"""

import torch

from .model import retinanet_resnet50_fpn
from .data import get_coco_val, collate_fn
from .eval import evaluate


WEIGHTS_PATH = "weights/coco_retinanet/fp_checkpoint.pth"


def retinanet(pretrained):
    model = retinanet_resnet50_fpn()
    if pretrained:
        ckpt = torch.load(WEIGHTS_PATH, weights_only=False)
        model.load_state_dict(ckpt, strict=True)
    return model


def prepare_coco_data_for_retinanet():
    return None, get_coco_val(), collate_fn
