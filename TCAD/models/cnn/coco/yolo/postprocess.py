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

"""Post-processing for YOLOv9-C: raw head outputs -> boxes -> NMS."""
import torch
from einops import rearrange
from torchvision.ops import batched_nms


def generate_anchors(image_size, strides):
    """Anchor-center grid and per-anchor stride scaler for the given image size."""
    W, H = image_size
    anchors, scaler = [], []
    for stride in strides:
        anchor_num = W // stride * H // stride
        scaler.append(torch.full((anchor_num,), stride))
        shift = stride // 2
        h = torch.arange(0, H, stride) + shift
        w = torch.arange(0, W, stride) + shift
        if torch.__version__ >= "2.3.0":
            anchor_h, anchor_w = torch.meshgrid(h, w, indexing="ij")
        else:
            anchor_h, anchor_w = torch.meshgrid(h, w)
        anchor = torch.stack([anchor_w.flatten(), anchor_h.flatten()], dim=-1)
        anchors.append(anchor)
    return torch.cat(anchors, dim=0), torch.cat(scaler, dim=0)


class Vec2Box:
    """Convert the distance-vector head outputs into xyxy boxes."""

    def __init__(self, image_size, device, strides=(8, 16, 32)):
        self.device = device
        self.strides = list(strides)
        anchor_grid, scaler = generate_anchors(image_size, self.strides)
        self.image_size = image_size
        self.anchor_grid, self.scaler = anchor_grid.to(device), scaler.to(device)

    def update(self, image_size):
        if self.image_size == image_size:
            return
        anchor_grid, scaler = generate_anchors(image_size, self.strides)
        self.image_size = image_size
        self.anchor_grid, self.scaler = anchor_grid.to(self.device), scaler.to(self.device)

    def __call__(self, predicts):
        preds_cls, preds_anc, preds_box = [], [], []
        for layer_output in predicts:
            pred_cls, pred_anc, pred_box = layer_output
            preds_cls.append(rearrange(pred_cls, "B C h w -> B (h w) C"))
            preds_anc.append(rearrange(pred_anc, "B A R h w -> B (h w) R A"))
            preds_box.append(rearrange(pred_box, "B X h w -> B (h w) X"))
        preds_cls = torch.concat(preds_cls, dim=1)
        preds_anc = torch.concat(preds_anc, dim=1)
        preds_box = torch.concat(preds_box, dim=1)

        pred_LTRB = preds_box * self.scaler.view(1, -1, 1)
        lt, rb = pred_LTRB.chunk(2, dim=-1)
        preds_box = torch.cat([self.anchor_grid - lt, self.anchor_grid + rb], dim=-1)
        return preds_cls, preds_anc, preds_box


def bbox_nms(cls_dist, bbox, min_confidence, min_iou, max_bbox):
    cls_dist = cls_dist.sigmoid()
    batch_idx, valid_grid, valid_cls = torch.where(cls_dist > min_confidence)
    valid_con = cls_dist[batch_idx, valid_grid, valid_cls]
    valid_box = bbox[batch_idx, valid_grid]

    nms_idx = batched_nms(valid_box, valid_con, batch_idx + valid_cls * bbox.size(0), min_iou)
    predicts_nms = []
    for idx in range(cls_dist.size(0)):
        instance_idx = nms_idx[idx == batch_idx[nms_idx]]
        predict_nms = torch.cat(
            [valid_cls[instance_idx][:, None], valid_box[instance_idx], valid_con[instance_idx][:, None]], dim=-1
        )
        predicts_nms.append(predict_nms[:max_bbox])
    return predicts_nms


class PostProcess:
    """Scale predictions to the evaluation image size and apply NMS."""

    def __init__(self, converter, min_confidence, min_iou, max_bbox):
        self.converter = converter
        self.min_confidence = min_confidence
        self.min_iou = min_iou
        self.max_bbox = max_bbox

    def __call__(self, predict, image_size=None):
        if image_size is not None:
            self.converter.update(image_size)
        pred_class, _, pred_bbox = self.converter(predict)
        return bbox_nms(pred_class, pred_bbox, self.min_confidence, self.min_iou, self.max_bbox)


def to_metrics_format(prediction):
    prediction = prediction[prediction[:, 0] != -1]
    bbox = {"boxes": prediction[:, 1:5], "labels": prediction[:, 0].int()}
    if prediction.size(1) == 6:
        bbox["scores"] = prediction[:, 5]
    return bbox
