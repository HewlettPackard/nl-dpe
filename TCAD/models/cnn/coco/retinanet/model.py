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

import math
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F

from ...imagenet.resnet import resnet50


NUM_CLASSES = 91
NUM_ANCHORS = 9  # 3 sizes * 3 aspect_ratios per level
FPN_OUT_CHANNELS = 256
ANCHOR_SIZES = tuple((x, int(x * 2 ** (1.0 / 3)), int(x * 2 ** (2.0 / 3))) for x in [32, 64, 128, 256, 512])
ASPECT_RATIOS = (0.5, 1.0, 2.0)


# =====================================================================
# Utility Functions
# =====================================================================


def box_iou(boxes1, boxes2):
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / union


def clip_boxes_to_image(boxes, size):
    dim = boxes.dim()
    boxes_x = boxes[..., 0::2]
    boxes_y = boxes[..., 1::2]
    height, width = size
    boxes_x = boxes_x.clamp(min=0, max=width)
    boxes_y = boxes_y.clamp(min=0, max=height)
    clipped_boxes = torch.stack((boxes_x, boxes_y), dim=dim)
    return clipped_boxes.reshape(boxes.shape)


def nms(boxes, scores, iou_threshold):
    keep = []
    order = scores.argsort(descending=True)
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        remaining = order[1:]
        ious = box_iou(boxes[i].unsqueeze(0), boxes[remaining])[0]
        mask = ious <= iou_threshold
        order = remaining[mask]
    if keep:
        return torch.stack(keep)
    return torch.zeros(0, dtype=torch.long, device=boxes.device)


def batched_nms(boxes, scores, idxs, iou_threshold):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    max_coordinate = boxes.max()
    offsets = idxs.to(boxes) * (max_coordinate + 1)
    boxes_for_nms = boxes + offsets[:, None]
    return nms(boxes_for_nms, scores, iou_threshold)


def resize_boxes(boxes, original_size, new_size):
    ratios = [
        torch.tensor(s, dtype=torch.float32, device=boxes.device)
        / torch.tensor(s_orig, dtype=torch.float32, device=boxes.device)
        for s, s_orig in zip(new_size, original_size)
    ]
    ratio_height, ratio_width = ratios
    xmin, ymin, xmax, ymax = boxes.unbind(1)
    xmin = xmin * ratio_width
    xmax = xmax * ratio_width
    ymin = ymin * ratio_height
    ymax = ymax * ratio_height
    return torch.stack((xmin, ymin, xmax, ymax), dim=1)


def decode_boxes(rel_codes, boxes):
    boxes = boxes.to(rel_codes.dtype)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    ctr_x = boxes[:, 0] + 0.5 * widths
    ctr_y = boxes[:, 1] + 0.5 * heights

    dx = rel_codes[:, 0::4]
    dy = rel_codes[:, 1::4]
    dw = torch.clamp(rel_codes[:, 2::4], max=math.log(1000.0 / 16))
    dh = torch.clamp(rel_codes[:, 3::4], max=math.log(1000.0 / 16))

    pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
    pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
    pred_w = torch.exp(dw) * widths[:, None]
    pred_h = torch.exp(dh) * heights[:, None]

    c_to_c_w = 0.5 * pred_w
    c_to_c_h = 0.5 * pred_h

    pred_boxes = torch.stack((
        pred_ctr_x - c_to_c_w, pred_ctr_y - c_to_c_h,
        pred_ctr_x + c_to_c_w, pred_ctr_y + c_to_c_h,
    ), dim=2).flatten(1)
    return pred_boxes


# =====================================================================
# Conv2dNormActivation (norm_layer always None in this model)
# =====================================================================


class Conv2dNormActivation(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, activation_layer=nn.ReLU):
        if padding is None:
            padding = (kernel_size - 1) // 2
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True)]
        if activation_layer is not None:
            layers.append(activation_layer(inplace=True))
        super().__init__(*layers)


# =====================================================================
# ImageList & GeneralizedRCNNTransform (inference only, hardcoded)
# =====================================================================


class ImageList:
    def __init__(self, tensors, image_sizes):
        self.tensors = tensors
        self.image_sizes = image_sizes


class GeneralizedRCNNTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_mean = [0.485, 0.456, 0.406]
        self.image_std = [0.229, 0.224, 0.225]

    def forward(self, images):
        images = [self.resize(self.normalize(img)) for img in images]
        image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]
        images = self.batch_images(images)
        return ImageList(images, image_sizes)

    def normalize(self, image):
        dtype, device = image.dtype, image.device
        mean = torch.as_tensor(self.image_mean, dtype=dtype, device=device)
        std = torch.as_tensor(self.image_std, dtype=dtype, device=device)
        return (image - mean[:, None, None]) / std[:, None, None]

    def resize(self, image):
        im_shape = image.shape[-2:]
        scale_factor = min(800 / min(im_shape), 1333 / max(im_shape))
        return F.interpolate(image[None], scale_factor=scale_factor, mode='bilinear',
                             recompute_scale_factor=True, align_corners=False)[0]

    def batch_images(self, images):
        max_size = [max(s) for s in zip(*[img.shape for img in images])]
        max_size[1] = int(math.ceil(max_size[1] / 32.0) * 32)
        max_size[2] = int(math.ceil(max_size[2] / 32.0) * 32)
        batch_shape = [len(images)] + max_size
        batched_imgs = images[0].new_full(batch_shape, 0)
        for i in range(batched_imgs.shape[0]):
            img = images[i]
            batched_imgs[i, :img.shape[0], :img.shape[1], :img.shape[2]].copy_(img)
        return batched_imgs

    def postprocess(self, result, image_shapes, original_image_sizes):
        for i, (pred, im_s, o_im_s) in enumerate(zip(result, image_shapes, original_image_sizes)):
            result[i]['boxes'] = resize_boxes(pred['boxes'], im_s, o_im_s)
        return result


# =====================================================================
# Feature Pyramid Network (in_channels=[512,1024,2048], out=256)
# =====================================================================


class FeaturePyramidNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner_blocks = nn.ModuleList()
        self.layer_blocks = nn.ModuleList()
        for in_channels in [512, 1024, 2048]:
            self.inner_blocks.append(Conv2dNormActivation(in_channels, 256, kernel_size=1, padding=0, activation_layer=None))
            self.layer_blocks.append(Conv2dNormActivation(256, 256, kernel_size=3, activation_layer=None))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.extra_blocks = LastLevelP6P7()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get('version', None)
        if version is None or version < 2:
            num_blocks = len(self.inner_blocks)
            for block in ['inner_blocks', 'layer_blocks']:
                for i in range(num_blocks):
                    for type in ['weight', 'bias']:
                        old_key = f'{prefix}{block}.{i}.{type}'
                        new_key = f'{prefix}{block}.{i}.0.{type}'
                        if old_key in state_dict:
                            state_dict[new_key] = state_dict.pop(old_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def get_result_from_inner_blocks(self, x, idx):
        num_blocks = len(self.inner_blocks)
        if idx < 0:
            idx += num_blocks
        out = x
        for i, module in enumerate(self.inner_blocks):
            if i == idx:
                out = module(x)
        return out

    def get_result_from_layer_blocks(self, x, idx):
        num_blocks = len(self.layer_blocks)
        if idx < 0:
            idx += num_blocks
        out = x
        for i, module in enumerate(self.layer_blocks):
            if i == idx:
                out = module(x)
        return out

    def forward(self, x):
        names = list(x.keys())
        x = list(x.values())
        last_inner = self.get_result_from_inner_blocks(x[-1], -1)
        results = [self.get_result_from_layer_blocks(last_inner, -1)]
        for idx in range(len(x) - 2, -1, -1):
            inner_lateral = self.get_result_from_inner_blocks(x[idx], idx)
            inner_top_down = F.interpolate(last_inner, size=inner_lateral.shape[-2:], mode='nearest')
            last_inner = inner_lateral + inner_top_down
            results.insert(0, self.get_result_from_layer_blocks(last_inner, idx))
        results, names = self.extra_blocks(results, x, names)
        return OrderedDict(zip(names, results))


class LastLevelP6P7(nn.Module):
    def __init__(self):
        super().__init__()
        self.p6 = nn.Conv2d(256, 256, 3, 2, 1)
        self.relu = nn.ReLU(inplace=True)
        self.p7 = nn.Conv2d(256, 256, 3, 2, 1)
        for module in [self.p6, self.p7]:
            nn.init.kaiming_uniform_(module.weight, a=1)
            nn.init.constant_(module.bias, 0)

    def forward(self, p, c, names):
        p6 = self.p6(p[-1])
        p7 = self.p7(self.relu(p6))
        p.extend([p6, p7])
        names.extend(['p6', 'p7'])
        return p, names


# =====================================================================
# Backbone (ResNet50 + FPN, returned_layers=[2,3,4])
# =====================================================================


class IntermediateLayerGetter(nn.ModuleDict):
    def __init__(self, model):
        layers = OrderedDict()
        for name, module in model.named_children():
            layers[name] = module
            if name == 'layer4':
                break
        super().__init__(layers)

    def forward(self, x):
        out = OrderedDict()
        for name, module in self.items():
            x = module(x)
            if name == 'layer2':
                out['0'] = x
            elif name == 'layer3':
                out['1'] = x
            elif name == 'layer4':
                out['2'] = x
        return out


class BackboneWithFPN(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.body = IntermediateLayerGetter(backbone)
        self.fpn = FeaturePyramidNetwork()
        self.out_channels = FPN_OUT_CHANNELS

    def forward(self, x):
        return self.fpn(self.body(x))


# =====================================================================
# Anchor Generator (hardcoded: 5 levels, 3 scales, 3 aspect ratios)
# =====================================================================


class AnchorGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell_anchors = [self._generate_anchors(sizes) for sizes in ANCHOR_SIZES]

    @staticmethod
    def _generate_anchors(scales, dtype=torch.float32, device=torch.device('cpu')):
        scales = torch.as_tensor(scales, dtype=dtype, device=device)
        aspect_ratios = torch.as_tensor(ASPECT_RATIOS, dtype=dtype, device=device)
        h_ratios = torch.sqrt(aspect_ratios)
        w_ratios = 1 / h_ratios
        ws = (w_ratios[:, None] * scales[None, :]).view(-1)
        hs = (h_ratios[:, None] * scales[None, :]).view(-1)
        return (torch.stack([-ws, -hs, ws, hs], dim=1) / 2).round()

    def forward(self, image_list, feature_maps):
        grid_sizes = [fm.shape[-2:] for fm in feature_maps]
        image_size = image_list.tensors.shape[-2:]
        dtype, device = feature_maps[0].dtype, feature_maps[0].device
        strides = [
            [torch.empty((), dtype=torch.int64, device=device).fill_(image_size[0] // g[0]),
             torch.empty((), dtype=torch.int64, device=device).fill_(image_size[1] // g[1])]
            for g in grid_sizes
        ]
        cell_anchors = [ca.to(dtype=dtype, device=device) for ca in self.cell_anchors]
        anchors_over_all = []
        for size, stride, base_anchors in zip(grid_sizes, strides, cell_anchors):
            grid_height, grid_width = size
            stride_height, stride_width = stride
            shifts_x = torch.arange(0, grid_width, dtype=torch.int32, device=device) * stride_width
            shifts_y = torch.arange(0, grid_height, dtype=torch.int32, device=device) * stride_height
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
            shifts = torch.stack((shift_x.reshape(-1), shift_y.reshape(-1),
                                  shift_x.reshape(-1), shift_y.reshape(-1)), dim=1)
            anchors_over_all.append((shifts.view(-1, 1, 4) + base_anchors.view(1, -1, 4)).reshape(-1, 4))
        return [torch.cat(anchors_over_all) for _ in range(len(image_list.image_sizes))]


# =====================================================================
# RetinaNet (inference only, COCO 91 classes, 9 anchors/location)
# =====================================================================


def _v1_to_v2_weights(state_dict, prefix):
    for i in range(4):
        for type in ['weight', 'bias']:
            old_key = f'{prefix}conv.{2*i}.{type}'
            new_key = f'{prefix}conv.{i}.0.{type}'
            if old_key in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)


class RetinaNetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classification_head = RetinaNetClassificationHead()
        self.regression_head = RetinaNetRegressionHead()

    def forward(self, x):
        return {'cls_logits': self.classification_head(x), 'bbox_regression': self.regression_head(x)}


class RetinaNetClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        conv = []
        for _ in range(4):
            conv.append(Conv2dNormActivation(256, 256))
        self.conv = nn.Sequential(*conv)
        for layer in self.conv.modules():
            if isinstance(layer, nn.Conv2d):
                torch.nn.init.normal_(layer.weight, std=0.01)
                if layer.bias is not None:
                    torch.nn.init.constant_(layer.bias, 0)
        self.cls_logits = nn.Conv2d(256, NUM_ANCHORS * NUM_CLASSES, kernel_size=3, stride=1, padding=1)
        torch.nn.init.normal_(self.cls_logits.weight, std=0.01)
        torch.nn.init.constant_(self.cls_logits.bias, -math.log(99.0))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get('version', None)
        if version is None or version < 2:
            _v1_to_v2_weights(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        all_cls_logits = []
        for features in x:
            cls_logits = self.cls_logits(self.conv(features))
            N, _, H, W = cls_logits.shape
            cls_logits = cls_logits.view(N, -1, NUM_CLASSES, H, W)
            cls_logits = cls_logits.permute(0, 3, 4, 1, 2).reshape(N, -1, NUM_CLASSES)
            all_cls_logits.append(cls_logits)
        return torch.cat(all_cls_logits, dim=1)


class RetinaNetRegressionHead(nn.Module):
    def __init__(self):
        super().__init__()
        conv = []
        for _ in range(4):
            conv.append(Conv2dNormActivation(256, 256))
        self.conv = nn.Sequential(*conv)
        self.bbox_reg = nn.Conv2d(256, NUM_ANCHORS * 4, kernel_size=3, stride=1, padding=1)
        torch.nn.init.normal_(self.bbox_reg.weight, std=0.01)
        torch.nn.init.zeros_(self.bbox_reg.bias)
        for layer in self.conv.modules():
            if isinstance(layer, nn.Conv2d):
                torch.nn.init.normal_(layer.weight, std=0.01)
                if layer.bias is not None:
                    torch.nn.init.zeros_(layer.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get('version', None)
        if version is None or version < 2:
            _v1_to_v2_weights(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        all_bbox_regression = []
        for features in x:
            bbox_regression = self.bbox_reg(self.conv(features))
            N, _, H, W = bbox_regression.shape
            bbox_regression = bbox_regression.view(N, -1, 4, H, W)
            bbox_regression = bbox_regression.permute(0, 3, 4, 1, 2).reshape(N, -1, 4)
            all_bbox_regression.append(bbox_regression)
        return torch.cat(all_bbox_regression, dim=1)


class RetinaNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.anchor_generator = AnchorGenerator()
        self.head = RetinaNetHead()
        self.transform = GeneralizedRCNNTransform()
        self.score_thresh = 0.05
        self.nms_thresh = 0.5
        self.detections_per_img = 300
        self.topk_candidates = 1000

    def postprocess_detections(self, head_outputs, anchors, image_shapes):
        class_logits = head_outputs['cls_logits']
        box_regression = head_outputs['bbox_regression']
        detections = []
        for index in range(len(image_shapes)):
            box_regression_per_image = [br[index] for br in box_regression]
            logits_per_image = [cl[index] for cl in class_logits]
            anchors_per_image, image_shape = anchors[index], image_shapes[index]
            image_boxes, image_scores, image_labels = [], [], []
            for box_regression_per_level, logits_per_level, anchors_per_level in zip(
                box_regression_per_image, logits_per_image, anchors_per_image
            ):
                scores_per_level = torch.sigmoid(logits_per_level).flatten()
                keep_idxs = scores_per_level > self.score_thresh
                scores_per_level = scores_per_level[keep_idxs]
                topk_idxs = torch.where(keep_idxs)[0]
                num_topk = min(topk_idxs.size(0), self.topk_candidates)
                scores_per_level, idxs = scores_per_level.topk(num_topk)
                topk_idxs = topk_idxs[idxs]
                anchor_idxs = torch.div(topk_idxs, NUM_CLASSES, rounding_mode='floor')
                labels_per_level = topk_idxs % NUM_CLASSES
                boxes_per_level = decode_boxes(
                    box_regression_per_level[anchor_idxs], anchors_per_level[anchor_idxs]
                )
                boxes_per_level = clip_boxes_to_image(boxes_per_level, image_shape)
                image_boxes.append(boxes_per_level)
                image_scores.append(scores_per_level)
                image_labels.append(labels_per_level)
            image_boxes = torch.cat(image_boxes, dim=0)
            image_scores = torch.cat(image_scores, dim=0)
            image_labels = torch.cat(image_labels, dim=0)
            keep = batched_nms(image_boxes, image_scores, image_labels, self.nms_thresh)
            keep = keep[:self.detections_per_img]
            detections.append({
                'boxes': image_boxes[keep],
                'scores': image_scores[keep],
                'labels': image_labels[keep],
            })
        return detections

    def forward(self, images):
        original_image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]
        images = self.transform(images)
        features = list(self.backbone(images.tensors).values())
        head_outputs = self.head(features)
        anchors = self.anchor_generator(images, features)

        num_anchors_per_level = [x.size(2) * x.size(3) for x in features]
        HW = sum(num_anchors_per_level)
        A = head_outputs['cls_logits'].size(1) // HW
        num_anchors_per_level = [hw * A for hw in num_anchors_per_level]
        split_head_outputs = {k: list(v.split(num_anchors_per_level, dim=1)) for k, v in head_outputs.items()}
        split_anchors = [list(a.split(num_anchors_per_level)) for a in anchors]
        detections = self.postprocess_detections(split_head_outputs, split_anchors, images.image_sizes)
        return self.transform.postprocess(detections, images.image_sizes, original_image_sizes)


def retinanet_resnet50_fpn():
    backbone = BackboneWithFPN(resnet50())
    return RetinaNet(backbone)
