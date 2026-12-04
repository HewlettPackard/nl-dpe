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

"""Inference-only YOLOv9-C.

Only the layers used at inference are kept (model.0..model.22). The training-only
auxiliary deep-supervision branch (original model.23..model.38) is dropped. Block
implementations are copied verbatim from the original so the numerics/weights match
exactly; `self.model` keeps the original ModuleList indices so the pretrained
checkpoint loads directly (strict=False drops the unused auxiliary keys).
"""
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange

from models.utils.layers import Softmax


# ----------------------------- helpers ----------------------------- #


def auto_pad(kernel_size, dilation=1, **kwargs):
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    pad_h = ((kernel_size[0] - 1) * dilation[0]) // 2
    pad_w = ((kernel_size[1] - 1) * dilation[1]) // 2
    return (pad_h, pad_w)


def create_activation_function(activation):
    if not activation or str(activation).lower() in ["false", "none"]:
        return nn.Identity()
    activation_map = {
        name.lower(): obj
        for name, obj in nn.modules.activation.__dict__.items()
        if isinstance(obj, type) and issubclass(obj, nn.Module)
    }
    return activation_map[activation.lower()](inplace=True)


def round_up(x, div=1):
    return x + (-x % div)


# ----------------------------- basic blocks ----------------------------- #


class Conv(nn.Module):
    """Convolution + batch-norm + activation."""

    def __init__(self, in_channels, out_channels, kernel_size, *, activation="SiLU", **kwargs):
        super().__init__()
        kwargs.setdefault("padding", auto_pad(kernel_size, **kwargs))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=3e-2)
        self.act = create_activation_function(activation)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Pool(nn.Module):
    def __init__(self, method="max", kernel_size=2, **kwargs):
        super().__init__()
        kwargs.setdefault("padding", auto_pad(kernel_size, **kwargs))
        pool_classes = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}
        self.pool = pool_classes[method.lower()](kernel_size=kernel_size, **kwargs)

    def forward(self, x):
        return self.pool(x)


class Concat(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.cat(x, self.dim)


class UpSample(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.UpSample = nn.Upsample(**kwargs)

    def forward(self, x):
        return self.UpSample(x)


# ----------------------------- backbone blocks ----------------------------- #


class RepConv(nn.Module):
    """Two parallel convolutions (kxk + 1x1) summed, then activation."""

    def __init__(self, in_channels, out_channels, kernel_size=3, *, activation="SiLU", **kwargs):
        super().__init__()
        self.act = create_activation_function(activation)
        self.conv1 = Conv(in_channels, out_channels, kernel_size, activation=False, **kwargs)
        self.conv2 = Conv(in_channels, out_channels, 1, activation=False, **kwargs)

    def forward(self, x):
        return self.act(self.conv1(x) + self.conv2(x))


class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, *, kernel_size=(3, 3), residual=True, expand=1.0, **kwargs):
        super().__init__()
        neck_channels = int(out_channels * expand)
        self.conv1 = RepConv(in_channels, neck_channels, kernel_size[0], **kwargs)
        self.conv2 = Conv(neck_channels, out_channels, kernel_size[1], **kwargs)
        self.residual = residual
        if residual and (in_channels != out_channels):
            self.residual = False

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.residual else y


class RepNCSP(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, *, csp_expand=0.5, repeat_num=1, neck_args={}, **kwargs):
        super().__init__()
        neck_channels = int(out_channels * csp_expand)
        self.conv1 = Conv(in_channels, neck_channels, kernel_size, **kwargs)
        self.conv2 = Conv(in_channels, neck_channels, kernel_size, **kwargs)
        self.conv3 = Conv(2 * neck_channels, out_channels, kernel_size, **kwargs)
        self.bottleneck = nn.Sequential(
            *[Bottleneck(neck_channels, neck_channels, **neck_args) for _ in range(repeat_num)]
        )

    def forward(self, x):
        x1 = self.bottleneck(self.conv1(x))
        x2 = self.conv2(x)
        return self.conv3(torch.cat((x1, x2), dim=1))


class RepNCSPELAN(nn.Module):
    def __init__(self, in_channels, out_channels, part_channels, *, process_channels=None, csp_args={}, csp_neck_args={}, **kwargs):
        super().__init__()
        if process_channels is None:
            process_channels = part_channels // 2
        self.conv1 = Conv(in_channels, part_channels, 1, **kwargs)
        self.conv2 = nn.Sequential(
            RepNCSP(part_channels // 2, process_channels, neck_args=csp_neck_args, **csp_args),
            Conv(process_channels, process_channels, 3, padding=1, **kwargs),
        )
        self.conv3 = nn.Sequential(
            RepNCSP(process_channels, process_channels, neck_args=csp_neck_args, **csp_args),
            Conv(process_channels, process_channels, 3, padding=1, **kwargs),
        )
        self.conv4 = Conv(part_channels + 2 * process_channels, out_channels, 1, **kwargs)

    def forward(self, x):
        x1, x2 = self.conv1(x).chunk(2, 1)
        x3 = self.conv2(x2)
        x4 = self.conv3(x3)
        x5 = self.conv4(torch.cat([x1, x2, x3, x4], dim=1))
        return x5


class ADown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        half_in_channels = in_channels // 2
        half_out_channels = out_channels // 2
        mid_layer = {"kernel_size": 3, "stride": 2}
        self.avg_pool = Pool("avg", kernel_size=2, stride=1)
        self.conv1 = Conv(half_in_channels, half_out_channels, **mid_layer)
        self.max_pool = Pool("max", **mid_layer)
        self.conv2 = Conv(half_in_channels, half_out_channels, kernel_size=1)

    def forward(self, x):
        x = self.avg_pool(x)
        x1, x2 = x.chunk(2, dim=1)
        x1 = self.conv1(x1)
        x2 = self.max_pool(x2)
        x2 = self.conv2(x2)
        return torch.cat((x1, x2), dim=1)


class SPPELAN(nn.Module):
    def __init__(self, in_channels, out_channels, neck_channels=None):
        super().__init__()
        neck_channels = neck_channels or out_channels // 2
        self.conv1 = Conv(in_channels, neck_channels, kernel_size=1)
        self.pools = nn.ModuleList([Pool("max", 5, stride=1) for _ in range(3)])
        self.conv5 = Conv(4 * neck_channels, out_channels, kernel_size=1)

    def forward(self, x):
        features = [self.conv1(x)]
        for pool in self.pools:
            features.append(pool(features[-1]))
        return self.conv5(torch.cat(features, dim=1))


# ----------------------------- detection head ----------------------------- #


class Anchor2Vec(nn.Module):
    def __init__(self, reg_max=16):
        super().__init__()
        reverse_reg = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1, 1)
        self.anc2vec = nn.Conv3d(in_channels=reg_max, out_channels=1, kernel_size=1, bias=False)
        self.anc2vec.weight = nn.Parameter(reverse_reg, requires_grad=False)

        self.softmax = Softmax()

    def forward(self, anchor_x):
        anchor_x = rearrange(anchor_x, "B (P R) h w -> B R P h w", P=4)
        vector_x = self.softmax(anchor_x, dim=1)
        vector_x = self.anc2vec(vector_x)[:, 0]
        return anchor_x, vector_x


class Detection(nn.Module):
    """A single YOLO detection head (one FPN scale)."""

    def __init__(self, in_channels, num_classes, *, reg_max=16, use_group=True):
        super().__init__()
        groups = 4 if use_group else 1
        anchor_channels = 4 * reg_max

        first_neck, in_channels = in_channels
        anchor_neck = max(round_up(first_neck // 4, groups), anchor_channels, reg_max)
        class_neck = max(first_neck, min(num_classes * 2, 128))

        self.anchor_conv = nn.Sequential(
            Conv(in_channels, anchor_neck, 3),
            Conv(anchor_neck, anchor_neck, 3, groups=groups),
            nn.Conv2d(anchor_neck, anchor_channels, 1, groups=groups),
        )
        self.class_conv = nn.Sequential(
            Conv(in_channels, class_neck, 3),
            Conv(class_neck, class_neck, 3),
            nn.Conv2d(class_neck, num_classes, 1)
        )
        self.anc2vec = Anchor2Vec(reg_max=reg_max)
        self.anchor_conv[-1].bias.data.fill_(1.0)
        self.class_conv[-1].bias.data.fill_(-10)

    def forward(self, x):
        anchor_x = self.anchor_conv(x)
        class_x = self.class_conv(x)
        anchor_x, vector_x = self.anc2vec(anchor_x)
        return class_x, anchor_x, vector_x


class MultiheadDetection(nn.Module):
    """Detection over the three FPN scales (P3, P4, P5)."""

    def __init__(self, in_channels, num_classes, **head_kwargs):
        super().__init__()
        self.heads = nn.ModuleList(
            [Detection((in_channels[0], in_channel), num_classes, **head_kwargs) for in_channel in in_channels]
        )

    def forward(self, x_list):
        return [head(x) for x, head in zip(x_list, self.heads)]


# ----------------------------- full model ----------------------------- #
class YOLOv9C(nn.Module):
    """YOLOv9-C inference path. Layer indices match the original so the pretrained
    checkpoint loads directly; the forward wiring is written out explicitly."""

    def __init__(self, num_classes=80, reg_max=16):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.model = nn.ModuleList([
            Conv(3, 64, 3, stride=2),                                           # 0
            Conv(64, 128, 3, stride=2),                                         # 1
            RepNCSPELAN(128, 256, 128),                                         # 2
            ADown(256, 256),                                                    # 3
            RepNCSPELAN(256, 512, 256),                                         # 4  -> B3
            ADown(512, 512),                                                    # 5
            RepNCSPELAN(512, 512, 512),                                         # 6  -> B4
            ADown(512, 512),                                                    # 7
            RepNCSPELAN(512, 512, 512),                                         # 8  -> B5
            SPPELAN(512, 512),                                                  # 9  -> N3
            UpSample(scale_factor=2, mode="nearest"),                           # 10
            Concat(),                                                           # 11 (N3up, B4)
            RepNCSPELAN(1024, 512, 512),                                        # 12 -> N4
            UpSample(scale_factor=2, mode="nearest"),                           # 13
            Concat(),                                                           # 14 (N4up, B3)
            RepNCSPELAN(1024, 256, 256),                                        # 15 -> P3
            ADown(256, 256),                                                    # 16
            Concat(),                                                           # 17 (P3down, N4)
            RepNCSPELAN(768, 512, 512),                                         # 18 -> P4
            ADown(512, 512),                                                    # 19
            Concat(),                                                           # 20 (P4down, N3)
            RepNCSPELAN(1024, 512, 512),                                        # 21 -> P5
            MultiheadDetection([256, 512, 512], num_classes, reg_max=reg_max),  # 22 -> Main
        ])

    def forward(self, x):
        m = self.model
        x = m[0](x)
        x = m[1](x)
        x = m[2](x)
        x = m[3](x)
        b3 = m[4](x)
        x = m[5](b3)
        b4 = m[6](x)
        x = m[7](b4)
        b5 = m[8](x)

        n3 = m[9](b5)
        x = m[11]([m[10](n3), b4])
        n4 = m[12](x)
        x = m[14]([m[13](n4), b3])

        p3 = m[15](x)
        x = m[17]([m[16](p3), n4])
        p4 = m[18](x)
        x = m[20]([m[19](p4), n3])
        p5 = m[21](x)

        return m[22]([p3, p4, p5])
