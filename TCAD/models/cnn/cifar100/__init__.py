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

import os

import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from .wideresnet import wideresnet16


def get_cifar100_model(mode_name, pretrained=True):
    if mode_name == 'wideresnet16':
        model = wideresnet16(pretrained)
    else:
        print("unrecognized network")
        exit(0)

    return model


def prepare_cifar100_data(batch_size, workers):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([x/255.0 for x in [125.3, 123.0, 113.9]], [x/255.0 for x in [63.0, 62.1, 66.7]]),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([x/255.0 for x in [125.3, 123.0, 113.9]], [x/255.0 for x in [63.0, 62.1, 66.7]]),
    ])

    trainset = datasets.CIFAR100(root=os.path.join(os.environ['TORCH_HOME'], "cifar100"), train=True, download=True, transform=transform_train)
    valset = datasets.CIFAR100(root=os.path.join(os.environ['TORCH_HOME'], "cifar100"), train=False, download=True, transform=transform_val)

    return trainset, valset
