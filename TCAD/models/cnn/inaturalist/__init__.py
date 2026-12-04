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

from .wideresnet import wide_resnet50_2


def get_inaturalist_model(mode_name, pretrained=True):
    if mode_name == 'wideresnet50':
        model = wide_resnet50_2(pretrained)
    else:
        print("unrecognized network")
        exit(0)

    return model


def prepare_inaturalist_data(batch_size, workers):
    transform_train = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    transform_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    trainset = datasets.INaturalist(root=os.path.join(os.environ['TORCH_HOME'], "inaturalist"), version='2021_train', target_type='full', download=True, transform=transform_train)
    valset = datasets.INaturalist(root=os.path.join(os.environ['TORCH_HOME'], "inaturalist"), version='2021_valid', target_type='full', download=True, transform=transform_val)

    return trainset, valset
