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

"""Minimal bbox-only COCO evaluator for RetinaNet."""
import copy
import io
from contextlib import redirect_stdout

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm


def convert_to_xywh(boxes):
    xmin, ymin, xmax, ymax = boxes.unbind(1)
    return torch.stack((xmin, ymin, xmax - xmin, ymax - ymin), dim=1)


def _evaluate_imgs(coco_eval):
    # torchvision's fast path: run COCOeval.evaluate() and keep evalImgs as an array.
    with redirect_stdout(io.StringIO()):
        coco_eval.evaluate()
    return np.asarray(coco_eval.evalImgs).reshape(
        -1, len(coco_eval.params.areaRng), len(coco_eval.params.imgIds)
    )


class CocoEvaluator:
    """Bbox-only, single-process subset of torchvision's CocoEvaluator."""

    def __init__(self, coco_gt):
        self.coco_gt = copy.deepcopy(coco_gt)
        self.coco_eval = {"bbox": COCOeval(self.coco_gt, iouType="bbox")}
        self.img_ids = []
        self.eval_imgs = []

    def update(self, predictions):
        img_ids = list(np.unique(list(predictions.keys())))
        self.img_ids.extend(img_ids)

        results = self.prepare_for_coco_detection(predictions)
        with redirect_stdout(io.StringIO()):
            coco_dt = COCO.loadRes(self.coco_gt, results) if results else COCO()

        coco_eval = self.coco_eval["bbox"]
        coco_eval.cocoDt = coco_dt
        coco_eval.params.imgIds = list(img_ids)
        self.eval_imgs.append(_evaluate_imgs(coco_eval))

    def accumulate_eval_imgs(self):
        eval_imgs = np.concatenate(self.eval_imgs, 2)
        img_ids = np.array(self.img_ids)
        img_ids, idx = np.unique(img_ids, return_index=True)
        eval_imgs = eval_imgs[..., idx]

        coco_eval = self.coco_eval["bbox"]
        coco_eval.evalImgs = list(eval_imgs.flatten())
        coco_eval.params.imgIds = list(img_ids)
        coco_eval._paramsEval = copy.deepcopy(coco_eval.params)

    def accumulate(self):
        self.coco_eval["bbox"].accumulate()

    def summarize(self):
        print("IoU metric: bbox")
        self.coco_eval["bbox"].summarize()

    def prepare_for_coco_detection(self, predictions):
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue
            boxes = convert_to_xywh(prediction["boxes"]).tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()
            coco_results.extend(
                [
                    {"image_id": original_id, "category_id": labels[k], "bbox": box, "score": scores[k]}
                    for k, box in enumerate(boxes)
                ]
            )
        return coco_results


@torch.inference_mode()
def evaluate(model, data_loader, device):
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cpu_device = torch.device("cpu")
    model.eval()

    coco_evaluator = CocoEvaluator(data_loader.dataset.coco)
    for images, targets in tqdm(data_loader, desc="Evaluating RetinaNet"):
        images = list(img.to(device) for img in images)
        outputs = model(images)
        outputs = [{k: v.to(cpu_device) for k, v in t.items()} for t in outputs]
        res = {target["image_id"]: output for target, output in zip(targets, outputs)}
        coco_evaluator.update(res)

    coco_evaluator.accumulate_eval_imgs()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()
    torch.set_num_threads(n_threads)
    return coco_evaluator
