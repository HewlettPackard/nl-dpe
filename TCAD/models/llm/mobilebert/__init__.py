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

import evaluate
import torch
from datasets import load_dataset

import transformers
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    default_data_collator,
)

from .mobilebert import MobileBertForQuestionAnswering


transformers.logging.set_verbosity_error()


def _install_observe_only_calibration(model):
    '''
        MobileBERT-specific PTQ stabilizer (opt-in, scoped to this model's own quantizers).

        Default PTQ calibration quantizes each layer's activation and feeds the quantized
        value forward while collecting running min/max. MobileBERT uses `no_norm` (an
        element-wise affine, NOT a normalization) instead of LayerNorm, so across its 24
        residual layers the per-tensor 8-bit quantization error has nothing to renormalize
        it and compounds: the cumulative-max ranges of the deep layers blow up by ~1e6
        (e.g. a true FP range of ~17 calibrates to ~19,000,000), the 8-bit scale becomes
        enormous, deep activations collapse to a constant and F1 drops to ~0.

        Fix: turn on the quantizers' built-in `observe_only` calibration mode (see
        AsymmetricStatMovingQuantizer). It still updates each quantizer's running min/max but
        passes the un-quantized (FP) activation forward during calibration, breaking the
        feedback loop; evaluation is unchanged. The quantizers are created later by
        convert_model (called from main.py), so we set the flag lazily on the first forward
        via a pre-hook, and only on the quantizer instances that belong to THIS model -- every
        other model keeps the default observe_only=False and is completely unaffected.
    '''
    from models.utils.quant import AsymmetricStatMovingQuantizer

    def enable_observe_only(module, args):
        if getattr(module, "_observe_only_set", False):
            return
        found = False
        for m in module.modules():
            if isinstance(m, AsymmetricStatMovingQuantizer):
                m.observe_only = True
                found = True
        if found:                      # quantizers exist only after convert_model; latch once present
            module._observe_only_set = True

    model.register_forward_pre_hook(enable_observe_only)
    return model


def preprocess_training_examples(examples, tokenizer, max_length, stride):

    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    offset_mapping = inputs.pop("offset_mapping")
    sample_map = inputs.pop("overflow_to_sample_mapping")
    answers = examples["answers"]
    start_positions = []
    end_positions = []

    for i, offset in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        start_char = answer["answer_start"][0]
        end_char = answer["answer_start"][0] + len(answer["text"][0])
        sequence_ids = inputs.sequence_ids(i)

        # Find the start and end of the context
        idx = 0
        while sequence_ids[idx] != 1:
            idx += 1
        context_start = idx
        while sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1

        # If the answer is not fully inside the context, label is (0, 0)
        if offset[context_start][0] > start_char or offset[context_end][1] < end_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            # Otherwise it's the start and end token positions
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)

            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)

    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs


def preprocess_validation_examples(examples, tokenizer, max_length, stride):

    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_map = inputs.pop("overflow_to_sample_mapping")
    example_ids = []

    for i in range(len(inputs["input_ids"])):
        sample_idx = sample_map[i]
        example_ids.append(examples["id"][sample_idx])

        sequence_ids = inputs.sequence_ids(i)
        offset = inputs["offset_mapping"][i]
        inputs["offset_mapping"][i] = [
            o if sequence_ids[k] == 1 else None for k, o in enumerate(offset)
        ]

    inputs["example_id"] = example_ids
    return inputs


def get_mobilebert_model_for_squad(model_type):
    task_to_weights = {
        "mobilebert": ["weights/squad_mobilebert/fp_checkpoint.th", "csarron/mobilebert-uncased-squad-v1"],
    }

    config = AutoConfig.from_pretrained(task_to_weights[model_type][1])
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(task_to_weights[model_type][1])
    pretrained_model = AutoModelForQuestionAnswering.from_pretrained(task_to_weights[model_type][1])
    pretrained_model.load_state_dict(torch.load(task_to_weights[model_type][0]), strict=True)
    model = MobileBertForQuestionAnswering(config=config)
    model.load_state_dict(pretrained_model.state_dict(), strict=True)
    # MobileBERT's no_norm architecture makes per-tensor PTQ calibration unstable; calibrate
    # in observe-only mode so the deep-layer activation ranges do not explode (see above).
    _install_observe_only_calibration(model)

    raw_datasets = load_dataset('squad')

    train_dataset = raw_datasets["train"].map(
        preprocess_training_examples,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "max_length": 384, "stride": 128}
    )
    train_dataset.set_format("torch")

    validation_dataset = raw_datasets["validation"].map(
        preprocess_validation_examples,
        batched=True,
        remove_columns=raw_datasets["validation"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "max_length": 384, "stride": 128}
    )
    eval_dataset = validation_dataset.remove_columns(["example_id", "offset_mapping"])
    eval_dataset.set_format("torch")

    metric = evaluate.load('squad')

    return model, raw_datasets, validation_dataset, train_dataset, eval_dataset, tokenizer, default_data_collator, metric
