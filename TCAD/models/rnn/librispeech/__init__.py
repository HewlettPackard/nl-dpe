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
import json
import numpy as np
from tqdm import tqdm

import torch
import torchaudio
from torch.utils.data import DataLoader
from torcheval.metrics import WordErrorRate

from .model.model_separable_rnnt import RNNT
from .model.preprocessing import AudioPreprocessing

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = [" ","a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z","'"]
NUM_CLASSES = 29
MAX_SYMBOLS_PER_STEP = 30


def prepare_librispeech_model_rnnt(pretrained=True):
    with open(os.path.join(os.path.dirname(__file__), "config", "featurizer_config.json"), "rb") as f:
        featurizer_config = json.loads(f.read())
    with open(os.path.join(os.path.dirname(__file__), "config", "rnnt_config.json"), "rb") as f:
        rnnt_config = json.loads(f.read())

    model = RNNT(
        feature_config=featurizer_config,
        rnnt=rnnt_config,
        num_classes=NUM_CLASSES,
    )
    if pretrained:
        model.load_state_dict(torch.load("weights/librispeech_rnnt/fp_checkpoint.th", weights_only=False))
    model = model.eval().to(DEVICE)
    audio_preprocessor = AudioPreprocessing(**featurizer_config).eval()

    folder_path = f"{os.environ['TORCH_HOME']}/librispeech"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    dataset = torchaudio.datasets.LIBRISPEECH(folder_path, url="dev-clean", download=True)
    return model, audio_preprocessor, None, dataset


def rnnt_ordering_forward(model, audio_preprocessor, dataset):
    '''
        RNN-T has no single forward(): evaluation drives encoder, prediction and joint
        separately (see evaluate_rnnt). convert_model needs the execution order of the
        convertible layers (which all live in `joint`), so this reproduces that same
        three-stage path on the first dataset sample, letting the hook-based collector
        in convert_model record the order while keeping fully-qualified layer names.
    '''
    device = next(model.parameters()).device
    waveform = dataset[0][0].squeeze()
    waveform_np = np.expand_dims(waveform.numpy(), 0)
    waveform_length = np.expand_dims(np.array(waveform.shape[0], dtype=np.int64), 0)
    feature, feature_length = audio_preprocessor(
        (torch.tensor(waveform_np), torch.tensor(waveform_length))
    )
    feature = feature.permute(2, 0, 1).to(device)
    logits, _ = model.encoder(feature, feature_length)
    f = logits[0:1, 0:1, :].to(device)          # one (batch, time) frame for joint
    g, _ = model.prediction(None, None)
    model.joint(f, g)


def evaluate_rnnt(model, audio_preprocessor, dataloader):
    model.eval()
    blank_id = NUM_CLASSES - 1
    metric = WordErrorRate()

    for sample in tqdm(dataloader):
        waveform, sample_rate, transcript = sample[0], sample[1].item(), sample[2][0]
        waveform = waveform.squeeze()
        waveform_length = np.array(waveform.shape[0], dtype=np.int64)
        waveform = np.expand_dims(waveform, 0)
        waveform_length = np.expand_dims(waveform_length, 0)

        if waveform.shape[1] / sample_rate < 15:
            feature, feature_length = audio_preprocessor(
                (torch.tensor(waveform), torch.tensor(waveform_length))
            )
            assert feature.ndim == 3
            assert feature_length.ndim == 1

            feature = feature.permute(2, 0, 1).to(DEVICE)
            logits, logits_lens = model.encoder(feature, feature_length)

            output = []
            for batch_idx in range(logits.size(0)):
                inseq = logits[batch_idx, :, :].unsqueeze(1).to(DEVICE)
                logitlen = logits_lens[batch_idx]
                hidden = None
                sentence = []

                for time_idx in range(int(logitlen.item())):
                    f = inseq[time_idx, :, :].unsqueeze(0).to(DEVICE)
                    not_blank = True
                    symbols_added = 0

                    while not_blank and symbols_added < MAX_SYMBOLS_PER_STEP:
                        last_symbol = -1 if len(sentence) == 0 else sentence[-1]
                        if last_symbol == -1:
                            g, hidden_prime = model.prediction(None, hidden)
                        else:
                            last_symbol = torch.tensor(
                                [[last_symbol]], dtype=torch.int64
                            )
                            g, hidden_prime = model.prediction(last_symbol, hidden)

                        logp = model.joint(f, g)[:, 0, 0, :][0, :]
                        _, k = logp.max(0)
                        k = k.item()

                        if k == blank_id:
                            not_blank = False
                        else:
                            sentence.append(k)
                            hidden = hidden_prime

                        symbols_added += 1

                output.append(sentence)

            decoded_transcript = "".join([LABELS[i] for i in output[0]]).lower()
            target_transcript = transcript.lower()
            metric.update(decoded_transcript, target_transcript)

    wer = metric.compute().item() * 100
    print(f"Word error rate: {wer:.4f}%")
    return wer
