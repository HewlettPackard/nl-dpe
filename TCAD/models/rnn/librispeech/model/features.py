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
from typing import Tuple
import librosa

import torch
import torch.nn as nn


class FilterbankFeatures(nn.Module):
    def __init__(
        self,
        sample_rate=16000,
        window_size=0.02,
        window_stride=0.01,
        window="hann",
        n_fft=512,
        nfilt=80,
        dither=1e-5,
        frame_splicing=3,
    ):
        super().__init__()

        torch_windows = {
            "hann": torch.hann_window,
            "hamming": torch.hamming_window,
            "blackman": torch.blackman_window,
            "bartlett": torch.bartlett_window,
            "none": None,
        }

        self.win_length = int(sample_rate * window_size)
        self.hop_length = int(sample_rate * window_stride)
        self.n_fft = n_fft or 2 ** math.ceil(math.log2(self.win_length))
        self.dither = dither
        self.frame_splicing = frame_splicing

        highfreq = sample_rate / 2
        window_fn = torch_windows.get(window, None)
        window_tensor = (
            window_fn(self.win_length, periodic=False) if window_fn else None
        )
        filterbanks = torch.tensor(
            librosa.filters.mel(
                sr=sample_rate,
                n_fft=self.n_fft,
                n_mels=nfilt,
                fmin=0,
                fmax=highfreq,
            ),
            dtype=torch.float,
        ).unsqueeze(0)
        self.register_buffer("fb", filterbanks)
        self.register_buffer("window", window_tensor)

    def get_seq_len(self, seq_len):
        seq_len = (seq_len + self.hop_length - 1) // self.hop_length
        seq_len = (seq_len + self.frame_splicing - 1) // self.frame_splicing
        return seq_len

    def forward(self, inp: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            x, seq_len = inp

        dtype = x.dtype
        seq_len = self.get_seq_len(seq_len)

        # preemphasis
        x = torch.cat(
            (x[:, 0].unsqueeze(1), x[:, 1:] - 0.97 * x[:, :-1]), dim=1
        )

        # stft
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            center=True,
            window=self.window.to(dtype=torch.float),
            return_complex=True,
        )
        x = torch.view_as_real(x)

        # power spectrum
        x = x.pow(2).sum(-1)

        # deterministic dithering
        if self.dither > 0:
            x = x + self.dither ** 2

        # mel filterbank energies
        x = torch.matmul(self.fb.to(x.dtype), x)

        # log features
        x = torch.log(x + 1e-20)

        # frame splicing
        if self.frame_splicing > 1:
            seq = [x]
            for n in range(1, self.frame_splicing):
                tmp = torch.zeros_like(x)
                tmp[:, :, :-n] = x[:, :, n:]
                seq.append(tmp)
            x = torch.cat(seq, dim=1)[:, :, :: self.frame_splicing]

        # per-feature normalization
        constant = 1e-5
        x_mean = torch.zeros(
            (seq_len.shape[0], x.shape[1]), dtype=x.dtype, device=x.device
        )
        x_std = torch.zeros(
            (seq_len.shape[0], x.shape[1]), dtype=x.dtype, device=x.device
        )
        for i in range(x.shape[0]):
            x_mean[i, :] = x[i, :, : seq_len[i]].mean(dim=1)
            x_std[i, :] = x[i, :, : seq_len[i]].std(dim=1)
            x_std += constant
        x = (x - x_mean.unsqueeze(2)) / x_std.unsqueeze(2)

        x = x[:, :, : seq_len.max()]

        return x.to(dtype)

    @classmethod
    def from_config(cls, cfg):
        return cls(
            sample_rate=cfg["sample_rate"],
            window_size=cfg["window_size"],
            window_stride=cfg["window_stride"],
            n_fft=cfg["n_fft"],
            nfilt=cfg["features"],
            window=cfg["window"],
            dither=cfg["dither"],
            frame_splicing=cfg.get("frame_splicing", 1),
        )
