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
from typing import Optional, Tuple

import torch

from .rnn import rnn, StackTime


class RNNT(torch.nn.Module):
    def __init__(self, rnnt, num_classes, feature_config):
        super().__init__()
        in_features = feature_config["features"] * feature_config.get("frame_splicing", 1)

        self.encoder = Encoder(
            in_features,
            rnnt["encoder_n_hidden"],
            rnnt["encoder_pre_rnn_layers"],
            rnnt["encoder_post_rnn_layers"],
            rnnt["forget_gate_bias"],
            rnnt["encoder_stack_time_factor"],
            rnnt["dropout"],
        )

        self.prediction = Prediction(
            num_classes,
            rnnt["pred_n_hidden"],
            rnnt["pred_rnn_layers"],
            rnnt["forget_gate_bias"],
            rnnt["dropout"],
        )

        self.joint = Joint(
            num_classes,
            rnnt["pred_n_hidden"],
            rnnt["encoder_n_hidden"],
            rnnt["joint_n_hidden"],
            rnnt["dropout"],
        )


class Encoder(torch.nn.Module):
    def __init__(
        self,
        in_features,
        encoder_n_hidden,
        encoder_pre_rnn_layers,
        encoder_post_rnn_layers,
        forget_gate_bias,
        encoder_stack_time_factor,
        dropout,
    ):
        super().__init__()

        self.pre_rnn = rnn(
            input_size=in_features,
            hidden_size=encoder_n_hidden,
            num_layers=encoder_pre_rnn_layers,
            forget_gate_bias=forget_gate_bias,
            dropout=dropout,
        )
        self.stack_time = StackTime(factor=encoder_stack_time_factor)
        self.post_rnn = rnn(
            input_size=encoder_stack_time_factor * encoder_n_hidden,
            hidden_size=encoder_n_hidden,
            num_layers=encoder_post_rnn_layers,
            forget_gate_bias=forget_gate_bias,
            dropout=dropout,
        )

    def forward(
        self, x_padded: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_padded, _ = self.pre_rnn(x_padded, None)
        x_padded, x_lens = self.stack_time(x_padded, x_lens)
        x_padded, _ = self.post_rnn(x_padded, None)
        x_padded = x_padded.transpose(0, 1)
        return x_padded, x_lens


class Prediction(torch.nn.Module):
    def __init__(self, vocab_size, n_hidden, pred_rnn_layers, forget_gate_bias, dropout):
        super().__init__()
        self.dev = (
            torch.device("cuda:0")
            if torch.cuda.is_available()
            and os.environ.get("USE_GPU", "").lower() not in ["no", "false"]
            else torch.device("cpu")
        )

        self.embed = torch.nn.Embedding(vocab_size - 1, n_hidden)
        self.n_hidden = n_hidden
        self.dec_rnn = rnn(
            input_size=n_hidden,
            hidden_size=n_hidden,
            num_layers=pred_rnn_layers,
            forget_gate_bias=forget_gate_bias,
            dropout=dropout,
        )

    def forward(
        self,
        y: Optional[torch.Tensor],
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if y is None:
            assert state is None
            B = 1
            y = torch.zeros((B, 1, self.n_hidden), dtype=torch.float32).to(self.dev)
        else:
            y = self.embed(y.to(self.dev))

        y = y.transpose(0, 1).to(self.dev)
        g, hid = self.dec_rnn(y, state)
        g = g.transpose(0, 1)
        return g, hid


class Joint(torch.nn.Module):
    def __init__(self, vocab_size, pred_n_hidden, enc_n_hidden, joint_n_hidden, dropout):
        super().__init__()
        self.dev = (
            torch.device("cuda:0")
            if torch.cuda.is_available()
            and os.environ.get("USE_GPU", "").lower() not in ["no", "false"]
            else torch.device("cpu")
        )

        layers = [
            torch.nn.Linear(pred_n_hidden + enc_n_hidden, joint_n_hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Linear(joint_n_hidden, vocab_size),
        ]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, f: torch.Tensor, g: torch.Tensor):
        B, T, H = f.shape
        B, U_, H2 = g.shape

        f = f.unsqueeze(dim=2).to(self.dev)
        f = f.expand((B, T, U_, H))

        g = g.unsqueeze(dim=1).to(self.dev)
        g = g.expand((B, T, U_, H2))

        inp = torch.cat([f, g], dim=3)
        res = self.net(inp)
        return res
