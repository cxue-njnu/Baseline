# -*- coding: utf-8 -*-
"""network_cnn.py — PyTorch port of the seizure-prediction-CNN-master 3D-CNN.

Faithful port of models/cnn.py (ConvNN, Truong et al. style 3D-CNN) adapted to run
under the V2.2 protocol on the read-only STFT store (53,18,70) = (time, channel, freq).

Original Keras architecture (cnn.py):
    Input  (None, 1, C, T, F)            # channels_first: (batch, 1, channels, time, freq)
    BatchNorm(axis=2)
    Conv3D(16, kernel=(C,5,5), stride=(1,2,2), valid)
    ReLU -> MaxPool3D((1,2,2), same)
    Reshape(16, ts, fs)
    BatchNorm -> Conv2D(32,(3,3)) -> ReLU -> MaxPool2D(2,2)
    BatchNorm -> Conv2D(64,(3,3)) -> ReLU -> MaxPool2D(2,2)
    Flatten -> Dropout(0.5) -> Dense(128, sigmoid) -> Dropout(0.5)
    Dense(nb_classes) -> softmax( / temp )
    Adam(lr=5e-4), categorical_crossentropy

V2.2 mapping
    The V2.2 STFT store is (N,53,18,70) = (sample, time, channel, freq). Each sample is
    permuted to the CNN (C,T,F) layout -> (1,C,T,F) with channels_first semantics so the
    3D conv operates on (channel, time, freq) exactly as the author's spectrogram tensor.

    BatchNorm is represented idiomatically in PyTorch (BatchNorm3d/BatchNorm2d on the conv
    channels); this is the documented adaptation (see docs/ORIGINAL_VS_ADAPTED_DIFF.md).
    The final layer returns raw 2-class logits (pre-softmax) so evaluation uses the same
    sigmoid-probability semantics as the V2.2 baseline (softmax[:,1] == sigmoid on logit diff).
"""
import torch
import torch.nn as nn


def _pool_out_dim(w, k):
    # MaxPool with kernel k, stride k, padding 0 -> floor(w/k)
    return w // k


def _conv2d_valid_out(w, k, s=1):
    return (w - k) // s + 1


class SeizureCNN(nn.Module):
    def __init__(self, n_channels=18, n_time=53, n_freq=70,
                 temperature=1.0, drop_rate=0.5, nb_classes=2):
        super(SeizureCNN, self).__init__()
        self.temperature = temperature
        self.nb_classes = nb_classes

        # ---- stage 1: 3D conv over (channel, time, freq) ----
        self.bn0 = nn.BatchNorm3d(1)
        # author kernel spans all channels (C), then 5x5 over (time,freq), stride (1,2,2) valid
        self.conv1 = nn.Conv3d(1, 16, kernel_size=(n_channels, 5, 5),
                               stride=(1, 2, 2), padding=0, bias=True)
        self.relu1 = nn.ReLU(inplace=True)
        # author MaxPool3D(pool=(1,2,2), padding='same'); with even/integer we use no pad + floor
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=0)

        # spatial size after 3D stage
        t1 = _conv2d_valid_out(n_time, 5, 2)
        f1 = _conv2d_valid_out(n_freq, 5, 2)
        tp = _pool_out_dim(t1, 2)
        fp = _pool_out_dim(f1, 2)

        # ---- stage 2: 2D conv on (time, freq) ----
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=0, bias=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0, bias=True)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # spatial size after 2D stage (starting from tp x fp, channel 16)
        c = 16
        t = tp
        f = fp
        # conv2 valid k3
        t = _conv2d_valid_out(t, 3, 1); f = _conv2d_valid_out(f, 3, 1)
        c = 32
        t = _pool_out_dim(t, 2); f = _pool_out_dim(f, 2)
        # conv3 valid k3
        t = _conv2d_valid_out(t, 3, 1); f = _conv2d_valid_out(f, 3, 1)
        c = 64
        t = _pool_out_dim(t, 2); f = _pool_out_dim(f, 2)
        _flatten = c * t * f

        # ---- MLP head ----
        self.drop1 = nn.Dropout(p=drop_rate)
        self.dense1 = nn.Linear(_flatten, 128)
        self.drop2 = nn.Dropout(p=drop_rate)
        self.dense2 = nn.Linear(128, nb_classes)

        self.init_weights()
        self._flat_expected = _flatten

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight, gain=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, 1, C, T, F)  (channels_first, as in the author's spectrogram tensor)
        x = self.bn0(x)
        x = self.relu1(self.conv1(x))          # (B,16,1,tp,fp)
        x = self.pool1(x)                      # (B,16,1,tp,fp)
        x = x.squeeze(2)                       # collapse the "all channels covered" axis

        x = self.bn1(x)
        x = self.relu2(self.conv2(x))
        x = self.pool2(x)

        x = self.bn2(x)
        x = self.relu3(self.conv3(x))
        x = self.pool3(x)

        x = x.reshape(x.size(0), -1)           # flatten
        x = self.drop1(x)
        x = torch.sigmoid(self.dense1(x))
        x = self.drop2(x)
        x = self.dense2(x)                     # (B,2) logits
        if self.temperature != 1.0:
            x = x / self.temperature
        return x


def build_seizure_cnn(n_channels=18, n_time=53, n_freq=70,
                      temperature=1.0, drop_rate=0.5, nb_classes=2):
    return SeizureCNN(n_channels=n_channels, n_time=n_time, n_freq=n_freq,
                      temperature=temperature, drop_rate=drop_rate, nb_classes=nb_classes)
