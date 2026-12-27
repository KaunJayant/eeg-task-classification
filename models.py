import torch.nn as nn

CNN_INPUT_CHANNELS = 1
N_FEATURES = 96
N_CLASSES = 3
DROPOUT_CNN = 0.3
DROPOUT_DNN = 0.2
FC1_UNITS = 128
FC2_UNITS = 64
DNN_HIDDEN_LAYERS = [12, 24, 12, 24, 12]


class EEG_CNN(nn.Module):
    """
    CNN architecture from the paper:
    5 conv layers -> 2 FC layers -> 3-class output.

    Note on adaptation for PSD input:
    The paper's CNN was designed for SSFI arrays. With our (1, 8, 12) PSD
    input, only the first 2 MaxPool(2x2) operations are feasible
    (8->4->2 and 12->6->3). Conv3-5 apply convolutions without further pooling
    to avoid zero-sized feature maps. An AdaptiveAvgPool2d(1,1) is used
    before the FC layers.
    """

    def __init__(self):
        super().__init__()

        # CNV1: 32 filters, 3x3, padding=1
        # Input: (1, 8, 12) -> after pool: (32, 4, 6)
        self.conv1 = nn.Sequential(
            nn.Conv2d(CNN_INPUT_CHANNELS, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Dropout2d(DROPOUT_CNN),
        )

        # CNV2: 16 filters
        # Input: (32, 4, 6) -> after pool: (16, 2, 3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(16),
            nn.Dropout2d(DROPOUT_CNN),
        )

        # CNV3: 16 filters (no pool -- spatial dims already 2x3)
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout2d(DROPOUT_CNN),
        )

        # CNV4: 16 filters (no pool)
        self.conv4 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout2d(DROPOUT_CNN),
        )

        # CNV5: 16 filters (no pool per paper -- only first 4 have it)
        self.conv5 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout2d(DROPOUT_CNN),
        )

        # Adaptive pooling to collapse spatial dims -> (16, 1, 1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(16, FC1_UNITS),
            nn.ReLU(),
            nn.Dropout(DROPOUT_CNN),
            nn.Linear(FC1_UNITS, FC2_UNITS),
            nn.ReLU(),
            nn.Dropout(DROPOUT_CNN),
            nn.Linear(FC2_UNITS, N_CLASSES),
        )

    def forward(self, x):
        # x shape: (batch, 1, 8, 12)
        x = self.conv1(x)          # -> (batch, 32, 4, 6)
        x = self.conv2(x)          # -> (batch, 16, 2, 3)
        x = self.conv3(x)          # -> (batch, 16, 2, 3)
        x = self.conv4(x)          # -> (batch, 16, 2, 3)
        x = self.conv5(x)          # -> (batch, 16, 2, 3)
        x = self.adaptive_pool(x)  # -> (batch, 16, 1, 1)
        x = x.view(x.size(0), -1)  # -> (batch, 16)
        x = self.fc(x)
        return x


class EEG_DNN(nn.Module):
    """
    DNN architecture from the paper:
    5 hidden layers (12-24-12-24-12) -> 3-class output.
    """

    def __init__(self):
        super().__init__()

        layers = []
        in_dim = N_FEATURES  # 96

        for hidden_dim in DNN_HIDDEN_LAYERS:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            in_dim = hidden_dim

        layers.append(nn.Dropout(DROPOUT_DNN))
        layers.append(nn.Linear(in_dim, N_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x shape: (batch, 96)
        return self.network(x)
