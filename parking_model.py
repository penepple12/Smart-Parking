"""Definisi model dan preprocessing, dipakai bersama oleh app.py dan train.py."""

import torch.nn as nn
from torchvision import models, transforms

# Urutan kelas: index 0 = empty, 1 = occupied (sama dengan notebook)
CLASS_NAMES = ["empty", "occupied"]

IMG_SIZE = 64
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Resize yang dipakai saat memotong slot (training) dan di web
RESIZE = transforms.Resize((IMG_SIZE, IMG_SIZE))

# Pipeline lengkap untuk satu potongan slot (PIL Image -> tensor)
TRANSFORM = transforms.Compose([
    RESIZE,
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class CustomCNN(nn.Module):
    """Model baseline (sama dengan notebook cell #4)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_mobilenet(pretrained=False):
    """MobileNetV2 dengan classifier 2 kelas (sama dengan notebook cell #4)."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    return model


MODEL_SPECS = {
    "mobilenet": {"label": "MobileNetV2 (transfer learning)",
                  "file": "best_mobilenet_parking.pth", "build": build_mobilenet},
    "cnn": {"label": "Custom CNN (baseline)",
            "file": "best_custom_cnn.pth", "build": CustomCNN},
}
