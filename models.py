"""Four models: Custom CNN (from scratch), EfficientNet-B0, ResNet50, Swin-T (pretrained via timm)."""
import timm
import torch.nn as nn

TIMM_NAMES = {
    "efficientnet_b0": "efficientnet_b0",
    "resnet50": "resnet50",
    "swin_t": "swin_tiny_patch4_window7_224",
}
MODEL_NAMES = ["custom_cnn", *TIMM_NAMES.keys()]


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """4 x (Conv-BN-ReLU x2 + MaxPool) -> GAP -> Dropout -> FC(256) -> Dropout -> FC(num_classes).
    GAP (instead of flatten) keeps the parameter count low and makes Grad-CAM straightforward."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    def get_classifier(self):  # same API as timm models (used by freeze_backbone)
        return self.classifier


def build_model(name: str, num_classes: int = 4, pretrained: bool = True, drop_rate: float = 0.3):
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name not in TIMM_NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes,
                             drop_rate=drop_rate)


def freeze_backbone(model):
    """Stage 1 of transfer learning: train only the classification head."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def unfreeze_all(model):
    """Stage 2: fine-tune the whole network with a small learning rate."""
    for p in model.parameters():
        p.requires_grad = True


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
