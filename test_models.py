import pytest
import torch

from models import MODEL_NAMES, build_model, freeze_backbone


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape(name):
    """Every model maps a 224x224 RGB batch to 4 class logits (no weight download needed)."""
    model = build_model(name, num_classes=4, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


@pytest.mark.parametrize("name", ["custom_cnn", "resnet50"])
def test_freeze_backbone_leaves_only_head_trainable(name):
    model = build_model(name, num_classes=4, pretrained=False)
    freeze_backbone(model)
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    for p in model.parameters():
        assert p.requires_grad == (id(p) in head_ids)
