"""Export trained ResNet50 checkpoint (best.pt) to a single self-contained ONNX model
that outputs both 4-class logits and exact layer4 Grad-CAM maps for all 4 classes.

For ResNet50 (layer4 -> GlobalAvgPool -> Linear(2048, 4)), the Grad-CAM weight for
channel k and class c is mathematically identical to (1 / HW) * W[c, k], so
ReLU(sum_k W[c, k] * A[k, i, j]) produces bit-for-bit equivalent Grad-CAM maps to
gradcam.py without requiring a backward pass in the browser.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import CLASS_NAMES  # noqa: E402
from gradcam import grad_cam, target_layer  # noqa: E402
from models import build_model  # noqa: E402


class ResNet50WithGradCAM(nn.Module):
    """Wraps timm ResNet50 to emit (logits [B,4], cams [B,4,224,224] in [0,1])."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.resnet = resnet

    def forward(self, x: torch.Tensor):
        # Extract layer4 feature map: (B, 2048, 7, 7)
        feat = self.resnet.forward_features(x)
        pooled = self.resnet.global_pool(feat)
        logits = self.resnet.fc(pooled)

        # Exact ResNet50 Grad-CAM for every class simultaneously via 1x1 conv with fc.weight / 49
        w = (self.resnet.fc.weight / 49.0)[:, :, None, None]  # (4, 2048, 1, 1)
        raw_cam = F.relu(F.conv2d(feat, w))  # (B, 4, 7, 7)
        up = F.interpolate(raw_cam, size=x.shape[-2:], mode="bilinear", align_corners=False)

        flat = up.flatten(2)
        lo = flat.min(dim=2, keepdim=True)[0].unsqueeze(-1)
        hi = flat.max(dim=2, keepdim=True)[0].unsqueeze(-1)
        cams = (up - lo) / (hi - lo + 1e-8)
        return logits, cams


def main() -> None:
    ckpt_path = PROJECT_ROOT / "runs" / "resnet50" / "best.pt"
    out_path = PROJECT_ROOT / "runs" / "resnet50" / "resnet50_gradcam.onnx"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model = build_model("resnet50", num_classes=len(CLASS_NAMES), pretrained=False)
    base_model.load_state_dict(ckpt["state_dict"])
    base_model.eval()

    wrapper = ResNet50WithGradCAM(base_model).eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    # Export using TorchScript legacy exporter (guaranteed single-file, clean opset 17 for ORT Web)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits", "cams"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify ONNX graph & ensure weights are embedded in a single file
    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported single-file ONNX: {out_path} ({size_mb:.2f} MB)")

    # Verify exact numerical parity against PyTorch model + gradcam.py
    torch.manual_seed(123)
    test_x = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    with torch.no_grad():
        pt_logits = base_model(test_x).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_cams = sess.run(None, {"input": test_x.numpy()})

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    print(f"Max logit diff (PyTorch vs ONNX): {max_logit_diff:.2e}")
    assert max_logit_diff < 1e-4, f"Logit mismatch too large: {max_logit_diff}"

    layer = target_layer(base_model, "resnet50")
    for c_idx, c_name in enumerate(CLASS_NAMES):
        pt_cam, _ = grad_cam(base_model, layer, "resnet50", test_x, class_idx=c_idx)
        max_cam_diff = float(np.max(np.abs(pt_cam[0] - ort_cams[0, c_idx])))
        print(f"Max Grad-CAM diff [{c_name}]: {max_cam_diff:.2e}")
        assert max_cam_diff < 5e-4, f"Grad-CAM mismatch for {c_name}: {max_cam_diff}"

    print("SUCCESS: Exact numerical parity verified for logits and all 4 Grad-CAM maps!")


if __name__ == "__main__":
    main()
