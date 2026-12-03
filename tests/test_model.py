import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.abspath("."))

from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D


def test_model_forward_backward_ct():
    """Verify SemiResidualUNet3D forward/backward pass, parameter count (~4.02M), and output heads."""
    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=1,
        num_seg_classes=2,
        base_channels=24,
        dropout=0.1,
    )
    model = SemiResidualUNet3D(config)
    total_params = model.num_parameters(trainable_only=False)
    assert 4_000_000 <= total_params <= 4_050_000, f"Unexpected parameter count: {total_params}"

    x = torch.randn(1, 1, 32, 32, 32)
    output = model(x, return_features=True)

    assert output.seg_logits.shape == (1, 2, 32, 32, 32)
    assert output.edge_logits.shape == (1, 1, 32, 32, 32)
    assert output.aux_seg_logits.shape == (1, 2, 32, 32, 32)
    assert output.latent_feat.shape == (1, 192, 4, 4, 4)

    loss = (
        output.seg_logits.mean()
        + 0.4 * output.aux_seg_logits.mean()
        + 0.2 * output.edge_logits.mean()
    )
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_model_multichannel_mri():
    """Verify SemiResidualUNet3D handles 4-channel MRI inputs and 4 segmentation classes."""
    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=4,
        num_seg_classes=4,
        base_channels=12,
        dropout=0.0,
    )
    model = SemiResidualUNet3D(config)
    x = torch.randn(1, 4, 16, 16, 16)
    output = model.predict(x)

    assert output.seg_logits.shape == (1, 4, 16, 16, 16)
    assert output.edge_logits.shape == (1, 1, 16, 16, 16)
    assert output.aux_seg_logits.shape == (1, 4, 16, 16, 16)
    assert output.latent_feat is None


def test_model_checkpoint_save_and_load():
    """Verify BaseModel save_checkpoint / load_checkpoint round-trip."""
    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=1,
        num_seg_classes=2,
        base_channels=8,
        dropout=0.0,
    )
    model_a = SemiResidualUNet3D(config)
    model_b = SemiResidualUNet3D(config)
    x = torch.randn(1, 1, 16, 16, 16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = os.path.join(tmp_dir, "model_ckpt.pt")
        model_a.save_checkpoint(ckpt_path, epoch=5, metrics={"dsc": 0.85})
        ckpt = model_b.load_checkpoint(ckpt_path, map_location="cpu")

    assert ckpt["epoch"] == 5
    out_a = model_a.predict(x).seg_logits
    out_b = model_b.predict(x).seg_logits
    assert torch.allclose(out_a, out_b, atol=1e-6)
