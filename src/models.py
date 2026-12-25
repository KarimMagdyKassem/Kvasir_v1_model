"""Model A (EndoVLM image encoder) and Model B (custom CNN)."""
import torch.nn as nn

from .config import NUM_CLASSES, PRETRAINED_DIR


def conv_block(c_in, c_out):
    """Two 3x3 convolutions (each with batch norm + ReLU), then halve the size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Model B. Trained from zero on Kvasir only.

    224x224x3 -> stem 112x112x32 -> 56x56x48 -> 28x28x96 -> 14x14x192 -> 7x7x256
    -> global average pooling (256 numbers) -> dense 128 -> 8 class scores
    """

    def __init__(self, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            conv_block(32, 48),
            conv_block(48, 96),
            conv_block(96, 192),
            conv_block(192, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2), nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def endovlm_encoder(pretrained):
    """Model A: image encoder of EndoVLM (ViT-B/16, DINOv3 design), pretrained on endoscopy images.

    The original file also holds a text encoder and a decoder. We keep only the image
    encoder and save it once as a smaller file. `weights_only=True` refuses to run any
    code that could be hidden in a downloaded file.
    """
    import timm
    import torch
    from timm.models.eva import checkpoint_filter_fn

    net = timm.create_model("vit_base_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES, drop_path_rate=0.2)
    if pretrained:
        small = PRETRAINED_DIR / "endovlm" / "encoder_only.pt"
        if not small.exists():
            full = torch.load(PRETRAINED_DIR / "endovlm" / "endovlm_vitb16.pth", map_location="cpu", weights_only=True, mmap=True)["model"]
            torch.save({k[len("encoder."):]: v.clone() for k, v in full.items() if k.startswith("encoder.")}, small)
        state = checkpoint_filter_fn(torch.load(small, map_location="cpu", weights_only=True), net)
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert set(missing) <= {"head.weight", "head.bias"} and not unexpected, (missing[:5], unexpected[:5])
    return net


def build_model(name, pretrained=True):
    if name == "cnn":
        return CustomCNN()
    if name == "endovlm":
        return endovlm_encoder(pretrained)
    raise ValueError(name)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.parameters() if p.requires_grad)


def summary(model, size=224):
    """Table with the output shape and parameters of each main part."""
    import pandas as pd
    import torch

    if hasattr(model, "features"):          # Model B
        parts = [(f"features.{i}", m) for i, m in enumerate(model.features)] + [("classifier", model.classifier)]
    else:                                   # Model A
        parts = [("patch embedding", model.patch_embed)] + [(f"block {i + 1}", m) for i, m in enumerate(model.blocks)] + [("head", model.head)]
    rows, hooks = [], []
    for name, m in parts:
        def hook(mod, _, out, name=name):
            rows.append([name, type(mod).__name__, tuple(out.shape[1:]), sum(p.numel() for p in mod.parameters())])
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return pd.DataFrame(rows, columns=["part", "type", "output shape", "parameters"])
