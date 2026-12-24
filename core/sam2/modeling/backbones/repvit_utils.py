from .repvit import RepVit
from timm.models._features import FeatureListNet
from timm.models._builder import resolve_pretrained_cfg, load_pretrained, pretrained_cfg_for_features

def build_repvit_with_cfg(
    variant: str,
    pretrained: bool = True,
    features_only: bool = False,
    out_indices=(0, 1, 2, 3),
    pretrained_cfg_overlay=None,
    **kwargs,
):
    pretrained_cfg = resolve_pretrained_cfg(variant, pretrained_cfg_overlay=pretrained_cfg_overlay)
    pretrained_cfg = pretrained_cfg.to_dict()

    if variant.startswith("repvit_m1"):
        embed_dim = (48, 96, 192, 384)
        depth = (2, 2, 14, 2)
    else:
        raise NotImplementedError(f"Unknown RepVit variant: {variant}")

    model = RepVit(
        embed_dim=embed_dim,
        depth=depth,
        in_chans=pretrained_cfg.get("input_size", (3,))[0],
        num_classes=pretrained_cfg.get("num_classes", 1000),
        **kwargs,
    )
    model.pretrained_cfg = pretrained_cfg
    model.default_cfg = pretrained_cfg

    if pretrained:
        load_pretrained(
            model,
            pretrained_cfg=pretrained_cfg,
            num_classes=pretrained_cfg.get("num_classes", 1000),
            in_chans=pretrained_cfg.get("input_size", (3,))[0],
            strict=False,
        )

    if features_only:
        model = FeatureListNet(model, out_indices=out_indices, flatten_sequential=True)
        model.pretrained_cfg = pretrained_cfg_for_features(pretrained_cfg)
        model.default_cfg = model.pretrained_cfg

    return model

# 사용 예시
if __name__ == "__main__":
    model = build_repvit_with_cfg(
        "repvit_m1.dist_in1k",
        pretrained=True,
        features_only=True,
        out_indices=(0, 1, 2, 3),
    )