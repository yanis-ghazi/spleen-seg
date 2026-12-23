from monai.networks.layers import Norm
from monai.networks.nets import UNet

DEFAULTS = {
    2: {"channels": (32, 64, 128, 256, 512), "roi": (192, 192)},
    3: {"channels": (16, 32, 64, 128, 256), "roi": (96, 96, 96)},
}


def build_unet(dim, channels, num_res_units=2, dropout=0.0):
    return UNet(
        spatial_dims=dim,
        in_channels=1,
        out_channels=2,
        channels=tuple(channels),
        strides=(2,) * (len(channels) - 1),
        num_res_units=num_res_units,
        norm=Norm.INSTANCE,
        dropout=dropout,
    )


def divisor(channels):
    return 2 ** (len(channels) - 1)


def model_from_checkpoint(checkpoint):
    spec = checkpoint["model"]
    model = build_unet(spec["dim"], spec["channels"], spec["num_res_units"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
