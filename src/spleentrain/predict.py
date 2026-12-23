import torch

from spleenseg.sliding import predict_volume_2d, predict_volume_3d

from .models import divisor


def torch_predict_fn(model, device, amp=True):
    model = model.to(device).eval()
    use_amp = amp and device.type == "cuda"

    @torch.no_grad()
    def predict(batch):
        tensor = torch.from_numpy(batch).to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(tensor)
        return logits.float().cpu().numpy()

    return predict


def volume_predictor(spec, model, device, batch_size=None, overlap=0.5, amp=True):
    fn = torch_predict_fn(model, device, amp)
    if spec["dim"] == 3:
        roi = tuple(spec["roi"])
        return lambda volume: predict_volume_3d(volume, fn, roi, overlap, batch_size or 2)
    multiple = divisor(spec["channels"])
    return lambda volume: predict_volume_2d(volume, fn, batch_size or 16, multiple)
