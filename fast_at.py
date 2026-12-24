"""Fast adversarial training for CIFAR-10 (Wong, Rice and Kolter, 2020: "Fast is better than free").

What the demo, the evaluation script and the training script share: the network (a PreAct ResNet-18), the attack that
trains it (FGSM from a random start, which is PGD with one step), the PGD check that watches it, and reading and
writing its weights. The training loop is in train_fast_at.py.

Images are tensors in [0, 1]; the network normalises them itself, like the RobustBench models do.
"""
import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

# The models that train_fast_at.py makes: training method -> (name in the demo and in the tables, file inside MODEL_DIR)
OWN_MODELS = {
    "fgsm-rs": ("Own FGSM-RS PreActResNet-18", "fgsm_rs_preact_resnet18.pt"),
    "pgd": ("Own PGD-AT PreActResNet-18", "pgd_preact_resnet18.pt"),
}
DISPLAY_NAME, WEIGHTS_FILE = OWN_MODELS["fgsm-rs"]  # the main one: the only one that OWN_MODEL_URL can fetch
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2471, 0.2435, 0.2616)
CHECKPOINT_FORMAT = 1
MAX_WIDTH = 256  # the widest network that train_fast_at.py --width and load_checkpoint accept (64 is PreAct ResNet-18)


class PreActBlock(nn.Module):
    """Pre-activation residual block (He et al., 2016): BN and ReLU come before each convolution."""

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActResNet(nn.Module):
    def __init__(self, blocks=(2, 2, 2, 2), num_classes=10, width=64):
        super().__init__()
        self.width = width
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        layers, in_planes = [], width
        for stage, count in enumerate(blocks):
            planes = width * 2 ** stage
            for i in range(count):
                layers.append(PreActBlock(in_planes, planes, 2 if (stage > 0 and i == 0) else 1))
                in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(in_planes)
        self.linear = nn.Linear(in_planes, num_classes)

    def forward(self, x):
        out = self.conv1((x - self.mean) / self.std)
        out = F.relu(self.bn(self.layers(out)))
        return self.linear(F.adaptive_avg_pool2d(out, 1).flatten(1))


def preact_resnet18(width=64, num_classes=10):
    return PreActResNet((2, 2, 2, 2), num_classes, width)


# ---------------------------------------------------------------------------------------------------- attacks


class Amp:
    """Mixed precision on a GPU: float16 forward passes and a loss scaler for the backward pass. On a CPU it does nothing."""

    def __init__(self, device, enabled=True):
        self.device_type = torch.device(device).type
        self.enabled = bool(enabled) and self.device_type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.enabled else None

    def autocast(self):
        return torch.autocast(self.device_type, dtype=torch.float16, enabled=self.enabled)

    def scale(self, loss):
        return self.scaler.scale(loss) if self.scaler else loss

    def backward_and_step(self, loss, optimizer):
        if self.scaler:
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            optimizer.step()


def perturb(model, x, y, eps, alpha, steps, amp=None):
    """Adversarial copy of x: start at a random point of the Linf ball of radius eps, then take `steps` signed-gradient
    steps of size alpha, staying inside the ball and inside [0, 1].

    steps=1 with alpha = 1.25 * eps is FGSM with a random start (the fast training attack); steps=10 with
    alpha = eps / 4 is the usual PGD check. The model is used in whatever mode it is in.

    With mixed precision the loss is scaled so that small float16 gradients do not vanish; if that makes the gradient
    overflow, the step's gradient is taken again in full precision, so no pixel silently gets no step (a nan turned into
    0 would make the attack weaker than it is meant to be).
    """
    amp = amp or Amp("cpu", False)
    delta = torch.empty_like(x).uniform_(-eps, eps)
    delta = (x + delta).clamp(0, 1) - x
    for _ in range(steps):
        delta.requires_grad_(True)
        with amp.autocast():
            loss = F.cross_entropy(model(x + delta), y)
        grad, = torch.autograd.grad(amp.scale(loss), delta)
        if amp.enabled and not torch.isfinite(grad).all():
            grad, = torch.autograd.grad(F.cross_entropy(model(x + delta), y), delta)
        delta = (delta.detach() + alpha * torch.nan_to_num(grad).sign()).clamp(-eps, eps)
        delta = (x + delta).clamp(0, 1) - x
    return (x + delta).detach()


@torch.no_grad()
def correct_clean(model, x, y, amp=None, batch_size=500):
    amp = amp or Amp("cpu", False)
    parts = []
    for i in range(0, len(x), batch_size):
        with amp.autocast():
            parts.append(model(x[i:i + batch_size]).argmax(1) == y[i:i + batch_size])
    return torch.cat(parts)


def correct_under_pgd(model, x, y, eps, alpha, steps, restarts=1, amp=None, batch_size=500):
    """Boolean mask: is the image still classified correctly after PGD, in every one of the restarts?"""
    amp = amp or Amp("cpu", False)
    parts = []
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        ok = torch.ones(len(xb), dtype=torch.bool, device=x.device)
        for _ in range(restarts):
            adv = perturb(model, xb, yb, eps, alpha, steps, amp)
            with torch.no_grad(), amp.autocast():
                ok &= model(adv).argmax(1) == yb
        parts.append(ok)
    return torch.cat(parts)


# ---------------------------------------------------------------------------------------------------- weights


def save_checkpoint(model, path, meta=None):
    """Write the weights, and a few plain numbers and words about how they were made, to `path` in one atomic step."""
    data = {"format": CHECKPOINT_FORMAT, "arch": "PreActResNet18", "width": int(model.width),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": dict(meta or {})}
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    os.close(handle)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_checkpoint(path, device="cpu"):
    """The network that save_checkpoint wrote, in eval mode. Only tensors and plain values are read from the file."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != CHECKPOINT_FORMAT or "state_dict" not in data:
        raise ValueError(f"{path} is not a checkpoint written by train_fast_at.py")
    width = data.get("width")
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= MAX_WIDTH:
        # checked before the network is built: the memory it needs grows with the square of the width
        raise ValueError(f"{path}: the width of the network must be a whole number from 1 to {MAX_WIDTH}, not {width!r}")
    model = preact_resnet18(width=width)
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval()


def own_models_in(folder):
    """{name: path} of the models from train_fast_at.py whose weights file is in `folder`."""
    found = {}
    for name, file_name in OWN_MODELS.values():
        path = os.path.join(folder, file_name)
        if os.path.exists(path):
            found[name] = path
    return found


def sha256_of(path):
    """The SHA-256 of a file, as lower-case hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sha256(path, expected):
    """Raise ValueError unless the file at `path` has the SHA-256 `expected` (hex, any case)."""
    if sha256_of(path) != expected.strip().lower():
        raise ValueError(f"{path} does not match the expected SHA-256")


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but only to https addresses: the check of the first address would not cover a plain-http one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise urllib.error.HTTPError(req.full_url, code, "redirected to an address that does not start with https://",
                                         headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(url, timeout):
    """The open response for an https address; a redirect has to lead to an https address as well."""
    return urllib.request.build_opener(_HttpsOnlyRedirects).open(url, timeout=timeout)


def download_weights(url, path, sha256=None, max_bytes=300 * 2 ** 20, timeout=60, deadline=600, validate=None):
    """Fetch the weights from an https address into `path`. Nothing is left behind if the download or a check fails.

    timeout: seconds that one read may wait for data. deadline: seconds the whole download may take (so a host that
    sends a trickle of data cannot hold the caller for ever; it is checked after every read, so the download stops at most
    `timeout` seconds after it). validate: a function that gets the path of the finished download and raises if the file
    is no good (a hash that does not match, or not a checkpoint); the file is put at `path` only after it has passed."""
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError("the address of the weights must start with https://")
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    digest, size, started = hashlib.sha256(), 0, time.monotonic()
    try:
        with os.fdopen(handle, "wb") as out, open_https(url, timeout) as response:
            while True:
                if time.monotonic() - started > deadline:
                    raise TimeoutError(f"the download took longer than {deadline:g} seconds")
                chunk = response.read1(1 << 16)  # one read of the socket at most, so that the deadline is checked often
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"the file is larger than {max_bytes // 2 ** 20} MB")
                digest.update(chunk)
                out.write(chunk)
        if sha256 and digest.hexdigest() != sha256.strip().lower():
            raise ValueError("the downloaded file does not match the expected SHA-256")
        if validate is not None:
            validate(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
