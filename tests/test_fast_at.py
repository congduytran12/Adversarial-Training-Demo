"""The network, the training attack and the weights file of fast adversarial training (fast_at.py)."""
import contextlib
import hashlib
import http.server
import io
import os
import sys
import threading
import types
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fast_at  # noqa: E402


class TinyNet(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.fc(x.flatten(1))


class Brightness(nn.Module):
    """No weights at all: class 0 when the mean pixel is above 0.5, class 1 when it is below. Its behaviour under attack can
    be worked out by hand: the attack has to lower the mean pixel, and it can lower it by at most eps."""

    def forward(self, x):
        s = (x.mean(dim=(1, 2, 3)) - 0.5) * 5
        return torch.stack([s, -s], dim=1)


def small_model(width=4):
    torch.manual_seed(0)
    return fast_at.preact_resnet18(width=width).eval()


# ---------------------------------------------------------------------------------------------- the network


def test_preact_resnet18_has_the_usual_size_and_output_shape():
    model = fast_at.preact_resnet18().eval()
    assert 11_000_000 < sum(p.numel() for p in model.parameters()) < 11_300_000  # PreAct ResNet-18 has about 11.2 million
    with torch.no_grad():
        assert model(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_the_network_normalises_its_own_input_and_keeps_that_in_the_weights():
    model = small_model()
    assert "mean" in model.state_dict() and "std" in model.state_dict()
    assert model.mean.shape == (1, 3, 1, 1) and torch.allclose(model.mean.flatten(), torch.tensor(fast_at.CIFAR_MEAN))
    x = torch.rand(3, 3, 32, 32)
    with torch.no_grad():
        # a network that gets x in [0, 1] and one that is given the normalised image directly must agree
        raw = model(x)
        model.mean.zero_()
        model.std.fill_(1)
        assert torch.allclose(raw, model((x - torch.tensor(fast_at.CIFAR_MEAN).view(1, 3, 1, 1))
                                         / torch.tensor(fast_at.CIFAR_STD).view(1, 3, 1, 1)), atol=1e-5)


# ---------------------------------------------------------------------------------------------- attacks


@pytest.mark.parametrize("steps,alpha", [(1, 10 / 255), (3, 2 / 255), (10, 2 / 255)])
def test_perturb_stays_inside_the_ball_and_the_image_range(steps, alpha):
    torch.manual_seed(0)
    model, x = TinyNet(), torch.rand(8, 3, 32, 32)
    y = model(x).argmax(1)
    eps = 8 / 255
    adv = fast_at.perturb(model, x, y, eps, alpha, steps)
    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    assert not adv.requires_grad and x.grad is None and all(p.grad is None for p in model.parameters())


def test_perturb_starts_from_a_random_point_and_zero_steps_is_just_that_point():
    model, x = TinyNet(), torch.rand(4, 3, 32, 32).mul(0.5).add(0.25)
    y = model(x).argmax(1)
    first = fast_at.perturb(model, x, y, 8 / 255, 10 / 255, 0)
    second = fast_at.perturb(model, x, y, 8 / 255, 10 / 255, 0)
    assert not torch.equal(first, second)  # a fresh random start each time
    assert (first - x).abs().max() <= 8 / 255 + 1e-6 and (first - x).abs().max() > 1 / 255


def test_one_attack_step_raises_the_loss_on_average():
    torch.manual_seed(2)
    model, x = TinyNet(3), torch.rand(64, 3, 32, 32)
    y = model(x).argmax(1)
    ce = nn.functional.cross_entropy
    start = fast_at.perturb(model, x, y, 8 / 255, 10 / 255, 0)
    torch.manual_seed(2)
    attacked = fast_at.perturb(model, x, y, 8 / 255, 10 / 255, 1)
    with torch.no_grad():
        assert ce(model(attacked), y) > ce(model(start), y)


@pytest.mark.parametrize("restarts,batch_size", [(1, 500), (3, 500), (2, 3)])
def test_pgd_check_keeps_exactly_the_images_that_an_attack_of_that_size_cannot_flip(restarts, batch_size):
    # mean pixels 0.9, 0.8, 0.55 and 0.6 all read "bright" (class 0). An attack of size 0.2 lowers the mean by 0.2 at most
    # (and after 10 steps of 0.05 it surely has): 0.7 and 0.6 are still bright, 0.35 and 0.4 are not. So the answer does
    # not depend on the random start, on the number of restarts or on how the images are split into batches.
    x = torch.stack([torch.full((3, 32, 32), v) for v in (0.9, 0.8, 0.55, 0.6)])
    y = torch.zeros(4, dtype=torch.long)
    model = Brightness().eval()
    assert fast_at.correct_clean(model, x, y, batch_size=batch_size).all()
    robust = fast_at.correct_under_pgd(model, x, y, 0.2, 0.05, 10, restarts=restarts, batch_size=batch_size)
    assert robust.tolist() == [True, True, False, False]
    # with no attack at all every image is still correct, and a size that cannot reach 0.5 changes nothing either
    assert fast_at.correct_under_pgd(model, x, y, 0.0, 0.05, 10).all()
    assert fast_at.correct_under_pgd(model, x, y, 0.04, 0.01, 10).tolist() == [True, True, True, True]


def test_more_restarts_cannot_find_more_correct_images():
    torch.manual_seed(6)
    model, x = TinyNet(7), torch.rand(60, 3, 32, 32)
    y = model(x).argmax(1)
    torch.manual_seed(1)
    one = fast_at.correct_under_pgd(model, x, y, 0.05, 0.02, 5, restarts=1)
    torch.manual_seed(1)
    three = fast_at.correct_under_pgd(model, x, y, 0.05, 0.02, 5, restarts=3)
    assert (three & ~one).sum() == 0  # the first restart is the same, the others can only knock more images down


def test_mixed_precision_does_nothing_on_a_cpu_and_the_step_is_still_taken():
    amp = fast_at.Amp("cpu", enabled=True)
    assert not amp.enabled and amp.scaler is None
    layer = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    before = layer.weight.detach().clone()
    with amp.autocast():
        loss = layer(torch.ones(1, 2)).sum()
    assert amp.scale(loss) is loss
    amp.backward_and_step(loss, optimizer)
    assert not torch.equal(before, layer.weight)


class ScaledAmp:
    """Stands in for mixed precision on a GPU, which a CPU run cannot have: the loss is multiplied by `factor` before the
    gradient is taken (a float16 gradient of a scaled loss can overflow, which `nan` and `inf` imitate)."""
    enabled = True

    def __init__(self, factor):
        self.factor = factor

    def autocast(self):
        return contextlib.nullcontext()

    def scale(self, loss):
        return loss * self.factor


class CountingNet(TinyNet):
    forwards = 0

    def forward(self, x):
        CountingNet.forwards += 1
        return super().forward(x)


def test_a_gradient_that_overflows_with_mixed_precision_is_taken_again_not_dropped():
    model, x = TinyNet(3).eval(), torch.rand(8, 3, 32, 32)
    y = model(x).argmax(1)
    torch.manual_seed(9)
    plain = fast_at.perturb(model, x, y, 8 / 255, 2 / 255, 5)
    torch.manual_seed(9)
    overflowed = fast_at.perturb(model, x, y, 8 / 255, 2 / 255, 5, ScaledAmp(float("nan")))
    assert torch.equal(plain, overflowed)  # every step was still taken, in full precision
    assert (plain - x).abs().max() > 4 / 255  # and the attack did move the images


def test_a_gradient_that_does_not_overflow_is_used_as_it_is():
    model, x = CountingNet(3).eval(), torch.rand(8, 3, 32, 32)
    y = model(x).argmax(1)
    CountingNet.forwards = 0
    torch.manual_seed(9)
    scaled = fast_at.perturb(model, x, y, 8 / 255, 2 / 255, 5, ScaledAmp(1024.0))
    assert CountingNet.forwards == 5  # one forward pass per step: no second gradient was taken
    torch.manual_seed(9)
    assert torch.equal(scaled, fast_at.perturb(model, x, y, 8 / 255, 2 / 255, 5))  # a scale does not change the sign


# ---------------------------------------------------------------------------------------------- weights file


def test_a_saved_checkpoint_loads_back_to_the_same_network(tmp_path):
    model = small_model()
    path = tmp_path / "w.pt"
    fast_at.save_checkpoint(model, str(path), {"epoch": 7, "note": "x"})
    loaded = fast_at.load_checkpoint(str(path))
    x = torch.rand(3, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert not loaded.training and loaded.width == 4
    assert torch.load(path, weights_only=True)["meta"] == {"epoch": 7, "note": "x"}
    assert os.listdir(tmp_path) == ["w.pt"]  # no temporary file is left behind


def test_saving_creates_the_folder_and_replaces_an_old_file(tmp_path):
    path = tmp_path / "models" / "w.pt"
    fast_at.save_checkpoint(small_model(), str(path))
    first = path.read_bytes()
    torch.manual_seed(5)
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(path))
    assert path.read_bytes() != first and os.listdir(path.parent) == ["w.pt"]


def test_the_own_models_in_a_folder_are_found_by_their_file_names(tmp_path):
    assert fast_at.own_models_in(str(tmp_path)) == {}
    (tmp_path / "pgd_preact_resnet18.pt").write_bytes(b"x")
    (tmp_path / "unrelated.pt").write_bytes(b"x")
    assert fast_at.own_models_in(str(tmp_path)) == {"Own PGD-AT PreActResNet-18": str(tmp_path / "pgd_preact_resnet18.pt")}
    (tmp_path / fast_at.WEIGHTS_FILE).write_bytes(b"x")
    assert list(fast_at.own_models_in(str(tmp_path))) == [fast_at.DISPLAY_NAME, "Own PGD-AT PreActResNet-18"]


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path):
    other = tmp_path / "other.pt"
    torch.save({"hello": 1}, other)
    with pytest.raises(ValueError, match="not a checkpoint"):
        fast_at.load_checkpoint(str(other))


def test_loading_does_not_run_code_stored_in_the_file(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo should-not-run > " + str(tmp_path / "ran"),))

    path = tmp_path / "evil.pt"
    torch.save({"format": fast_at.CHECKPOINT_FORMAT, "state_dict": {}, "width": 4, "x": Evil()}, path)
    with pytest.raises(Exception):
        fast_at.load_checkpoint(str(path))
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize("width", [0, -4, fast_at.MAX_WIDTH + 1, 10 ** 9, True, 4.0, "4", None])
def test_a_checkpoint_with_an_unusable_width_is_refused_before_the_network_is_built(tmp_path, monkeypatch, width):
    path = tmp_path / "w.pt"
    torch.save({"format": fast_at.CHECKPOINT_FORMAT, "state_dict": {}, "width": width}, path)
    monkeypatch.setattr(fast_at, "preact_resnet18", lambda **kwargs: pytest.fail("the network must not be built"))
    with pytest.raises(ValueError, match="width"):
        fast_at.load_checkpoint(str(path))


def test_the_narrowest_network_is_still_a_valid_checkpoint(tmp_path):
    path = tmp_path / "w.pt"
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=1), str(path))
    assert fast_at.load_checkpoint(str(path)).width == 1


def test_the_hash_of_a_file_is_checked_in_any_case(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"weights" * 100_000)  # more than one chunk of 1 MB is read
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert fast_at.sha256_of(str(path)) == digest
    fast_at.check_sha256(str(path), digest.upper())
    fast_at.check_sha256(str(path), f"  {digest}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        fast_at.check_sha256(str(path), "0" * 64)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def fake_download(monkeypatch, payload):
    monkeypatch.setattr(fast_at, "open_https", lambda url, timeout=None: FakeResponse(payload))


def checkpoint_bytes(tmp_path):
    """The bytes of a real checkpoint (the file itself is removed again)."""
    path = tmp_path / "source.pt"
    fast_at.save_checkpoint(small_model(), str(path))
    payload = path.read_bytes()
    path.unlink()
    return payload


def not_a_checkpoint_bytes():
    buffer = io.BytesIO()
    torch.save({"hello": 1}, buffer)
    return buffer.getvalue()


def test_download_writes_the_file_and_checks_the_hash(tmp_path, monkeypatch):
    payload = b"weights" * 1000
    fake_download(monkeypatch, payload)
    path = tmp_path / "m" / "w.pt"
    fast_at.download_weights("https://example.org/w.pt", str(path), hashlib.sha256(payload).hexdigest().upper())
    assert path.read_bytes() == payload and os.listdir(path.parent) == ["w.pt"]


def test_download_with_a_wrong_hash_leaves_nothing(tmp_path, monkeypatch):
    fake_download(monkeypatch, b"abc")
    path = tmp_path / "w.pt"
    with pytest.raises(ValueError, match="SHA-256"):
        fast_at.download_weights("https://example.org/w.pt", str(path), "0" * 64)
    assert os.listdir(tmp_path) == []


def test_download_refuses_plain_http_and_huge_files(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="https"):
        fast_at.download_weights("http://example.org/w.pt", str(tmp_path / "w.pt"))
    with pytest.raises(ValueError, match="https"):
        fast_at.download_weights("file:///etc/passwd", str(tmp_path / "w.pt"))
    fake_download(monkeypatch, b"x" * 5000)
    with pytest.raises(ValueError, match="larger"):
        fast_at.download_weights("https://example.org/w.pt", str(tmp_path / "w.pt"), max_bytes=1000)
    assert os.listdir(tmp_path) == []


def test_a_download_is_put_in_place_only_after_the_check_function_accepted_it(tmp_path, monkeypatch):
    payload = checkpoint_bytes(tmp_path)
    fake_download(monkeypatch, payload)
    path = tmp_path / "m" / "w.pt"
    seen = []

    def check(tmp):
        seen.append((os.path.exists(path), os.path.exists(tmp)))  # the finished download is there, its place is empty
        fast_at.load_checkpoint(tmp)

    fast_at.download_weights("https://example.org/w.pt", str(path), validate=check)
    assert seen == [(False, True)] and path.read_bytes() == payload and os.listdir(path.parent) == ["w.pt"]


def test_a_download_that_is_not_a_checkpoint_leaves_nothing_and_keeps_the_old_file(tmp_path, monkeypatch):
    fake_download(monkeypatch, not_a_checkpoint_bytes())
    path = tmp_path / "w.pt"
    with pytest.raises(ValueError, match="not a checkpoint"):
        fast_at.download_weights("https://example.org/w.pt", str(path), validate=fast_at.load_checkpoint)
    assert os.listdir(tmp_path) == []  # nothing that would stop the next try from downloading again
    path.write_bytes(b"old")
    with pytest.raises(ValueError, match="not a checkpoint"):
        fast_at.download_weights("https://example.org/w.pt", str(path), validate=fast_at.load_checkpoint)
    assert path.read_bytes() == b"old" and os.listdir(tmp_path) == ["w.pt"]


class Trickle:
    """A host that never stops sending, one byte per read."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, size=-1):
        return b"x"


def test_a_download_that_trickles_in_is_stopped_at_the_deadline(tmp_path, monkeypatch):
    ticks = []

    def clock():  # every look at the clock is one more second
        ticks.append(None)
        return float(len(ticks))

    monkeypatch.setattr(fast_at, "time", types.SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(fast_at, "open_https", lambda url, timeout=None: Trickle())
    with pytest.raises(TimeoutError, match="longer than 5 seconds"):
        fast_at.download_weights("https://example.org/w.pt", str(tmp_path / "w.pt"), deadline=5, max_bytes=10 ** 9)
    assert os.listdir(tmp_path) == [] and 5 <= len(ticks) <= 8  # it stopped soon after the fifth second, not much later


def test_a_download_within_the_deadline_is_not_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(fast_at, "time", types.SimpleNamespace(monotonic=lambda: 100.0))  # time stands still
    fake_download(monkeypatch, b"abc" * 1000)
    fast_at.download_weights("https://example.org/w.pt", str(tmp_path / "w.pt"), deadline=1)
    assert (tmp_path / "w.pt").read_bytes() == b"abc" * 1000


def test_the_timeouts_reach_the_connection(tmp_path, monkeypatch):
    seen = []

    def fake_open(url, timeout=None):
        seen.append((url, timeout))
        return FakeResponse(b"abc")

    monkeypatch.setattr(fast_at, "open_https", fake_open)
    fast_at.download_weights("https://example.org/w.pt", str(tmp_path / "w.pt"), timeout=7)
    assert seen == [("https://example.org/w.pt", 7)]


def test_a_redirect_is_followed_only_to_an_https_address():
    handler = fast_at._HttpsOnlyRedirects()
    request = urllib.request.Request("https://example.org/w.pt")
    followed = handler.redirect_request(request, io.BytesIO(), 302, "Found", {}, "https://cdn.example.org/w.pt")
    assert followed.full_url == "https://cdn.example.org/w.pt"
    for address in ("http://cdn.example.org/w.pt", "ftp://cdn.example.org/w.pt", "file:///etc/passwd"):
        with pytest.raises(urllib.error.HTTPError, match="https"):
            handler.redirect_request(request, io.BytesIO(), 302, "Found", {}, address)


def test_open_https_goes_through_that_redirect_rule(monkeypatch):
    seen = {}

    class Opener:
        def open(self, url, timeout=None):
            seen["open"] = (url, timeout)
            return "response"

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return Opener()

    monkeypatch.setattr(fast_at.urllib.request, "build_opener", build_opener)
    assert fast_at.open_https("https://example.org/w.pt", 7) == "response"
    assert seen == {"handlers": (fast_at._HttpsOnlyRedirects,), "open": ("https://example.org/w.pt", 7)}


def test_a_real_redirect_to_plain_http_is_stopped_by_the_opener():
    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/never-fetched")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # the same handler open_https uses, on a local address (open_https itself needs https, which a test server has not)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), fast_at._HttpsOnlyRedirects)
        with pytest.raises(urllib.error.HTTPError, match="https"):
            opener.open(f"http://127.0.0.1:{server.server_port}/", timeout=5)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
