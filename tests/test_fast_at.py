"""The network, the training attack and the weights file of fast adversarial training (fast_at.py)."""
import hashlib
import io
import os
import sys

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


def test_pgd_check_finds_fewer_correct_images_than_the_clean_one():
    torch.manual_seed(4)
    model, x = TinyNet(5), torch.rand(40, 3, 32, 32)
    y = model(x).argmax(1)
    clean = fast_at.correct_clean(model, x, y, batch_size=16)
    robust = fast_at.correct_under_pgd(model, x, y, 0.2, 0.05, 10, restarts=2, batch_size=16)
    assert clean.all() and robust.shape == (40,) and robust.float().mean() < 0.5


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


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def fake_download(monkeypatch, payload):
    monkeypatch.setattr(fast_at.urllib.request, "urlopen", lambda url, timeout=None: FakeResponse(payload))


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
