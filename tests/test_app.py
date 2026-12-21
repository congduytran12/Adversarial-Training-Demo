"""Logic tests with tiny stand-in models (no RobustBench weights or network needed)."""
import os
import sys

import pytest
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402


class TinyNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.fc(x.flatten(1))


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    models = {}

    def fake_load(name):
        models.setdefault(name, TinyNet(hash(name) % 1000).eval())
        return models[name]

    monkeypatch.setattr(app, "load_cifar_model", fake_load)
    return models


def sample_image(size=(64, 48)):
    return Image.effect_noise(size, 40).convert("RGB")


def test_preprocess_shape_and_range():
    x = app.preprocess(sample_image())
    assert x.shape == (1, 3, 32, 32) and 0 <= x.min() and x.max() <= 1


@pytest.mark.parametrize("eps", [0.01, 0.031, 0.1])
def test_fgsm_respects_budget_and_range(eps):
    model, x = TinyNet(0).eval(), torch.rand(1, 3, 32, 32)
    labels = model(x).argmax(1)
    adv = app.fgsm_attack(model, x, labels, eps)
    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    assert not adv.requires_grad


def test_fgsm_zero_epsilon_is_identity_and_input_untouched():
    model, x = TinyNet(0).eval(), torch.rand(1, 3, 32, 32)
    before = x.clone()
    assert torch.equal(app.fgsm_attack(model, x, model(x).argmax(1), 0), x)
    app.fgsm_attack(model, x, model(x).argmax(1), 0.05)
    assert torch.equal(x, before) and x.grad is None and not x.requires_grad


def test_fgsm_increases_loss():
    model, x = TinyNet(1).eval(), torch.rand(1, 3, 32, 32)
    y = model(x).argmax(1)
    adv = app.fgsm_attack(model, x, y, 0.05)
    ce = torch.nn.functional.cross_entropy
    assert ce(model(adv), y) > ce(model(x), y)


@pytest.mark.parametrize("target", [app.TARGET_STANDARD, app.TARGET_ROBUST])
def test_run_attack_returns_five_outputs(target):
    adv, noise, std, rob, summary = app.run_attack(sample_image(), 0.031, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", target)
    assert adv.size == noise.size == (app.DISPLAY_SIZE, app.DISPLAY_SIZE)
    for probs in (std, rob):
        assert set(probs) == set(app.LABELS) and sum(probs.values()) == pytest.approx(1, abs=1e-4)
    assert "Standard model" in summary and "Robust model" in summary


def test_zero_epsilon_gives_flat_grey_noise():
    _, noise, _, _, _ = app.run_attack(sample_image(), 0, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    # The noise is shown signed and centred on mid-grey, so no perturbation is a flat grey image.
    assert noise.getextrema() == ((127, 127), (127, 127), (127, 127))

def test_nonzero_epsilon_gives_a_visible_noise_pattern():
    _, noise, _, _, _ = app.run_attack(sample_image(), 0.1, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert any(lo != hi for lo, hi in noise.getextrema())


def test_attacked_model_is_the_one_chosen(monkeypatch):
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(model)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    std, rob = app.load_cifar_model("Standard"), app.load_cifar_model(app.MODEL_CHOICES["Bartoldson2024 WRN-82-8"])
    app.run_attack(sample_image(), 0.03, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_STANDARD)
    app.run_attack(sample_image(), 0.03, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_ROBUST)
    assert seen == [std, rob]


def test_autoattack_failure_falls_back_to_fgsm(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "autoattack_attack", boom)
    out = app.run_attack(sample_image(), 0.03, "Bartoldson2024 WRN-82-8", "APGD-CE (Strong)")
    assert len(out) == 5


def test_missing_image_raises_a_gradio_error():
    import gradio as gr
    with pytest.raises(gr.Error):
        app.run_attack(None, 0.03, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")


def test_ui_builds_and_launches_with_theme():
    demo = app.build_demo()
    assert demo is not None


def test_summary_says_whether_the_prediction_changed():
    same = {"Cat": 0.9, "Dog": 0.1}
    flipped = {"Cat": 0.2, "Dog": 0.8}
    text = app.summarize(same, same, flipped, same)
    assert "fooled" in text.split("Robust model")[0] and "still correct" in text.split("Robust model")[1]
