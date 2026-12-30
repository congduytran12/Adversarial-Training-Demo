"""Logic tests with tiny stand-in models (no RobustBench weights or network needed)."""
import ast
import inspect
import io
import os
import shutil
import sys
import types

import gradio as gr
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import fast_at  # noqa: E402

REAL_LOAD_CIFAR_MODEL = app.load_cifar_model  # the autouse fixture below replaces it in every test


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


@pytest.mark.parametrize("target", [app.TARGET_EACH, app.TARGET_STANDARD, app.TARGET_ROBUST])
def test_run_attack_returns_eight_outputs(target):
    original, adv, noise, std, rob, summary, own_adv, own_noise = app.run_attack(
        sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", target)
    assert original.size == adv.size == noise.size == (app.DISPLAY_SIZE, app.DISPLAY_SIZE)
    for probs in (std, rob):
        assert set(probs) == set(app.LABELS) and sum(probs.values()) == pytest.approx(1, abs=1e-4)
    assert "Standard model" in summary and "Robust model" in summary
    if target == app.TARGET_EACH:  # the standard model gets its own attacked image and noise
        assert own_adv.size == own_noise.size == (app.DISPLAY_SIZE, app.DISPLAY_SIZE)
    else:
        assert own_adv is None and own_noise is None


def test_zero_epsilon_gives_flat_grey_noise():
    _, _, noise, *_, own_noise = app.run_attack(sample_image(), 0, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    # The noise is shown signed and centred on mid-grey, so no perturbation is a flat grey image.
    assert noise.getextrema() == ((127, 127), (127, 127), (127, 127))
    assert own_noise.getextrema() == ((127, 127), (127, 127), (127, 127))

def test_a_run_with_strength_zero_says_that_no_attack_was_run():
    *_, summary, _, _ = app.run_attack(sample_image(), 0, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert app.NO_ATTACK_NOTE in summary and "computed on" not in summary
    assert summary.count("still correct") == 2  # the attacked image is the original
    *_, summary, _, _ = app.run_attack(sample_image(), 1, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_ROBUST)
    assert "computed on the **robust model**" in summary and app.NO_ATTACK_NOTE not in summary


def test_nonzero_epsilon_gives_a_visible_noise_pattern():
    _, _, noise, *_, own_noise = app.run_attack(sample_image(), 26, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert any(lo != hi for lo, hi in noise.getextrema())
    assert any(lo != hi for lo, hi in own_noise.getextrema())


def test_attacked_model_is_the_one_chosen(monkeypatch):
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(model)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    std, rob = app.load_cifar_model("Standard"), app.load_cifar_model(app.MODEL_CHOICES["Bartoldson2024 WRN-82-8"])
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_STANDARD)
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_ROBUST)
    assert seen == [std, rob]
    seen.clear()
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_EACH)
    assert seen == [std, rob]  # both, each once, the standard model first


def test_autoattack_failure_falls_back_to_fgsm(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    fgsm_calls, warnings = [], []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        fgsm_calls.append((model, eps))
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "autoattack_attack", boom)
    monkeypatch.setattr(app, "fgsm_attack", spy)
    monkeypatch.setattr(gr, "Warning", warnings.append)
    robust = app.load_cifar_model(app.MODEL_CHOICES["Bartoldson2024 WRN-82-8"])
    out = app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "APGD-CE (Strong)", app.TARGET_ROBUST)
    assert len(out) == 8
    assert fgsm_calls == [(robust, pytest.approx(8 / 255))]  # FGSM ran, on the same model and with the same strength
    assert len(warnings) == 1 and "APGD-CE (Strong) failed (boom)" in warnings[0] and "FGSM" in warnings[0]
    # attacking each model on its own, each failure is replaced by FGSM on that model and each says so
    fgsm_calls.clear()
    warnings.clear()
    standard = app.load_cifar_model("Standard")
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "APGD-CE (Strong)")
    assert fgsm_calls == [(standard, pytest.approx(8 / 255)), (robust, pytest.approx(8 / 255))]
    assert len(warnings) == 2 and all("APGD-CE (Strong) failed (boom)" in w for w in warnings)


def test_missing_image_raises_a_gradio_error():
    with pytest.raises(gr.Error):
        app.run_attack(None, 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")


def test_ui_builds_and_launches_with_theme():
    demo = app.build_demo()
    assert demo is not None


def test_summary_says_whether_the_prediction_changed():
    same = {"Cat": 0.9, "Dog": 0.1}
    flipped = {"Cat": 0.2, "Dog": 0.8}
    text = app.summarize(same, same, flipped, same)
    assert "fooled" in text.split("Robust model")[0] and "still correct" in text.split("Robust model")[1]


def test_curve_rows_cover_every_model_and_strength_and_start_at_the_clean_answer():
    clean = app.preprocess(sample_image())
    models = {"A": TinyNet(1).eval(), "B": TinyNet(2).eval()}
    table = app.curve_rows(models, clean, epsilons_255=(0, 5, 15))
    assert len(table) == 6
    assert set(table["Model"]) == {"A", "B"}
    assert table["Epsilon"].tolist() == [0, 5, 15, 0, 5, 15]  # whole 1/255 steps, as on the slider, not fractions
    assert table["Probability"].between(0, 1).all()
    for name, model in models.items():
        first = table[(table["Model"] == name) & (table["Epsilon"] == 0)]["Probability"].item()
        assert first == pytest.approx(float(torch.softmax(model(clean)[0], 0).max()), abs=1e-6)


def test_the_attack_lowers_the_confidence_of_a_linear_model():
    clean = app.preprocess(sample_image())
    table = app.curve_rows({"A": TinyNet(3).eval()}, clean, epsilons_255=(0, 15))
    assert table["Probability"].iloc[1] < table["Probability"].iloc[0]


def test_run_curve_loads_both_models_and_needs_an_image():
    with pytest.raises(Exception):
        app.run_curve(None, "Bartoldson2024 WRN-94-16")
    table = app.run_curve(sample_image(), "Bartoldson2024 WRN-94-16")
    assert set(table["Model"]) == {"Standard", "Robust"}


# --- attack strength in 1/255 steps ------------------------------------------------------------------------------

def blocks_of(demo, cls):
    return [b for b in demo.blocks.values() if isinstance(b, cls)]


def component(demo, cls, label):
    found = [b for b in blocks_of(demo, cls) if (b.label or "").startswith(label)]
    assert len(found) == 1, (label, found)
    return found[0]


def handler(demo, block, event):
    found = [f for f in demo.fns.values() if (block._id, event) in f.targets]
    assert len(found) == 1, (block, event, found)
    return found[0]


def test_the_slider_value_is_turned_into_a_fraction_of_255(monkeypatch):
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(eps)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_ROBUST)
    assert seen == [pytest.approx(8 / 255)]
    assert app.to_epsilon(0) == 0 and app.to_epsilon(255) == 1


def test_the_slider_counts_whole_steps_up_to_about_a_tenth():
    slider = component(app.build_demo(), gr.Slider, "Attack Strength")
    assert (slider.minimum, slider.maximum, slider.step, slider.value) == (0, 26, 1, 8)
    assert app.to_epsilon(slider.maximum) == pytest.approx(0.1, abs=0.003)
    assert app.to_epsilon(slider.value) == pytest.approx(0.031, abs=0.001)


def test_the_curve_attacks_with_fractions_of_255(monkeypatch):
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(eps)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    app.curve_rows({"A": TinyNet(3).eval()}, app.preprocess(sample_image()), epsilons_255=(0, 5, 15))
    assert seen == [0, pytest.approx(5 / 255), pytest.approx(15 / 255)]


def test_the_curve_uses_the_same_steps_as_the_slider():
    assert all(float(s).is_integer() and 0 <= s <= app.MAX_EPSILON_255 for s in app.CURVE_EPSILONS_255)
    assert app.DEFAULT_EPSILON_255 in app.CURVE_EPSILONS_255


# --- each model on its own is the default ----------------------------------------------------------------------------

def disagreeing_nets(tensor):
    """Two stand-in models that give a different answer for this image."""
    nets = [TinyNet(seed).eval() for seed in range(30)]
    for first in nets:
        for second in nets:
            if first(tensor).argmax() != second(tensor).argmax():
                return first, second
    raise AssertionError("no two of the stand-ins disagree")


def test_each_model_is_attacked_on_its_own_unless_told_otherwise(monkeypatch):
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(model)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    standard = app.load_cifar_model("Standard")
    robust = app.load_cifar_model(app.MODEL_CHOICES["Bartoldson2024 WRN-82-8"])
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert seen == [standard, robust]
    assert inspect.signature(app.run_attack).parameters["attack_target"].default == app.TARGET_EACH == app.DEFAULT_TARGET


def test_each_model_is_attacked_towards_its_own_answer(monkeypatch):
    image = sample_image()
    first, second = disagreeing_nets(app.preprocess(image))
    monkeypatch.setattr(app, "load_cifar_model", lambda name: first if name == "Standard" else second)
    aimed = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        aimed.append((model, y.item()))
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    app.run_attack(image, 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    clean = app.preprocess(image)
    assert aimed == [(first, first(clean).argmax().item()), (second, second(clean).argmax().item())]


def test_the_two_models_are_shown_the_image_made_for_each_of_them():
    standard, robust = app.load_cifar_model("Standard"), app.load_cifar_model(app.MODEL_CHOICES["Bartoldson2024 WRN-82-8"])
    image = sample_image()
    clean = app.preprocess(image)
    _, shown, noise, std, rob, _, own_shown, own_noise = app.run_attack(image, 26, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    labels = [standard(clean).argmax(1), robust(clean).argmax(1)]
    made_for_standard = app.fgsm_attack(standard, clean, labels[0], app.to_epsilon(26))
    made_for_robust = app.fgsm_attack(robust, clean, labels[1], app.to_epsilon(26))
    assert std == app.get_prediction(standard, made_for_standard) and rob == app.get_prediction(robust, made_for_robust)
    assert np.array_equal(np.asarray(own_shown), np.asarray(app.attacked_views(clean, made_for_standard)[0]))
    assert np.array_equal(np.asarray(shown), np.asarray(app.attacked_views(clean, made_for_robust)[0]))
    assert not np.array_equal(np.asarray(own_noise), np.asarray(noise))  # two different models, two different noises


def test_the_menu_starts_on_each_model_on_its_own():
    radio = component(app.build_demo(), gr.Radio, "Model to attack")
    assert radio.value == app.TARGET_EACH
    assert [value for _, value in radio.choices] == [app.TARGET_EACH, app.TARGET_ROBUST, app.TARGET_STANDARD]


def test_the_result_names_the_model_that_was_attacked():
    probs = {"Cat": 0.9, "Dog": 0.1}
    each = app.summarize(probs, probs, probs, probs, app.TARGET_EACH)
    robust = app.summarize(probs, probs, probs, probs, app.TARGET_ROBUST)
    standard = app.summarize(probs, probs, probs, probs, app.TARGET_STANDARD)
    assert "attacked **directly**" in each and "computed on" not in each
    assert "computed on the **robust model**" in robust and "computed on the **standard model**" in standard
    assert "computed on" not in app.summarize(probs, probs, probs, probs)
    *_, summary, _, _ = app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert "attacked **directly**" in summary
    *_, summary, _, _ = app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)", app.TARGET_ROBUST)
    assert "computed on the **robust model**" in summary


# --- the original 32x32 image comes back next to the attacked one -------------------------------------------------------

def test_the_original_is_the_32x32_image_the_models_were_given():
    image = sample_image((64, 48))
    original, *_ = app.run_attack(image, 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    expected = app.enlarge(app.transforms.ToPILImage()(app.preprocess(image).squeeze().cpu()))
    assert np.array_equal(np.asarray(original), np.asarray(expected))
    # 32x32 shown at 256x256: every 8x8 block is one flat colour
    blocks = np.asarray(original).reshape(32, 8, 32, 8, 3)
    assert (blocks == blocks[:, :1, :, :1, :]).all()


def test_the_attacked_image_differs_from_the_original_only_when_there_is_an_attack():
    image = sample_image()
    original, attacked, *_ = app.run_attack(image, 0, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert np.array_equal(np.asarray(original), np.asarray(attacked))
    original, attacked, *_ = app.run_attack(image, 26, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert not np.array_equal(np.asarray(original), np.asarray(attacked))


def test_the_page_shows_the_original_next_to_the_attacked_image():
    demo = app.build_demo()
    (run,) = [f for f in demo.fns.values() if f.fn is app.run_attack]
    outputs = run.outputs
    assert len(outputs) == 8
    original, attacked = outputs[0], outputs[1]
    assert original.label.startswith("Original") and attacked.label.startswith("Attacked")
    # both sit in the same row
    assert original.parent is attacked.parent and isinstance(original.parent, gr.Row)


def test_the_standard_models_own_pictures_show_only_when_each_model_is_attacked_on_its_own():
    demo = app.build_demo()
    (run,) = [f for f in demo.fns.values() if f.fn is app.run_attack]
    own_adv, own_noise = run.outputs[6], run.outputs[7]
    assert own_adv.visible and own_noise.visible  # the page opens on "each model on its own"
    assert (run.outputs[1].label, run.outputs[2].label) == ("Attacked: robust", "Noise: robust model (50x)")
    change = handler(demo, component(demo, gr.Radio, "Model to attack"), "change")
    assert change.outputs == [run.outputs[1], run.outputs[2], own_adv, own_noise]
    adv, noise, own_adv_update, own_noise_update = change.fn(app.TARGET_ROBUST)
    assert (adv.label, noise.label) == ("Attacked (Adversarial)", "The Noise Pattern (Amplified 50x)")
    assert own_adv_update.visible is False and own_noise_update.visible is False
    adv, noise, own_adv_update, own_noise_update = change.fn(app.TARGET_STANDARD)
    assert own_adv_update.visible is False and own_noise_update.visible is False
    adv, noise, own_adv_update, own_noise_update = change.fn(app.TARGET_EACH)
    assert (adv.label, noise.label) == ("Attacked: robust", "Noise: robust model (50x)")
    assert own_adv_update.visible is True and own_adv_update.label == "Attacked: standard"
    assert own_noise_update.visible is True and own_noise_update.label == "Noise: standard model (50x)"


# --- a warning before the slow attacks ----------------------------------------------------------------------------

SLOW_ATTACKS = [choice for choice, kind in app.ATTACK_CHOICES.items() if kind != "fgsm"]


@pytest.mark.parametrize("choice", SLOW_ATTACKS)
def test_every_slow_attack_is_announced_on_a_cpu_only(choice):
    text = app.attack_notice(choice, device="cpu")
    assert choice in text and "no GPU" in text
    assert app.attack_notice(choice, device="cuda") == ""


def test_fgsm_and_unknown_attacks_need_no_warning():
    assert app.attack_notice("FGSM (Fast)", device="cpu") == ""
    assert app.attack_notice("something else", device="cpu") == ""


def test_the_warning_box_is_hidden_for_fgsm_and_shown_for_the_others(monkeypatch):
    monkeypatch.setattr(app, "DEVICE", "cpu")
    quiet, loud = app.notice_box("FGSM (Fast)"), app.notice_box("APGD-T (Targeted)")
    assert quiet.visible is False
    assert loud.visible is True and "APGD-T (Targeted)" in loud.value


def test_picking_an_attack_updates_the_warning_before_anything_runs(monkeypatch):
    monkeypatch.setattr(app, "DEVICE", "cpu")
    demo = app.build_demo()
    change = handler(demo, component(demo, gr.Dropdown, "Select Attack Method"), "change")
    box = change.outputs[0]
    assert box.visible is False  # the page opens on FGSM
    assert change.fn("Square").visible is True
    assert change.fn("FGSM (Fast)").visible is False


def test_a_slow_attack_still_gets_a_toast_when_it_starts(monkeypatch):
    monkeypatch.setattr(app, "DEVICE", "cpu")
    toasts = []
    monkeypatch.setattr(gr, "Info", toasts.append)
    monkeypatch.setattr(app, "autoattack_attack", lambda model, x, y, eps, kind: x)
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "APGD-CE (Strong)")
    assert toasts == [app.attack_notice("APGD-CE (Strong)")]
    toasts.clear()
    app.run_attack(sample_image(), 0, "Bartoldson2024 WRN-82-8", "APGD-CE (Strong)")  # no attack, nothing to wait for
    app.run_attack(sample_image(), 8, "Bartoldson2024 WRN-82-8", "FGSM (Fast)")
    assert toasts == []


# --- example images --------------------------------------------------------------------------------------------------

def test_the_examples_folder_lists_png_files_in_name_order(tmp_path):
    for name in ("b.png", "a.PNG", "notes.txt", "c.jpg"):
        (tmp_path / name).write_bytes(b"")
    assert [os.path.basename(p) for p in app.example_images(str(tmp_path))] == ["a.PNG", "b.png"]
    assert app.example_images(str(tmp_path / "missing")) == []


def test_the_bundled_examples_are_32x32_pictures_named_after_their_class():
    paths = app.example_images()
    assert len(paths) >= 8
    for path in paths:
        number, name = os.path.basename(path)[:-len(".png")].split("_", 1)
        assert app.LABELS[int(number)].lower() == name, path
        image = Image.open(path)
        assert image.size == (32, 32) and image.mode == "RGB", path


def test_an_example_reaches_the_model_pixel_for_pixel():
    for path in app.example_images():
        raw = np.asarray(Image.open(path).convert("RGB"))
        seen = np.rint(app.preprocess(Image.open(path))[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        assert np.array_equal(seen, raw), path


def test_the_page_offers_the_examples_and_fills_the_upload_box_without_running_anything():
    demo = app.build_demo()
    (dataset,) = blocks_of(demo, gr.Dataset)
    assert len(dataset.samples) == len(app.example_images())
    click = handler(demo, dataset, "click")
    upload_box = component(demo, gr.Image, "Upload Image")  # the page has four images: this one is the input
    assert click.outputs == [upload_box]  # fills the upload box and nothing else


def test_without_example_files_the_page_still_builds(monkeypatch):
    monkeypatch.setattr(app, "example_images", lambda: [])
    assert blocks_of(app.build_demo(), gr.Dataset) == []


def copy_instructions(dockerfile_text):
    """(source, destination) of every COPY line that is not a comment, without flags such as --chown.

    A line with several sources gives one pair for each of them.
    """
    copies = []
    for line in dockerfile_text.splitlines():
        words = [w for w in line.split() if not w.startswith("--")]
        if len(words) >= 3 and not words[0].startswith("#") and words[0].upper() == "COPY":
            copies.extend((source.rstrip("/"), words[-1].rstrip("/")) for source in words[1:-1])
    return copies


def test_the_docker_image_gets_the_example_files():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "Dockerfile"), encoding="utf-8").read()
    # app.py looks for examples/ next to itself, and the Dockerfile copies app.py into the working directory /app
    assert ("examples", "./examples") in copy_instructions(text)


def test_a_commented_out_copy_line_does_not_count_as_copying_the_examples():
    assert copy_instructions("# COPY examples ./examples\nRUN echo COPY examples ./examples\n") == []
    assert copy_instructions("COPY --chown=1000 examples/ ./examples/") == [("examples", "./examples")]


def local_modules_imported_by(path, root):
    """Names of the modules next to `path` (files <name>.py in root) that the file imports."""
    names = set()
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return sorted(n for n in names if n != "app" and os.path.exists(os.path.join(root, n + ".py")))


def test_the_docker_image_gets_every_local_module_that_app_imports():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    copied = {source for source, _ in copy_instructions(open(os.path.join(root, "Dockerfile"), encoding="utf-8").read())}
    modules = local_modules_imported_by(os.path.join(root, "app.py"), root)
    assert "fast_at" in modules  # the check below would be empty if the import scan found nothing
    assert "app.py" in copied and all(f"{name}.py" in copied for name in modules)


def test_copy_lines_with_several_sources_are_read():
    assert copy_instructions("COPY app.py fast_at.py ./\nCOPY --chown=1 examples/ ./examples/") == [
        ("app.py", "."), ("fast_at.py", "."), ("examples", "./examples")]


# ---------------------------------------------------------------------------------- the model trained here


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(app, "_MODELS", {})
    monkeypatch.delenv("OWN_MODEL_URL", raising=False)
    monkeypatch.delenv("OWN_MODEL_SHA256", raising=False)
    return tmp_path


def write_own_weights(folder):
    torch.manual_seed(0)
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(folder / fast_at.WEIGHTS_FILE), {"best_epoch": 3})


def test_without_its_weights_the_menu_has_only_the_robustbench_models(model_dir):
    assert app.model_choices() == app.MODEL_CHOICES and not app.own_model_available()


def test_with_its_weights_the_menu_offers_the_model_trained_here(model_dir):
    write_own_weights(model_dir)
    choices = app.model_choices()
    assert list(choices)[:-1] == list(app.MODEL_CHOICES) and choices[fast_at.DISPLAY_NAME] == app.OWN_MODEL
    assert app.MODEL_CHOICES.get(fast_at.DISPLAY_NAME) is None  # the fixed table is not changed by it


def test_both_models_trained_here_are_offered_when_both_files_exist(model_dir):
    torch.manual_seed(0)
    for _, file_name in fast_at.OWN_MODELS.values():
        fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(model_dir / file_name))
    names = list(app.model_choices())
    assert names[len(app.MODEL_CHOICES):] == [name for name, _ in fast_at.OWN_MODELS.values()]
    assert app.model_choices()["Own PGD-AT PreActResNet-18"] == "own:pgd_preact_resnet18.pt"


def test_only_the_pgd_model_present_is_offered_alone(model_dir):
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(model_dir / "pgd_preact_resnet18.pt"))
    names = list(app.model_choices())
    assert names[len(app.MODEL_CHOICES):] == ["Own PGD-AT PreActResNet-18"] and fast_at.DISPLAY_NAME not in names


def test_an_address_for_the_weights_is_enough_to_offer_the_model(model_dir, monkeypatch):
    monkeypatch.setenv("OWN_MODEL_URL", "https://example.org/w.pt")
    assert fast_at.DISPLAY_NAME in app.model_choices()


def test_the_own_model_is_read_from_its_file_and_cached(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    write_own_weights(model_dir)
    model = app.load_cifar_model(app.OWN_MODEL)
    assert model.width == 4 and not model.training and app.load_cifar_model(app.OWN_MODEL) is model


def test_a_missing_file_is_fetched_from_the_address_once(model_dir, monkeypatch, tmp_path_factory):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    original = tmp_path_factory.mktemp("original")
    write_own_weights(original)
    digest = fast_at.sha256_of(str(original / fast_at.WEIGHTS_FILE))
    monkeypatch.setenv("OWN_MODEL_URL", "https://example.org/w.pt")
    monkeypatch.setenv("OWN_MODEL_SHA256", digest)
    calls = []

    def fake_download(url, path, sha256=None, **kwargs):
        calls.append((url, sha256, kwargs.get("validate")))
        shutil.copy(original / fast_at.WEIGHTS_FILE, path)

    monkeypatch.setattr(fast_at, "download_weights", fake_download)
    first = app.load_cifar_model(app.OWN_MODEL)
    app._MODELS.clear()
    app.load_cifar_model(app.OWN_MODEL)  # the file is there now (and has the right hash): no second download
    assert calls == [("https://example.org/w.pt", digest, fast_at.load_checkpoint)] and first.width == 4


def test_a_download_is_checked_as_a_checkpoint_before_it_is_kept(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    monkeypatch.setenv("OWN_MODEL_URL", "https://example.org/w.pt")
    buffer = io.BytesIO()
    torch.save({"hello": 1}, buffer)
    monkeypatch.setattr(fast_at, "open_https", lambda url, timeout=None: io.BytesIO(buffer.getvalue()))
    with pytest.raises(ValueError, match="not a checkpoint"):
        app.load_cifar_model(app.OWN_MODEL)
    assert os.listdir(model_dir) == []  # nothing is left that would be read as the weights next time
    assert not app._MODELS


def test_a_file_that_does_not_have_the_configured_hash_is_refused_even_if_it_was_there_before(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    write_own_weights(model_dir)
    monkeypatch.setenv("OWN_MODEL_SHA256", "ab" * 32)
    with pytest.raises(ValueError, match="SHA-256"):
        app.load_cifar_model(app.OWN_MODEL)
    assert not app._MODELS
    monkeypatch.setenv("OWN_MODEL_SHA256", fast_at.sha256_of(str(model_dir / fast_at.WEIGHTS_FILE)).upper())
    assert app.load_cifar_model(app.OWN_MODEL).width == 4


def test_the_hash_and_the_address_belong_to_the_main_file_only(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    monkeypatch.setenv("OWN_MODEL_URL", "https://example.org/w.pt")
    monkeypatch.setenv("OWN_MODEL_SHA256", "ab" * 32)
    monkeypatch.setattr(fast_at, "download_weights", lambda *a, **k: pytest.fail("only the main file is downloaded"))
    pgd = "pgd_preact_resnet18.pt"
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(model_dir / pgd))
    assert app.load_cifar_model(app.OWN_PREFIX + pgd).width == 4  # the hash of the other file does not apply to it
    (model_dir / pgd).unlink()
    app._MODELS.clear()
    with pytest.raises(FileNotFoundError, match="can only fetch"):
        app.load_cifar_model(app.OWN_PREFIX + pgd)


def test_a_missing_main_file_without_an_address_says_what_to_set(model_dir):
    with pytest.raises(FileNotFoundError, match="OWN_MODEL_URL is not set"):
        app.load_own_model(fast_at.WEIGHTS_FILE)


def test_a_weights_file_that_was_replaced_is_loaded_again(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    path = model_dir / fast_at.WEIGHTS_FILE
    write_own_weights(model_dir)
    first = app.load_cifar_model(app.OWN_MODEL)
    assert app.load_cifar_model(app.OWN_MODEL) is first  # nothing changed: the same object
    # train_fast_at.py writes a new file in place of the old one: another seed, so the same size but other numbers
    torch.manual_seed(7)
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(path))
    stamp = path.stat().st_mtime_ns + 5_000_000_000
    os.utime(path, ns=(stamp, stamp))  # a file system with a coarse clock could give both files the same time
    second = app.load_cifar_model(app.OWN_MODEL)
    assert second is not first and not torch.equal(first.conv1.weight, second.conv1.weight)
    assert app.load_cifar_model(app.OWN_MODEL) is second
    # a wider network has another size
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=8), str(path))
    assert app.load_cifar_model(app.OWN_MODEL).width == 8


def test_a_robustbench_model_is_cached_by_name(model_dir, monkeypatch):
    monkeypatch.setattr(app, "load_cifar_model", REAL_LOAD_CIFAR_MODEL)
    loads = []
    fake_module = types.ModuleType("robustbench.utils")

    def load_model(model_name, model_dir, dataset, threat_model):
        loads.append(model_name)
        return TinyNet(3)

    fake_module.load_model = load_model
    monkeypatch.setitem(sys.modules, "robustbench", types.ModuleType("robustbench"))
    monkeypatch.setitem(sys.modules, "robustbench.utils", fake_module)
    first = app.load_cifar_model("Standard")
    assert app.load_cifar_model("Standard") is first and loads == ["Standard"]


def own_models_are_real(monkeypatch):
    """Let the models trained here be read from their files, as in the app; the stand-ins of the autouse fixture stay
    for the other names."""
    stand_in = app.load_cifar_model
    monkeypatch.setattr(app, "load_cifar_model",
                        lambda name: REAL_LOAD_CIFAR_MODEL(name) if name.startswith(app.OWN_PREFIX) else stand_in(name))


def test_an_attack_on_the_own_model_runs_like_on_any_other(model_dir, monkeypatch):
    write_own_weights(model_dir)
    own_models_are_real(monkeypatch)
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(model)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    out = app.run_attack(sample_image(), 8, fast_at.DISPLAY_NAME, "FGSM (Fast)", app.TARGET_ROBUST)
    assert len(out) == 8 and "Robust model" in out[5]
    assert len(seen) == 1 and isinstance(seen[0], fast_at.PreActResNet) and seen[0].width == 4  # the model from the file
    seen.clear()
    app.run_attack(sample_image(), 8, fast_at.DISPLAY_NAME, "FGSM (Fast)")  # each model on its own, the default
    assert [isinstance(m, fast_at.PreActResNet) for m in seen] == [False, True]
    seen.clear()
    curve = app.run_curve(sample_image(), fast_at.DISPLAY_NAME)
    assert set(curve["Model"]) == {"Standard", "Robust"}
    own = [m for m in seen if isinstance(m, fast_at.PreActResNet)]
    assert own and all(m.width == 4 for m in own) and len(own) < len(seen)  # the curve attacked both models


def test_the_page_builds_with_and_without_the_own_model(model_dir):
    def menu(demo):
        return [d for d in blocks_of(demo, gr.Dropdown) if "Robust Model" in d.label][0]

    assert fast_at.DISPLAY_NAME not in [c[0] for c in menu(app.build_demo()).choices]
    write_own_weights(model_dir)
    assert fast_at.DISPLAY_NAME in [c[0] for c in menu(app.build_demo()).choices]


# ------------------------------------------------------------------ a RobustBench model that cannot be loaded

CHOSEN = "Bartoldson2024 WRN-94-16"
REASON = "Too many users have viewed or downloaded this file recently"
# What gdown said in the log of the Space when Google Drive refused the weights of Bartoldson2024 WRN-94-16
DRIVE_REFUSAL = (
    "Failed to retrieve file url:\n\n    Too many users have viewed or downloaded this file recently. Please\n"
    "    try accessing the file again later. If the file you are trying to\n    access is particularly large or is "
    "shared with many people, it may\n    take up to 24 hours to be able to view or download the file.\n\n"
    "You may still be able to access the file from the browser:\n\n"
    "    https://drive.google.com/uc?id=1g6o9H1b6vjoBi1USdCBt64C8B8LPiioX\n\nbut Gdown can't. Please check "
    "connections and permissions.")


class DriveRefused(Exception):
    """Stands in for gdown's FileURLRetrievalError."""


def downloads_fail(monkeypatch, names=tuple(app.MODEL_CHOICES.values()), message=DRIVE_REFUSAL):
    """The weights called `names` cannot be downloaded. The models trained here are read from their files, as in the app;
    every other name loads as a stand-in."""
    own_models_are_real(monkeypatch)
    reachable = app.load_cifar_model

    def load(name):
        if name in names:
            raise DriveRefused(message)
        return reachable(name)

    monkeypatch.setattr(app, "load_cifar_model", load)


def spy_on_fgsm(monkeypatch):
    """The list of the models that FGSM is run on, in order."""
    seen = []
    real = app.fgsm_attack

    def spy(model, x, y, eps):
        seen.append(model)
        return real(model, x, y, eps)

    monkeypatch.setattr(app, "fgsm_attack", spy)
    return seen


def test_a_failed_download_is_replaced_by_the_model_trained_here_and_the_page_says_so(model_dir, monkeypatch, capsys):
    write_own_weights(model_dir)
    downloads_fail(monkeypatch)
    toasts = []
    monkeypatch.setattr(gr, "Warning", toasts.append)
    seen = spy_on_fgsm(monkeypatch)
    out = app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)")
    assert len(out) == 8
    summary = out[5]
    assert summary.startswith(f"> ⚠️ **{CHOSEN} could not be loaded**")
    assert REASON in summary and fast_at.DISPLAY_NAME in summary
    assert "drive.google.com" not in summary and "Failed to retrieve" not in summary  # one sentence, no link
    assert summary.index("could not be loaded") < summary.index("### Result")  # the notice comes first; the result is there
    assert len(toasts) == 1 and CHOSEN in toasts[0] and fast_at.DISPLAY_NAME in toasts[0] and REASON in toasts[0]
    assert [isinstance(m, fast_at.PreActResNet) for m in seen] == [False, True]  # the model attacked is the one trained here
    logged = capsys.readouterr()
    assert "Could not load Bartoldson2024Adversarial_WRN-94-16" in logged.out and "DriveRefused" in logged.err


def test_every_attack_mode_uses_the_model_trained_here_when_the_download_fails(model_dir, monkeypatch):
    write_own_weights(model_dir)
    downloads_fail(monkeypatch)
    monkeypatch.setattr(gr, "Warning", lambda message: None)
    for target in (app.TARGET_EACH, app.TARGET_ROBUST, app.TARGET_STANDARD):
        out = app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)", target)
        assert len(out) == 8 and fast_at.DISPLAY_NAME in out[5] and "### Result" in out[5], target


def test_a_model_that_loads_gets_no_notice_and_no_toast(model_dir, monkeypatch):
    write_own_weights(model_dir)
    own_models_are_real(monkeypatch)
    toasts = []
    monkeypatch.setattr(gr, "Warning", toasts.append)
    for choice in (CHOSEN, fast_at.DISPLAY_NAME):
        *_, summary, _, _ = app.run_attack(sample_image(), 8, choice, "FGSM (Fast)")
        assert summary.startswith("### Result") and "could not be loaded" not in summary, choice
    assert toasts == []


def test_without_a_model_trained_here_a_failed_download_stops_with_the_reason(model_dir, monkeypatch):
    downloads_fail(monkeypatch)
    assert fast_at.DISPLAY_NAME not in app.model_choices()
    with pytest.raises(gr.Error) as caught:
        app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)")
    assert f"{CHOSEN} could not be loaded ({REASON})" in caught.value.message
    with pytest.raises(gr.Error, match="could not be loaded"):
        app.run_curve(sample_image(), CHOSEN)


def test_when_the_model_trained_here_cannot_be_loaded_either_the_error_gives_both_reasons(model_dir, monkeypatch):
    write_own_weights(model_dir)
    monkeypatch.setenv("OWN_MODEL_SHA256", "ab" * 32)  # the weights file does not have this hash: it is refused
    downloads_fail(monkeypatch)
    with pytest.raises(gr.Error) as caught:
        app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)")
    message = caught.value.message
    assert REASON in message and f"neither could {fast_at.DISPLAY_NAME}" in message and "SHA-256" in message


def test_a_model_trained_here_that_cannot_be_loaded_is_not_replaced_by_itself(model_dir, monkeypatch):
    write_own_weights(model_dir)
    monkeypatch.setenv("OWN_MODEL_SHA256", "ab" * 32)
    own_models_are_real(monkeypatch)
    with pytest.raises(gr.Error) as caught:
        app.run_attack(sample_image(), 8, fast_at.DISPLAY_NAME, "FGSM (Fast)")
    assert f"{fast_at.DISPLAY_NAME} could not be loaded" in caught.value.message
    assert "neither" not in caught.value.message and "SHA-256" in caught.value.message


def test_a_standard_model_that_cannot_be_loaded_stops_with_the_reason(model_dir, monkeypatch):
    downloads_fail(monkeypatch, names=("Standard",))
    for run in (lambda: app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)"),
                lambda: app.run_curve(sample_image(), CHOSEN)):
        with pytest.raises(gr.Error) as caught:
            run()
        assert f"The standard model could not be loaded ({REASON})" in caught.value.message


def test_the_curve_says_that_it_is_not_the_model_that_was_chosen(model_dir, monkeypatch):
    write_own_weights(model_dir)
    downloads_fail(monkeypatch)
    toasts = []
    monkeypatch.setattr(gr, "Warning", toasts.append)
    table = app.run_curve(sample_image(), CHOSEN)
    # the legend of the plot cuts a name of more than about 25 characters, so this one stays short
    assert set(table["Model"]) == {"Standard", "Own model (used instead)"}
    assert len(toasts) == 1 and REASON in toasts[0]


def test_the_curve_of_a_model_that_loads_keeps_its_plain_name(model_dir, monkeypatch):
    write_own_weights(model_dir)
    toasts = []
    monkeypatch.setattr(gr, "Warning", toasts.append)
    table = app.run_curve(sample_image(), CHOSEN)
    assert set(table["Model"]) == {"Standard", "Robust"} and toasts == []


def test_a_refusal_is_not_remembered_and_the_model_is_tried_again_next_time(model_dir, monkeypatch):
    write_own_weights(model_dir)
    own_models_are_real(monkeypatch)
    reachable = app.load_cifar_model
    state = {"refused": True}

    def load(name):
        if name == app.MODEL_CHOICES[CHOSEN] and state["refused"]:
            raise DriveRefused(DRIVE_REFUSAL)
        return reachable(name)

    monkeypatch.setattr(app, "load_cifar_model", load)
    monkeypatch.setattr(gr, "Warning", lambda message: None)
    *_, first, _, _ = app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)")
    assert "could not be loaded" in first
    state["refused"] = False  # Google lets the download through again
    *_, second, _, _ = app.run_attack(sample_image(), 8, CHOSEN, "FGSM (Fast)")
    assert second.startswith("### Result")


def test_the_main_model_trained_here_is_the_one_that_takes_the_place(model_dir):
    assert app.own_fallback(app.model_choices()) is None  # no weights: nothing to fall back to
    assert app.own_fallback(app.MODEL_CHOICES) is None
    pgd = "pgd_preact_resnet18.pt"
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(model_dir / pgd))
    assert app.own_fallback(app.model_choices()) == ("Own PGD-AT PreActResNet-18", app.OWN_PREFIX + pgd)  # only this one
    write_own_weights(model_dir)
    assert app.own_fallback(app.model_choices()) == (fast_at.DISPLAY_NAME, app.OWN_MODEL)
    reversed_menu = {"pgd": app.OWN_PREFIX + pgd, "main": app.OWN_MODEL}  # the main one, wherever it is in the menu
    assert app.own_fallback(reversed_menu) == ("main", app.OWN_MODEL)


@pytest.mark.parametrize("message, reason", [
    (DRIVE_REFUSAL, REASON),
    ("Cannot retrieve the public link of the file. You may need to change the permission to 'Anyone with the link', "
     "or have had many accesses. Check FAQ in https://github.com/wkentaro/gdown?tab=readme-ov-file#faq.",
     "Cannot retrieve the public link of the file"),
    ("HTTPSConnectionPool(host='drive.google.com', port=443): Max retries exceeded with url: /uc?id=1g6o9H1b6vjoBi1USdCB"
     " (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x7f>: Failed to establish a new "
     "connection'))", "HTTPSConnectionPool(host='drive.google.com', port=443): Max retries exceeded"),
    ("PytorchStreamReader failed reading zip archive: failed finding central directory",
     "PytorchStreamReader failed reading zip archive: failed finding central directory"),
])
def test_the_reason_is_the_first_sentence_of_the_message_without_links(message, reason):
    assert app.load_failure_reason(RuntimeError(message)) == reason


def test_the_reason_is_short_plain_text():
    hostile = app.load_failure_reason(ValueError("<script>alert(1)</script> *bold* [x](y) `code` &amp; more"))
    assert not set(hostile) & set("<>*[]`&") and "script" in hostile  # nothing that Markdown or HTML would act on
    assert len(app.load_failure_reason(ValueError("x" * 1000))) == app.LOAD_REASON_LIMIT + 1  # the cut, with an ellipsis
    assert app.load_failure_reason(KeyError()) == "KeyError" and app.load_failure_reason(ValueError("  \n ")) == "ValueError"


# ------------------------------------------------------------------ which model the menu starts on

def robust_menu(demo):
    return component(demo, gr.Dropdown, "Select Robust Model")


def test_the_menu_starts_on_the_model_trained_here_when_it_is_on_offer(model_dir):
    write_own_weights(model_dir)
    menu = robust_menu(app.build_demo())
    assert menu.value == fast_at.DISPLAY_NAME
    assert [name for name, _ in menu.choices] == list(app.MODEL_CHOICES) + [fast_at.DISPLAY_NAME]  # the menu is as before


def test_without_a_model_trained_here_the_menu_starts_on_the_first_robustbench_model(model_dir):
    menu = robust_menu(app.build_demo())
    assert menu.value == "Bartoldson2024 WRN-94-16" == next(iter(app.MODEL_CHOICES))


def test_an_address_for_the_weights_is_enough_for_the_menu_to_start_on_the_model(model_dir, monkeypatch):
    monkeypatch.setenv("OWN_MODEL_URL", "https://example.org/w.pt")
    assert robust_menu(app.build_demo()).value == fast_at.DISPLAY_NAME


def test_the_main_model_trained_here_is_the_one_the_menu_starts_on(model_dir):
    first = next(iter(app.MODEL_CHOICES))
    assert app.default_model(app.model_choices()) == first  # nothing trained here: the first RobustBench model, as before
    assert app.default_model(app.MODEL_CHOICES) == first
    pgd = "pgd_preact_resnet18.pt"
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(model_dir / pgd))
    assert app.default_model(app.model_choices()) == "Own PGD-AT PreActResNet-18"  # only this one is there
    write_own_weights(model_dir)
    assert app.default_model(app.model_choices()) == fast_at.DISPLAY_NAME
    assert app.default_model({"pgd": app.OWN_PREFIX + pgd, "main": app.OWN_MODEL}) == "main"  # wherever it is in the menu


def test_a_first_run_on_what_the_menu_starts_on_needs_no_robustbench_download(model_dir, monkeypatch):
    write_own_weights(model_dir)
    downloads_fail(monkeypatch)  # Google Drive refuses the three RobustBench models; the standard model still loads
    toasts = []
    monkeypatch.setattr(gr, "Warning", toasts.append)
    start = robust_menu(app.build_demo()).value
    out = app.run_attack(sample_image(), 8, start, "FGSM (Fast)")
    assert len(out) == 8 and out[5].startswith("### Result") and "could not be loaded" not in out[5]
    assert set(app.run_curve(sample_image(), start)["Model"]) == {"Standard", "Robust"}
    assert toasts == []  # nothing had to be replaced


def test_the_page_says_which_model_it_starts_on_and_that_it_is_the_weaker_one(model_dir):
    def paragraphs(demo):
        return [b.value for b in blocks_of(demo, gr.Markdown) if "Own …PreActResNet-18" in (b.value or "")]

    assert paragraphs(app.build_demo()) == []  # nothing trained here, nothing to say about it
    write_own_weights(model_dir)
    (text,) = paragraphs(app.build_demo())
    assert f"starts on **{fast_at.DISPLAY_NAME}**" in text and "RobustBench" in text and "resist less" in text
