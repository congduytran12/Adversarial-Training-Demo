"""The evaluation script, with a tiny stand-in network instead of the RobustBench models."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate  # noqa: E402
import fast_at  # noqa: E402


class TinyNet(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.fc(x.flatten(1))


@pytest.fixture
def data():
    torch.manual_seed(1)
    x = torch.rand(12, 3, 32, 32)
    model = TinyNet().eval()
    y = model(x).argmax(1)  # labels the model gets right when nothing is attacked
    return x, y


def test_fgsm_stays_in_range_and_within_epsilon(data):
    x, y = data
    adv = evaluate.fgsm_attack(TinyNet().eval(), x, y, 8 / 255)
    assert adv.min() >= 0 and adv.max() <= 1
    assert (adv - x).abs().max() <= 8 / 255 + 1e-6


def test_clean_mask_and_attack_mask(data):
    x, y = data
    model = TinyNet().eval()
    assert evaluate.correct_mask(model, x, y, None, 8 / 255, 5, "cpu").all()
    attacked = evaluate.correct_mask(model, x, y, "fgsm", 0.3, 5, "cpu")
    assert attacked.shape == (12,) and attacked.mean() < 1  # a large step fools some images


def test_apgd_runs_through_autoattack(data):
    pytest.importorskip("autoattack")
    x, y = data
    mask = evaluate.correct_mask(TinyNet().eval(), x[:6], y[:6], "apgd-ce", 8 / 255, 3, "cpu")
    assert mask.shape == (6,)


def test_run_resumes_and_table_has_worst_case(data, tmp_path):
    x, y = data
    loads = []

    def load(name):
        loads.append(name)
        return TinyNet()

    args = (["Standard"], ["FGSM"], x, y, 0.3, 4, str(tmp_path), "cpu", load)
    evaluate.run_evaluation(*args, log=lambda *_: None)
    assert loads == ["Standard"] and len(os.listdir(tmp_path)) == 2  # Clean and FGSM
    evaluate.run_evaluation(*args, log=lambda *_: None)
    assert loads == ["Standard"]  # nothing left to do, so the model is not loaded again

    rows = evaluate.build_table(["Standard"], ["FGSM"], str(tmp_path))
    r = rows[0]
    assert r["Clean"] == 100.0 and r["FGSM"] < 100 and r[evaluate.WORST] == r["FGSM"] and r["_complete"]
    text = evaluate.write_table(rows, ["FGSM"], 12, 0.3, str(tmp_path / "t.csv"), str(tmp_path / "t.md"))
    assert "| Standard | 100.00 |" in text and (tmp_path / "t.csv").exists()


def test_worst_case_is_below_every_single_attack(tmp_path):
    out = str(tmp_path)
    np.save(evaluate._path(out, "M", "Clean"), np.ones(4, bool))
    np.save(evaluate._path(out, "M", "FGSM"), np.array([1, 1, 0, 1], bool))
    np.save(evaluate._path(out, "M", "FAB"), np.array([1, 0, 1, 1], bool))
    r = evaluate.build_table(["M"], ["FGSM", "FAB"], out)[0]
    assert (r["FGSM"], r["FAB"], r[evaluate.WORST]) == (75.0, 75.0, 50.0)


def test_a_model_that_cannot_load_is_skipped(data, tmp_path):
    x, y = data
    messages = []

    def broken(name):
        raise RuntimeError("no network")

    evaluate.run_evaluation(["Standard"], ["FGSM"], x, y, 0.1, 4, str(tmp_path), "cpu", broken, log=messages.append)
    assert "could not load" in messages[0] and os.listdir(tmp_path) == []


def test_unknown_names_are_rejected():
    with pytest.raises(SystemExit):
        evaluate.parse_names("Nope", evaluate.MODELS, "model")


def test_the_own_model_is_in_the_default_list_only_when_its_weights_exist(tmp_path):
    assert evaluate.choose_models(None, str(tmp_path)) == list(evaluate.MODELS)
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(tmp_path / fast_at.WEIGHTS_FILE))
    assert evaluate.choose_models(None, str(tmp_path)) == list(evaluate.MODELS) + [fast_at.DISPLAY_NAME]


def test_both_own_models_are_listed_in_the_order_of_the_registry(tmp_path):
    for _, file_name in fast_at.OWN_MODELS.values():
        fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(tmp_path / file_name))
    own = [name for name, _ in fast_at.OWN_MODELS.values()]
    assert evaluate.choose_models(None, str(tmp_path)) == list(evaluate.MODELS) + own
    assert evaluate.choose_models(",".join(reversed(own)), str(tmp_path)) == list(reversed(own))


def test_models_can_be_named_including_the_own_one(tmp_path):
    names = f"Standard,{fast_at.DISPLAY_NAME}"
    assert evaluate.choose_models(names, str(tmp_path)) == ["Standard", fast_at.DISPLAY_NAME]
    with pytest.raises(SystemExit):
        evaluate.choose_models("Standard,Nope", str(tmp_path))


def test_the_own_model_can_be_attacked_and_tabled_like_the_others(tmp_path):
    torch.manual_seed(0)
    fast_at.save_checkpoint(fast_at.preact_resnet18(width=4), str(tmp_path / "w.pt"))
    x = torch.rand(6, 3, 32, 32)
    y = fast_at.load_checkpoint(str(tmp_path / "w.pt"))(x).argmax(1)
    evaluate.run_evaluation([fast_at.DISPLAY_NAME], ["FGSM"], x, y, 0.2, 3, str(tmp_path / "runs"), "cpu",
                            lambda name: fast_at.load_checkpoint(str(tmp_path / "w.pt")), log=lambda *_: None)
    row = evaluate.build_table([fast_at.DISPLAY_NAME], ["FGSM"], str(tmp_path / "runs"))[0]
    assert row["Clean"] == 100.0 and row["FGSM"] <= 100 and row[evaluate.WORST] == row["FGSM"]
