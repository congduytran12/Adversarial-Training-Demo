"""The training script, on tiny random data and a very narrow network (a few seconds on a CPU)."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fast_at  # noqa: E402
import train_fast_at as T  # noqa: E402


def random_data(n_train=64, n_test=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = lambda n: torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8, generator=g)  # noqa: E731
    labels = lambda n: torch.randint(0, 10, (n,), generator=g)  # noqa: E731
    return images(n_train), labels(n_train), images(n_test), labels(n_test)


def small_args(tmp_path, *extra):
    return T.parse_args(["--epochs", "2", "--batch-size", "16", "--width", "4", "--monitor", "16", "--device", "cpu",
                         "--out", str(tmp_path / "m.pt"), *extra])


def test_the_learning_rate_rises_to_its_peak_and_falls_back_to_zero():
    assert T.lr_at(0, 15, 0.2) == 0
    assert T.lr_at(6, 15, 0.2) == pytest.approx(0.2)  # 40% of 15 epochs
    assert T.lr_at(15, 15, 0.2) == pytest.approx(0)
    assert T.lr_at(3, 15, 0.2) == pytest.approx(0.1) and T.lr_at(10.5, 15, 0.2) == pytest.approx(0.1)
    assert T.lr_at(0.4, 1, 0.2) == pytest.approx(0.2) and T.lr_at(1, 1, 0.2) == pytest.approx(0)  # even for one epoch
    assert T.lr_at(1, 2, 0.2, peak=0.5) == pytest.approx(0.2)


@pytest.mark.parametrize("history,expected", [
    ([], False),
    ([0.40], False),
    ([0.30, 0.42, 0.45], False),               # still improving
    ([0.30, 0.42, 0.40], False),               # a small dip is not a collapse
    ([0.30, 0.42, 0.45, 0.02], True),          # catastrophic overfitting: robust accuracy falls to about 0
    ([0.30, 0.42, 0.45, 0.23], False),         # a bit more than half of the best (0.45) is still fine
    ([0.30, 0.42, 0.45, 0.22], True),          # a bit less than half is not
    ([0.10, 0.02], False),                      # nothing was learned yet, so nothing can collapse
])
def test_collapse_detection(history, expected):
    assert T.has_collapsed(history) is expected


def test_augment_is_a_random_crop_with_zero_padding_and_a_random_flip():
    torch.manual_seed(0)
    x = torch.rand(6, 3, 32, 32)
    torch.manual_seed(1)
    out = T.augment(x)
    torch.manual_seed(1)
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4))
    r, c = torch.randint(0, 9, (6,)), torch.randint(0, 9, (6,))
    flip = torch.rand(6) < 0.5
    expected = torch.stack([padded[i, :, r[i]:r[i] + 32, c[i]:c[i] + 32] for i in range(6)])
    expected = torch.where(flip[:, None, None, None], expected.flip(3), expected)
    assert out.shape == x.shape and out.is_contiguous() and torch.equal(out, expected)


def test_monitor_images_are_kept_out_of_training_and_the_split_depends_only_on_the_seed():
    train, monitor = T.split_monitor(100, 20, seed=3)
    assert len(train) == 80 and len(monitor) == 20 and not set(train) & set(monitor)
    assert sorted(np.concatenate([train, monitor])) == list(range(100))
    again = T.split_monitor(100, 20, seed=3)
    assert np.array_equal(train, again[0]) and np.array_equal(monitor, again[1])
    assert not np.array_equal(monitor, T.split_monitor(100, 20, seed=4)[1])


def test_default_attack_steps_follow_the_method():
    assert T.parse_args([]).alpha == 10 and T.parse_args([]).method == "fgsm-rs"   # 1.25 * 8
    assert T.parse_args(["--eps", "4"]).alpha == 5
    assert T.parse_args(["--method", "pgd"]).alpha == 2
    assert T.parse_args(["--alpha", "7"]).alpha == 7
    with pytest.raises(SystemExit):
        T.parse_args(["--epochs", "0"])


def test_the_default_checkpoint_file_depends_on_the_method(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    assert T.parse_args([]).out == os.path.join(".", "models", "fgsm_rs_preact_resnet18.pt")
    assert T.parse_args(["--method", "pgd"]).out == os.path.join(".", "models", "pgd_preact_resnet18.pt")
    monkeypatch.setenv("MODEL_DIR", "/data/m")
    assert T.parse_args([]).out == os.path.join("/data/m", "fgsm_rs_preact_resnet18.pt")
    assert T.parse_args(["--out", "x.pt"]).out == "x.pt"


def test_training_writes_a_loadable_checkpoint_and_a_log(tmp_path):
    log = T.run(small_args(tmp_path), random_data())
    assert [row["epoch"] for row in log["epochs"]] == [1, 2] and log["stopped"] is None
    assert log["best_epoch"] in (1, 2) and set(log["test"]) == {"clean_accuracy", "clean_images", "pgd20_accuracy", "pgd20_images"}
    model = fast_at.load_checkpoint(str(tmp_path / "m.pt"))
    assert model.width == 4 and model(torch.rand(2, 3, 32, 32)).shape == (2, 10)
    saved = json.load(open(tmp_path / "m_log.json"))
    assert saved["best_epoch"] == log["best_epoch"] and saved["args"]["width"] == 4
    meta = torch.load(tmp_path / "m.pt", weights_only=True)["meta"]
    assert meta["best_epoch"] == log["best_epoch"] and meta["training_images"] == 48 and "test_pgd20" in meta


def test_the_checkpoint_of_the_best_epoch_is_the_one_kept(tmp_path, monkeypatch):
    accuracies = iter([(0.5, 0.30), (0.5, 0.41), (0.5, 0.35)])  # (clean, PGD-10) after epochs 1, 2, 3
    monkeypatch.setattr(T, "evaluate_monitor", lambda *a, **k: next(accuracies))
    states = []
    original = T.train_epoch

    def spy(model, *a, **k):
        result = original(model, *a, **k)
        states.append({key: v.clone() for key, v in model.state_dict().items()})
        return result

    monkeypatch.setattr(T, "train_epoch", spy)
    log = T.run(small_args(tmp_path, "--epochs", "3", "--no-final-eval"), random_data())
    assert log["best_epoch"] == 2
    kept = fast_at.load_checkpoint(str(tmp_path / "m.pt")).state_dict()
    assert all(torch.equal(kept[k], v) for k, v in states[1].items())      # the weights after epoch 2
    assert not all(torch.equal(kept[k], v) for k, v in states[2].items())  # not those after epoch 3


def test_training_stops_at_catastrophic_overfitting_and_keeps_the_best_epoch(tmp_path, monkeypatch):
    accuracies = iter([(0.5, 0.30), (0.5, 0.44), (0.5, 0.01), (0.5, 0.0)])
    monkeypatch.setattr(T, "evaluate_monitor", lambda *a, **k: next(accuracies))
    log = T.run(small_args(tmp_path, "--epochs", "4", "--no-final-eval"), random_data())
    assert len(log["epochs"]) == 3 and log["best_epoch"] == 2
    assert "catastrophic overfitting at epoch 3" in log["stopped"] and "epoch 2" in log["stopped"]
    assert torch.load(tmp_path / "m.pt", weights_only=True)["meta"]["best_epoch"] == 2


def test_pgd_training_runs_too(tmp_path):
    log = T.run(small_args(tmp_path, "--method", "pgd", "--pgd-steps", "2", "--epochs", "1", "--no-final-eval"), random_data())
    assert log["epochs"][0]["train_loss"] > 0 and "test" not in log


def test_a_quick_check_can_use_fewer_training_images(tmp_path):
    T.run(small_args(tmp_path, "--max-train-images", "20", "--no-final-eval"), random_data())
    assert torch.load(tmp_path / "m.pt", weights_only=True)["meta"]["training_images"] == 20


@pytest.mark.parametrize("width", ["0", "-4", str(fast_at.MAX_WIDTH + 1)])
def test_a_width_that_could_not_be_loaded_again_is_refused(width, capsys):
    with pytest.raises(SystemExit):
        T.parse_args(["--width", width])
    assert "--width" in capsys.readouterr().err


def test_the_narrowest_and_the_widest_allowed_networks_are_accepted():
    assert T.parse_args(["--width", "1"]).width == 1
    assert T.parse_args(["--width", str(fast_at.MAX_WIDTH)]).width == fast_at.MAX_WIDTH
    assert T.parse_args([]).width == 64  # PreAct ResNet-18, the default, is well inside the range


@pytest.mark.parametrize("count", ["0", "-5", "8", "15"])
def test_a_quick_check_needs_at_least_one_whole_batch(count, capsys):
    with pytest.raises(SystemExit):
        T.parse_args(["--max-train-images", count, "--batch-size", "16"])
    assert "--max-train-images" in capsys.readouterr().err
    assert T.parse_args(["--max-train-images", "16", "--batch-size", "16"]).max_train_images == 16


def test_training_refuses_a_training_set_that_is_smaller_than_one_batch(tmp_path):
    # 20 images: 10 are kept out for the monitor, 10 are left for training, and a batch is 16 images
    with pytest.raises(ValueError, match="fewer than one batch of 16"):
        T.run(small_args(tmp_path, "--no-final-eval"), random_data(n_train=20))
    assert os.listdir(tmp_path) == []  # nothing was written, so no checkpoint of a model that was never trained


def test_an_epoch_without_a_whole_batch_says_so_instead_of_dividing_by_zero(tmp_path):
    model = fast_at.preact_resnet18(width=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.zeros(5, 3, 32, 32, dtype=torch.uint8), torch.zeros(5, dtype=torch.long)
    with pytest.raises(ValueError, match="fewer than one batch of 16"):
        T.train_epoch(model, optimizer, x, y, 0, small_args(tmp_path), fast_at.Amp("cpu", False), 8 / 255, 10 / 255, 1)


def test_the_checkpoint_and_the_log_of_a_run_carry_the_same_run_id(tmp_path):
    log = T.run(small_args(tmp_path), random_data())
    saved = json.load(open(tmp_path / "m_log.json"))
    meta = torch.load(tmp_path / "m.pt", weights_only=True)["meta"]
    assert log["run_id"] == saved["run_id"] == meta["run_id"] and len(log["run_id"]) == 12
    again = T.run(small_args(tmp_path), random_data())
    assert again["run_id"] != log["run_id"]  # a second run writing the same files can be told apart


def test_the_log_is_written_in_one_step(tmp_path):
    path = tmp_path / "log.json"
    T.write_json_atomically(str(path), {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1} and os.listdir(tmp_path) == ["log.json"]
    with pytest.raises(TypeError):  # the second write fails after it has begun
        T.write_json_atomically(str(path), {"b": object()})
    assert json.loads(path.read_text()) == {"a": 1} and os.listdir(tmp_path) == ["log.json"]
