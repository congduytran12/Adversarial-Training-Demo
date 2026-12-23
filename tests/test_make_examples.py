"""tools/make_examples.py, run on a small made-up data set instead of the CIFAR-10 download."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
from tools import make_examples as me  # noqa: E402


@pytest.fixture
def data():
    """30 images, each one flat grey level (its own number), with labels that cycle through the classes from 4."""
    images = np.stack([np.full((32, 32, 3), i, dtype=np.uint8) for i in range(30)])
    labels = [(i + 4) % 10 for i in range(30)]
    return images, labels


def loader(data):
    return lambda root: data


def test_the_class_names_are_the_ones_the_demo_uses():
    assert [name.lower() for name in app.LABELS] == list(me.CLASSES)


def test_the_first_image_of_each_class_is_picked(data):
    first = me.first_per_class(*data)
    assert sorted(first) == list(range(10))
    # class c first appears at index (c - 4) % 10, and that image holds its own index as grey level
    for c, image in first.items():
        assert image.shape == (32, 32, 3) and int(image[0, 0, 0]) == (c - 4) % 10


def test_files_are_named_by_class_number_and_name(data, tmp_path):
    written = me.write_examples(me.first_per_class(*data), str(tmp_path))
    assert written == ["00_airplane.png", "01_automobile.png", "02_bird.png", "03_cat.png", "04_deer.png",
                       "05_dog.png", "06_frog.png", "07_horse.png", "08_ship.png", "09_truck.png"]
    image = Image.open(tmp_path / "03_cat.png")
    assert image.size == (32, 32) and image.mode == "RGB"
    assert int(np.asarray(image)[0, 0, 0]) == (3 - 4) % 10  # the first cat of the made-up set is image 9


def test_existing_files_are_kept_unless_forced(data, tmp_path):
    samples = me.first_per_class(*data)
    me.write_examples({3: samples[3]}, str(tmp_path))
    Image.fromarray(np.full((32, 32, 3), 99, dtype=np.uint8)).save(tmp_path / "03_cat.png")
    assert me.write_examples(samples, str(tmp_path)) == [me.file_name(c) for c in range(10) if c != 3]
    assert int(np.asarray(Image.open(tmp_path / "03_cat.png"))[0, 0, 0]) == 99
    assert me.write_examples(samples, str(tmp_path), force=True)[3] == "03_cat.png"
    assert int(np.asarray(Image.open(tmp_path / "03_cat.png"))[0, 0, 0]) == 9


def test_check_accepts_matching_files_and_names_the_ones_that_differ(data, tmp_path):
    samples = me.first_per_class(*data)
    me.write_examples(samples, str(tmp_path))
    assert me.check_examples(samples, str(tmp_path)) == []

    Image.fromarray(np.full((32, 32, 3), 99, dtype=np.uint8)).save(tmp_path / "05_dog.png")
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(tmp_path / "06_frog.png")
    Image.fromarray(samples[0]).save(tmp_path / "my_photo.png")
    (tmp_path / "notes.txt").write_text("not a picture")
    problems = me.check_examples(samples, str(tmp_path))
    assert len(problems) == 3
    assert any(p.startswith("05_dog.png") and "differs" in p for p in problems)
    assert any(p.startswith("06_frog.png") and "16x16" in p for p in problems)
    assert any(p.startswith("my_photo.png") and "not named" in p for p in problems)


def test_check_on_a_missing_folder_has_nothing_to_complain_about(data, tmp_path):
    assert me.check_examples(me.first_per_class(*data), str(tmp_path / "nothing")) == []


def test_the_command_writes_then_checks(data, tmp_path, capsys):
    out = str(tmp_path / "examples")
    assert me.main(["--out", out], loader=loader(data)) == 0
    assert len(os.listdir(out)) == 10
    assert "Wrote 10 file(s)" in capsys.readouterr().out
    assert me.main(["--out", out], loader=loader(data)) == 0  # nothing new the second time
    assert "nothing new" in capsys.readouterr().out
    assert me.main(["--out", out, "--check"], loader=loader(data)) == 0
    assert "10 of 10 files match" in capsys.readouterr().out
    Image.fromarray(np.full((32, 32, 3), 99, dtype=np.uint8)).save(os.path.join(out, "02_bird.png"))
    assert me.main(["--out", out, "--check"], loader=loader(data)) == 1
    report = capsys.readouterr().out
    assert "02_bird.png" in report and "9 of 10 files match" in report
