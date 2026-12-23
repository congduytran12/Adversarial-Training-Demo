"""Write the CIFAR-10 pictures that the demo offers as examples into examples/.

    python tools/make_examples.py           # add the classes that have no file yet
    python tools/make_examples.py --check   # compare the files with the official CIFAR-10 test set
    python tools/make_examples.py --force   # write every file again

Each file is the first test image of its class, at the original 32x32 size, and is named
<class number>_<class name>.png (for example 03_cat.png). The first run downloads CIFAR-10 into ./data
with torchvision (about 170 MB, not committed).
"""
import argparse
import os

import numpy as np
from PIL import Image

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


def file_name(class_index):
    return f"{class_index:02d}_{CLASSES[class_index]}.png"


def first_per_class(images, labels):
    """{class number: the first image with that label}."""
    first = {}
    for image, label in zip(images, labels):
        first.setdefault(int(label), np.asarray(image, dtype=np.uint8))
    return first


def load_cifar10_test(root="data"):
    """The 10,000 CIFAR-10 test images as a uint8 array (N, 32, 32, 3), and their labels."""
    from torchvision.datasets import CIFAR10  # imported here: heavy, and the download needs network

    dataset = CIFAR10(root=root, train=False, download=True)
    return dataset.data, dataset.targets


def write_examples(samples, out_dir, force=False):
    """Save one PNG per class; files that exist are kept unless force is set. Returns the names written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for class_index in sorted(samples):
        path = os.path.join(out_dir, file_name(class_index))
        if force or not os.path.exists(path):
            Image.fromarray(samples[class_index]).save(path)
            written.append(os.path.basename(path))
    return written


def check_examples(samples, out_dir):
    """Describe every file in out_dir that is not the official first test image of its class (empty if all match)."""
    problems = []
    names = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
    expected = {file_name(i): i for i in range(len(CLASSES))}
    for name in names:
        if not name.lower().endswith(".png"):
            continue
        if name not in expected:
            problems.append(f"{name}: not named like <class number>_<class name>.png")
            continue
        pixels = np.asarray(Image.open(os.path.join(out_dir, name)).convert("RGB"))
        if pixels.shape != (32, 32, 3):
            problems.append(f"{name}: size is {pixels.shape[1]}x{pixels.shape[0]}, not 32x32")
        elif not np.array_equal(pixels, samples[expected[name]]):
            problems.append(f"{name}: differs from the first {CLASSES[expected[name]]} image of the test set")
    return problems


def main(argv=None, loader=load_cifar10_test):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder for the images (default: examples/)")
    parser.add_argument("--data", default="data", help="where CIFAR-10 is downloaded (default: ./data)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only compare the existing files with the test set")
    mode.add_argument("--force", action="store_true", help="write every file again")
    args = parser.parse_args(argv)

    images, labels = loader(args.data)
    samples = first_per_class(images, labels)
    if args.check:
        problems = check_examples(samples, args.out)
        for problem in problems:
            print(problem)
        present = [n for n in os.listdir(args.out) if n.lower().endswith(".png")] if os.path.isdir(args.out) else []
        print(f"{len(present) - len(problems)} of {len(present)} files match the CIFAR-10 test set.")
        return 1 if problems else 0
    written = write_examples(samples, args.out, force=args.force)
    print(f"Wrote {len(written)} file(s) to {args.out}: {', '.join(written) or 'nothing new'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
