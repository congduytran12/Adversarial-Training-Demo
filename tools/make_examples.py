"""Write the CIFAR-10 pictures that the demo offers as examples into examples/.

    python tools/make_examples.py           # add the classes that have no file yet
    python tools/make_examples.py --check   # compare the official files with the official CIFAR-10 test set
    python tools/make_examples.py --force   # write every file again

Each file is the first test image of its class, at the original 32x32 size, and is named
<class number>_<class name>.png (for example 03_cat.png). The first run downloads CIFAR-10 into ./data
with torchvision (about 170 MB, not committed). Other PNG files in the folder are your own examples: the demo
offers them too, and --check leaves them alone.
"""
import argparse
import os

import numpy as np
from PIL import Image

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


def file_name(class_index):
    return f"{class_index:02d}_{CLASSES[class_index]}.png"


OFFICIAL = {file_name(i): i for i in range(len(CLASSES))}  # the file names this tool writes -> class number


def png_names(folder):
    """The PNG files in a folder, in name order ([] if there is no such folder)."""
    if not os.path.isdir(folder):
        return []
    return sorted(name for name in os.listdir(folder) if name.lower().endswith(".png"))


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
    """Save one PNG per class; files that exist are kept unless force is set. Returns the names written.

    Each picture is saved under a temporary name and moved into place when it is complete, so a save that fails
    halfway never leaves a broken file that a later run would keep because it exists.
    """
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for class_index in sorted(samples):
        path = os.path.join(out_dir, file_name(class_index))
        if force or not os.path.exists(path):
            temporary = path + ".tmp"
            try:
                Image.fromarray(samples[class_index]).save(temporary, format="PNG")
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.remove(temporary)
            written.append(os.path.basename(path))
    return written


def check_examples(samples, out_dir):
    """Describe every official file in out_dir that is not the first test image of its class (empty if all match).

    Official files are the ones named like those that write_examples makes. Any other PNG is a picture of the user's
    own, which the demo offers as well: it is not compared with anything and is never a problem.
    """
    problems = []
    for name in png_names(out_dir):
        if name not in OFFICIAL:
            continue
        try:
            with Image.open(os.path.join(out_dir, name)) as image:
                pixels = np.asarray(image.convert("RGB"))
        except (OSError, SyntaxError, ValueError) as error:  # PIL raises one of these for a damaged or fake PNG
            problems.append(f"{name}: cannot be read as a picture ({error})")
            continue
        if pixels.shape != (32, 32, 3):
            problems.append(f"{name}: size is {pixels.shape[1]}x{pixels.shape[0]}, not 32x32")
        elif not np.array_equal(pixels, samples[OFFICIAL[name]]):
            problems.append(f"{name}: differs from the first {CLASSES[OFFICIAL[name]]} image of the test set")
    return problems


def main(argv=None, loader=load_cifar10_test):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder for the images (default: examples/)")
    parser.add_argument("--data", default="data", help="where CIFAR-10 is downloaded (default: ./data)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only compare the official files with the test set")
    mode.add_argument("--force", action="store_true", help="write every file again")
    args = parser.parse_args(argv)

    images, labels = loader(args.data)
    samples = first_per_class(images, labels)
    if args.check:
        problems = check_examples(samples, args.out)
        for problem in problems:
            print(problem)
        names = png_names(args.out)
        official = [name for name in names if name in OFFICIAL]
        own = len(names) - len(official)
        print(f"{len(official) - len(problems)} of {len(official)} official files match the CIFAR-10 test set."
              + (f" {own} other PNG file(s) were not compared." if own else ""))
        return 1 if problems else 0
    written = write_examples(samples, args.out, force=args.force)
    print(f"Wrote {len(written)} file(s) to {args.out}: {', '.join(written) or 'nothing new'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
