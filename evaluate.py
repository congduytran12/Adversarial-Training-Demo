"""Clean and robust accuracy of the standard and the robust models on CIFAR-10 test images.

    python evaluate.py                       # 1000 images, eps = 8/255, every model and attack (slow)
    python evaluate.py --n 100 --models "Standard,Bartoldson2024 WRN-82-8" --attacks FGSM,APGD-CE
    python evaluate.py --n 100 --batch-size 8          # smaller batches if the GPU runs out of memory

Each (model, attack) result is saved as soon as it is done (one file in --out), so a stopped run
continues where it stopped. At the end a table is written to evaluation_result.csv and
evaluation_result.md. "Worst case" is the share of images that every attack that was run fails to
fool, which is the number that matters for robustness.

Attacks are applied to the model that is being evaluated (white-box), with the Linf threat model.
The models that train_fast_at.py wrote into --model-dir (models/fgsm_rs_preact_resnet18.pt, models/pgd_preact_resnet18.pt)
are part of the table too. Their weights are read from --model-dir only: OWN_MODEL_URL is for the demo, so copy the file
there first. The results of such a model are filed under the SHA-256 of its weights file, so after training again (the file
now holds other weights) the old results are not reused and the model is evaluated afresh.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import fast_at

MODELS = {
    "Standard": "Standard",
    "Bartoldson2024 WRN-94-16": "Bartoldson2024Adversarial_WRN-94-16",
    "Amini2024 MeanSparse WRN-94-16": "Amini2024MeanSparse_S-WRN-94-16",
    "Bartoldson2024 WRN-82-8": "Bartoldson2024Adversarial_WRN-82-8",
}
OWN = {name: file_name for name, file_name in fast_at.OWN_MODELS.values()}  # models from train_fast_at.py: file in --model-dir
ATTACKS = {
    "FGSM": "fgsm",
    "APGD-CE": "apgd-ce",
    "APGD-DLR": "apgd-dlr",
    "FAB": "fab",
    "Square": "square",
    "APGD-T": "apgd-t",
    "FAB-T": "fab-t",
}
WORST = "Worst case"


def fgsm_attack(model, images, labels, epsilon):
    """One gradient-sign step of size epsilon, clipped to the valid image range."""
    x = images.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), labels)
    grad, = torch.autograd.grad(loss, x)
    return (x + epsilon * grad.sign()).clamp(0, 1).detach()


def attack_batch(model, x, y, attack, epsilon, device):
    if attack == "fgsm":
        return fgsm_attack(model, x, y, epsilon)
    from autoattack import AutoAttack  # imported here: only the AutoAttack methods need it

    adversary = AutoAttack(model, norm="Linf", eps=epsilon, version="custom", attacks_to_run=[attack],
                           seed=0, verbose=False, device=device)
    return adversary.run_standard_evaluation(x, y, bs=len(x))


@torch.no_grad()
def _is_correct(model, x, y):
    return (model(x).argmax(1) == y).cpu().numpy()


def correct_mask(model, x, y, attack, epsilon, batch_size, device):
    """Boolean array: is each image still classified correctly (attack=None: without any attack)?"""
    model.eval()
    parts = []
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size].to(device), y[start:start + batch_size].to(device)
        if attack is not None:
            xb = attack_batch(model, xb, yb, attack, epsilon, device)
        parts.append(_is_correct(model, xb, yb))
        if device == "cuda":
            torch.cuda.empty_cache()
    return np.concatenate(parts)


def _path(out, model_name, attack_name, version=None):
    """File of one result. `version` identifies the weights (a model whose weights can change, such as the models of
    train_fast_at.py); a result is only found again for the same version."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
    tag = f"@{version}" if version else ""
    return os.path.join(out, f"{safe}{tag}__{attack_name}.npy")


def own_versions(model_names, model_dir):
    """{name: version} for the models from train_fast_at.py among `model_names`: the start of the SHA-256 of the weights
    file ('missing' if the file is not in model_dir). The RobustBench models have fixed weights and no version."""
    versions = {}
    for name in model_names:
        if name in OWN:
            path = os.path.join(model_dir, OWN[name])
            versions[name] = fast_at.sha256_of(path)[:12] if os.path.exists(path) else "missing"
    return versions


def run_evaluation(model_names, attack_names, x, y, epsilon, batch_size, out, device, load_model_fn, log=print,
                   versions=None):
    """Evaluate every model on the clean images and on each attack, saving each result as it finishes.

    versions: {model name: version of its weights}, see _path; the results of another version are not reused."""
    versions = versions or {}
    os.makedirs(out, exist_ok=True)
    for model_name in model_names:
        version = versions.get(model_name)
        todo = [a for a in ["Clean"] + list(attack_names) if not os.path.exists(_path(out, model_name, a, version))]
        if not todo:
            log(f"{model_name}: all done already")
            continue
        try:
            model = load_model_fn(model_name).to(device).eval()
        except Exception as e:  # missing weights, no network, out of memory
            log(f"{model_name}: could not load ({e})")
            continue
        for attack_name in todo:
            start = time.time()
            attack = None if attack_name == "Clean" else ATTACKS[attack_name]
            try:
                mask = correct_mask(model, x, y, attack, epsilon, batch_size, device)
            except Exception as e:
                log(f"{model_name} / {attack_name}: failed ({type(e).__name__}: {e})")
                if device == "cuda":
                    torch.cuda.empty_cache()
                continue
            np.save(_path(out, model_name, attack_name, version), mask)
            log(f"{model_name} / {attack_name}: {100 * mask.mean():.2f}%  ({time.time() - start:.0f} s)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def build_table(model_names, attack_names, out, versions=None):
    """Rows of accuracies in percent. A missing result is None; Worst case uses the attacks that exist."""
    versions = versions or {}
    rows = []
    for model_name in model_names:
        row = {"Model": model_name}
        masks = []
        for name in ["Clean"] + list(attack_names):
            path = _path(out, model_name, name, versions.get(model_name))
            mask = np.load(path) if os.path.exists(path) else None
            row[name] = None if mask is None else float(100 * mask.mean())
            if mask is not None and name != "Clean":
                masks.append(mask)
        row[WORST] = float(100 * np.logical_and.reduce(masks).mean()) if masks else None
        row["_complete"] = len(masks) == len(attack_names)
        rows.append(row)
    return rows


def write_table(rows, attack_names, n, epsilon, csv_path="evaluation_result.csv", md_path="evaluation_result.md"):
    columns = ["Model", "Clean"] + list(attack_names) + [WORST]
    fmt = lambda v: "N/A" if v is None else f"{v:.2f}"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([r["Model"]] + [fmt(r[c]) for c in columns[1:]])
    lines = [f"Accuracy (%) on the first {n} CIFAR-10 test images, Linf eps = {epsilon * 255:g}/255, white-box attacks.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join([r["Model"]] + [fmt(r[c]) for c in columns[1:]]) + " |")
    if not all(r["_complete"] for r in rows):
        lines += ["", "Some attacks did not run, so Worst case covers only the attacks shown."]
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def parse_names(text, allowed, what):
    if not text:
        return list(allowed)
    names = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise SystemExit(f"Unknown {what}: {unknown}. Choose from: {list(allowed)}")
    return names


def choose_models(text, model_dir):
    """The models to evaluate: the ones named in `text`, or by default the RobustBench models plus the ones from
    train_fast_at.py whose weights file is in model_dir."""
    if text:
        return parse_names(text, {**MODELS, **OWN}, "model")
    return list(MODELS) + list(fast_at.own_models_in(model_dir))


def load_own_model(name, model_dir):
    """The model of train_fast_at.py called `name`, from its weights file in model_dir (OWN_MODEL_URL is not used here)."""
    path = os.path.join(model_dir, OWN[name])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist: evaluate.py reads the weights from --model-dir only "
                                "(OWN_MODEL_URL is used by the demo), so put the file there")
    return fast_at.load_checkpoint(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="number of CIFAR-10 test images (default 1000)")
    ap.add_argument("--eps", type=float, default=8, help="Linf budget in units of 1/255 (default 8)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--models", help="comma-separated names, default all: " + ", ".join(MODELS) + "; the models of "
                    "train_fast_at.py (" + ", ".join(OWN) + ") are included by default when their weights are in --model-dir")
    ap.add_argument("--attacks", help="comma-separated names, default all: " + ", ".join(ATTACKS))
    ap.add_argument("--out", default="evaluation_runs", help="folder for per-result files (resume)")
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "./models"))
    ap.add_argument("--data-dir", default="./data")
    args = ap.parse_args(argv)

    model_names = choose_models(args.models, args.model_dir)
    attack_names = parse_names(args.attacks, ATTACKS, "attack")
    epsilon = args.eps / 255
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU (this will be very slow)'}")

    from robustbench.data import load_cifar10
    from robustbench.utils import load_model

    def load(name):
        if name in OWN:
            return load_own_model(name, args.model_dir)
        return load_model(model_name=MODELS[name], model_dir=args.model_dir, dataset="cifar10", threat_model="Linf")

    x, y = load_cifar10(n_examples=args.n, data_dir=args.data_dir)
    out = os.path.join(args.out, f"n{args.n}_eps{args.eps:g}")
    versions = own_versions(model_names, args.model_dir)  # results are filed under the weights they were measured on
    run_evaluation(model_names, attack_names, x, y, epsilon, args.batch_size, out, device, load, versions=versions)
    rows = build_table(model_names, attack_names, out, versions)
    print("\n" + write_table(rows, attack_names, args.n, epsilon))
    print("\nWritten: evaluation_result.csv, evaluation_result.md")


if __name__ == "__main__":
    main()
