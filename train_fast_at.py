"""Train a PreAct ResNet-18 on CIFAR-10 with fast adversarial training and keep the best checkpoint.

    python train_fast_at.py                                      # FGSM from a random start, 15 epochs, eps = 8/255
    python train_fast_at.py --epochs 1 --max-train-images 5000   # a quick check that everything runs
    python train_fast_at.py --method pgd                         # PGD adversarial training, for comparison (much slower)

Settings follow Wong, Rice and Kolter (2020), "Fast is better than free": FGSM from a random start with step
1.25 * eps, batch 128, SGD with momentum 0.9 and weight decay 5e-4, a cyclic learning rate (up to --lr-max, then down
to 0) and mixed precision on a GPU. It needs a GPU: on a CPU one epoch takes hours.

Catastrophic overfitting (robust accuracy suddenly falling to about 0) is watched for: after every epoch the model is
attacked with PGD-10 on --monitor images that were taken out of the training set, the checkpoint with the best such
accuracy is the one that is kept, and training stops when that accuracy has fallen to less than half of its best value.
The CIFAR-10 test set is only used once, at the very end, after the checkpoint is chosen.

Writes the checkpoint to --out (default models/fgsm_rs_preact_resnet18.pt, or models/pgd_preact_resnet18.pt for
--method pgd) and a log next to it (..._log.json).
Then run evaluate.py for the AutoAttack table.
"""
import argparse
import json
import os
import tempfile
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F

import fast_at

COLLAPSE_FACTOR = 0.5  # stop when the monitor PGD accuracy is below this share of its best value ...
COLLAPSE_FLOOR = 0.15  # ... once that best value is at least this high (a model that has learned nothing has not collapsed)


def lr_at(t, epochs, lr_max, peak=0.4):
    """Cyclic learning rate at training time t (in epochs, fractions allowed): 0 -> lr_max at `peak` of the run -> 0."""
    return float(np.interp(t, [0.0, peak * epochs, float(epochs)], [0.0, lr_max, 0.0]))


def has_collapsed(history, factor=COLLAPSE_FACTOR, floor=COLLAPSE_FLOOR):
    """Has the last value of the monitor accuracy history fallen below `factor` of the best earlier one?"""
    if len(history) < 2:
        return False
    best = max(history[:-1])
    return best >= floor and history[-1] < factor * best


def augment(x):
    """Random crop (zero padding 4) and horizontal flip of a batch of images, done on whatever device x is on."""
    n = len(x)
    padded = F.pad(x, (4, 4, 4, 4))
    rows0 = torch.randint(0, 9, (n,), device=x.device)
    cols0 = torch.randint(0, 9, (n,), device=x.device)
    span = torch.arange(32, device=x.device)
    rows = (rows0[:, None] + span)[:, :, None]
    cols = (cols0[:, None] + span)[:, None, :]
    cropped = padded[torch.arange(n, device=x.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped).contiguous()


def load_cifar10(data_dir):
    """CIFAR-10 as uint8 tensors (N, 3, 32, 32) and int64 labels: train images, train labels, test images, test labels."""
    from torchvision.datasets import CIFAR10  # imported here: the download needs network

    train, test = CIFAR10(data_dir, train=True, download=True), CIFAR10(data_dir, train=False, download=True)

    def images(array):
        return torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).contiguous()

    return (images(train.data), torch.tensor(train.targets), images(test.data), torch.tensor(test.targets))


def split_monitor(n, monitor, seed):
    """Indices of the training images and of the `monitor` images that are kept out of training (same split for a seed)."""
    order = np.random.default_rng(seed).permutation(n)
    return order[monitor:], order[:monitor]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["fgsm-rs", "pgd"], default="fgsm-rs", help="how the training images are attacked")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-max", type=float, default=0.2, help="peak of the cyclic learning rate")
    ap.add_argument("--peak", type=float, default=0.4, help="where the learning rate peaks, as a share of the epochs")
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--eps", type=float, default=8, help="Linf budget in 1/255 (default 8)")
    ap.add_argument("--alpha", type=float, default=None, help="attack step in 1/255 (default: 1.25 * eps for fgsm-rs, 2 for pgd)")
    ap.add_argument("--pgd-steps", type=int, default=7, help="steps of the pgd training attack")
    ap.add_argument("--monitor", type=int, default=1000, help="training images kept out of training to watch PGD accuracy")
    ap.add_argument("--max-train-images", type=int, default=None, help="use only this many training images (quick checks)")
    ap.add_argument("--width", type=int, default=64, help="channels of the first stage (64 is PreAct ResNet-18)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true", help="no mixed precision (it is only used on a GPU anyway)")
    ap.add_argument("--no-final-eval", action="store_true", help="skip the quick test-set check at the end")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default=None, help="checkpoint file (default: models/fgsm_rs_preact_resnet18.pt, or "
                    "models/pgd_preact_resnet18.pt for --method pgd; MODEL_DIR instead of models/ if it is set). One file "
                    "per run: two runs that write the same file replace each other's checkpoint and log")
    args = ap.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.monitor < 1:
        ap.error("--epochs, --batch-size and --monitor must be at least 1")
    if not 1 <= args.width <= fast_at.MAX_WIDTH:
        ap.error(f"--width must be from 1 to {fast_at.MAX_WIDTH} (a wider network could not be loaded again)")
    if args.max_train_images is not None and args.max_train_images < args.batch_size:
        ap.error("--max-train-images must be at least --batch-size: a smaller training set has no whole batch")
    if args.alpha is None:
        args.alpha = 1.25 * args.eps if args.method == "fgsm-rs" else 2.0
    if args.out is None:
        args.out = os.path.join(os.environ.get("MODEL_DIR", "./models"), fast_at.OWN_MODELS[args.method][1])
    return args


def train_epoch(model, optimizer, x_train, y_train, epoch, args, amp, eps, alpha, attack_steps):
    """One pass over the training images. Returns the mean loss and accuracy on the adversarial images it trained on."""
    model.train()
    device = x_train.device
    batches = len(x_train) // args.batch_size
    if batches == 0:  # the mean loss below would divide by zero
        raise ValueError(f"{len(x_train)} training images are fewer than one batch of {args.batch_size}")
    order = torch.randperm(len(x_train), device=device)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    for i in range(batches):
        index = order[i * args.batch_size:(i + 1) * args.batch_size]
        x, y = augment(x_train[index].float() / 255), y_train[index]
        lr = lr_at(epoch + (i + 1) / batches, args.epochs, args.lr_max, args.peak)
        for group in optimizer.param_groups:
            group["lr"] = lr
        adv = fast_at.perturb(model, x, y, eps, alpha, attack_steps, amp)
        with amp.autocast():
            out = model(adv)
            loss = F.cross_entropy(out, y)
        optimizer.zero_grad(set_to_none=True)
        amp.backward_and_step(loss, optimizer)
        loss_sum += loss.detach().float() * len(y)
        correct += (out.argmax(1) == y).sum()
    seen = batches * args.batch_size
    return float(loss_sum) / seen, float(correct) / seen


def write_json_atomically(path, data):
    """Write `data` as JSON in one step: the earlier file stays until the new one is complete (a stopped run never
    leaves half a file)."""
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def evaluate_monitor(model, x, y, eps, amp):
    """(clean accuracy, PGD-10 accuracy) on the images that were kept out of training."""
    model.eval()
    clean = fast_at.correct_clean(model, x, y, amp).float().mean().item()
    pgd = fast_at.correct_under_pgd(model, x, y, eps, eps / 4, 10, 1, amp).float().mean().item()
    return clean, pgd


def run(args, data=None):
    """Train as `args` say (see parse_args). `data` = (train images, train labels, test images, test labels) as from
    load_cifar10; by default CIFAR-10 is read from --data-dir. Returns the log, a dict that is also written to disk."""
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        print("WARNING: no GPU found. On a CPU an epoch takes hours; use a GPU (Colab: Runtime > Change runtime type).")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x_all, y_all, x_test, y_test = data if data is not None else load_cifar10(args.data_dir)
    keep, monitor = split_monitor(len(x_all), min(args.monitor, len(x_all) // 2), args.seed)
    if args.max_train_images:
        keep = keep[:args.max_train_images]
    x_train, y_train = x_all[keep].to(device), y_all[keep].to(device)
    x_mon, y_mon = x_all[monitor].to(device).float() / 255, y_all[monitor].to(device)
    if len(x_train) < args.batch_size:  # an epoch would have no batch at all: nothing would be trained
        raise ValueError(f"only {len(x_train)} training images are left ({len(x_mon)} are kept out to watch PGD accuracy), "
                         f"fewer than one batch of {args.batch_size}: lower --batch-size or --monitor")

    eps, alpha = args.eps / 255, args.alpha / 255
    attack_steps = 1 if args.method == "fgsm-rs" else args.pgd_steps
    amp = fast_at.Amp(device, not args.no_amp)
    model = fast_at.preact_resnet18(width=args.width).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9, weight_decay=args.weight_decay)
    print(f"{args.method}: {len(x_train)} training images, {len(x_mon)} kept out to watch PGD accuracy | "
          f"eps {args.eps:g}/255, step {args.alpha:g}/255, {args.epochs} epochs | device {device} | "
          f"mixed precision {'on' if amp.enabled else 'off'}", flush=True)

    # run_id is written to the log and into every checkpoint of this run, so a log that was left by another run (or by an
    # earlier one that stopped) can be told from the one that belongs to a checkpoint
    log = {"run_id": uuid.uuid4().hex[:12], "args": {k: v for k, v in vars(args).items()}, "epochs": [],
           "best_epoch": None, "stopped": None}
    best, best_state, history = -1.0, None, []
    for epoch in range(args.epochs):
        started = time.time()
        loss, adv_acc = train_epoch(model, optimizer, x_train, y_train, epoch, args, amp, eps, alpha, attack_steps)
        clean, pgd = evaluate_monitor(model, x_mon, y_mon, eps, amp)
        history.append(pgd)
        row = {"epoch": epoch + 1, "train_loss": loss, "train_adv_accuracy": adv_acc, "monitor_clean": clean,
               "monitor_pgd10": pgd, "seconds": time.time() - started}
        log["epochs"].append(row)
        print(f"epoch {epoch + 1:2d}/{args.epochs} | train loss {loss:.3f}, adversarial acc {adv_acc:.1%} | held-out: "
              f"clean {clean:.1%}, PGD-10 {pgd:.1%} | {row['seconds']:.0f} s", flush=True)
        if pgd > best:
            best, log["best_epoch"] = pgd, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            fast_at.save_checkpoint(model, args.out, {"run_id": log["run_id"], "method": args.method, "epoch": epoch + 1,
                                                      "monitor_pgd10": pgd})
        if has_collapsed(history):
            log["stopped"] = (f"catastrophic overfitting at epoch {epoch + 1}: held-out PGD-10 accuracy {pgd:.1%} "
                              f"after {best:.1%}; the checkpoint of epoch {log['best_epoch']} is kept")
            print("STOP:", log["stopped"], flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    # the saved file holds the best epoch; write it once more with the final numbers in its notes
    meta = {"run_id": log["run_id"], "method": args.method, "epochs_run": len(log["epochs"]), "epochs_planned": args.epochs,
            "best_epoch": log["best_epoch"], "monitor_pgd10": best, "eps_255": args.eps, "alpha_255": args.alpha,
            "seed": args.seed, "training_images": len(x_train)}
    if not args.no_final_eval:
        x_t, y_t = x_test.to(device).float() / 255, y_test.to(device)
        n_pgd = min(1000, len(x_t))
        clean = fast_at.correct_clean(model, x_t, y_t, amp).float().mean().item()
        pgd = fast_at.correct_under_pgd(model, x_t[:n_pgd], y_t[:n_pgd], eps, 2 / 255, 20, 1, amp).float().mean().item()
        log["test"] = {"clean_accuracy": clean, "clean_images": len(x_t), "pgd20_accuracy": pgd, "pgd20_images": n_pgd}
        meta["test_clean"], meta["test_pgd20"] = clean, pgd
        print(f"test set: clean {clean:.2%} on {len(x_t)} images, PGD-20 (1 restart) {pgd:.2%} on the first {n_pgd}. "
              "This is a quick check: run evaluate.py for the AutoAttack table.", flush=True)
    fast_at.save_checkpoint(model, args.out, meta)
    log_path = os.path.splitext(args.out)[0] + "_log.json"
    write_json_atomically(log_path, log)
    print(f"Saved {args.out} and {log_path}", flush=True)
    return log


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
