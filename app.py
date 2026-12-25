"""Gradio demo: standard vs. adversarially trained CIFAR-10 models under attack (RobustBench)."""
import os

try:
    import spaces  # Hugging Face ZeroGPU; must be imported before torch
    gpu = spaces.GPU(duration=120)
except ImportError:  # local runs and Docker
    def gpu(fn):
        return fn

import gradio as gr
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import fast_at

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = os.environ.get("MODEL_DIR", "./models")  # RobustBench downloads weights here
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")  # CIFAR-10 sample images (PNG)
DISPLAY_SIZE = 256  # images are 32x32; they are shown enlarged with nearest-neighbour

LABELS = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]

MODEL_CHOICES = {
    "Bartoldson2024 WRN-94-16": "Bartoldson2024Adversarial_WRN-94-16",
    "Amini2024 MeanSparse WRN-94-16": "Amini2024MeanSparse_S-WRN-94-16",
    "Bartoldson2024 WRN-82-8": "Bartoldson2024Adversarial_WRN-82-8",
}

ATTACK_CHOICES = {
    "FGSM (Fast)": "fgsm",
    "APGD-CE (Strong)": "apgd-ce",
    "APGD-DLR": "apgd-dlr",
    "FAB": "fab",
    "Square": "square",
    "APGD-T (Targeted)": "apgd-t",
    "FAB-T (Targeted)": "fab-t",
}

DEFAULT_ATTACK = "FGSM (Fast)"

TARGET_STANDARD = "Standard model (then test on the robust model: transfer attack)"
TARGET_ROBUST = "Selected robust model (white-box: strongest test)"

# Attack strength is counted in 1/255 steps, the size of one pixel level; the attacks themselves work on a 0-1 scale.
EPSILON_SCALE = 255
DEFAULT_EPSILON_255 = 8  # the usual CIFAR-10 Linf budget (8/255 = 0.031)
MAX_EPSILON_255 = 26  # about 0.1, where the old 0-0.1 slider ended

CURVE_EPSILONS_255 = (0, 1, 2, 4, 6, 8, 12, 16)

# The models trained with train_fast_at.py are offered as more robust models once their weights file is in MODEL_DIR.
# The FGSM-RS one is also offered when OWN_MODEL_URL (an https address; OWN_MODEL_SHA256 optionally checks the file)
# says where to fetch it from.
OWN_PREFIX = "own:"  # load_cifar_model names for these models are OWN_PREFIX + file name; RobustBench names have no "own:"
OWN_MODEL = OWN_PREFIX + fast_at.WEIGHTS_FILE

_MODELS = {}


def own_model_available():
    """Is the FGSM-RS model there, or fetchable? (The other own models are only ever read from MODEL_DIR.)"""
    return os.path.exists(os.path.join(MODEL_DIR, fast_at.WEIGHTS_FILE)) or bool(os.environ.get("OWN_MODEL_URL"))


def model_choices():
    """{name in the menu: name for load_cifar_model}: the RobustBench models, plus the models trained here that are there."""
    choices = dict(MODEL_CHOICES)
    present = fast_at.own_models_in(MODEL_DIR)
    for name, file_name in fast_at.OWN_MODELS.values():
        if name in present or (file_name == fast_at.WEIGHTS_FILE and own_model_available()):
            choices[name] = OWN_PREFIX + file_name
    return choices


def load_own_model(file_name):
    """A model trained here, from MODEL_DIR. The main one (fgsm_rs_preact_resnet18.pt) is fetched from OWN_MODEL_URL when the
    file is missing, and OWN_MODEL_SHA256 has to match that file whether it was fetched or was there already (both
    variables describe this one file, so the other models are read as they are). A download is put in place only after it
    has the right hash and loads as a checkpoint, so a bad address cannot leave a file behind that blocks the next try."""
    path = os.path.join(MODEL_DIR, file_name)
    main_file = file_name == fast_at.WEIGHTS_FILE
    expected = os.environ.get("OWN_MODEL_SHA256") if main_file else None
    if not os.path.exists(path):
        url = os.environ.get("OWN_MODEL_URL") if main_file else None
        if not url:
            hint = "OWN_MODEL_URL is not set" if main_file else f"OWN_MODEL_URL can only fetch {fast_at.WEIGHTS_FILE}"
            raise FileNotFoundError(f"{path} is missing and {hint}")
        print(f"Fetching the weights {file_name}...")
        fast_at.download_weights(url, path, expected, validate=fast_at.load_checkpoint)
    elif expected:
        fast_at.check_sha256(path, expected)
    return fast_at.load_checkpoint(path)


def file_stamp(path):
    """(size, modification time) of a file, which change when the file is replaced; None if there is no such file."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_size, status.st_mtime_ns


def load_cifar_model(name):
    """Load (and cache) a CIFAR-10 Linf model: a RobustBench one (weights download on first use) or one trained here.

    A model trained here is cached together with the stamp of its weights file: when train_fast_at.py or a new download
    replaces the file, the next call loads the new weights instead of the ones that the process had read before."""
    own_path = os.path.join(MODEL_DIR, name[len(OWN_PREFIX):]) if name.startswith(OWN_PREFIX) else None
    stamp = file_stamp(own_path) if own_path else None
    if name in _MODELS and _MODELS[name][0] == stamp:
        return _MODELS[name][1]
    if own_path:
        print(f"Loading {name[len(OWN_PREFIX):]}...")
        model = load_own_model(name[len(OWN_PREFIX):])
        stamp = stamp or file_stamp(own_path)  # a file that was not there before has just been fetched
    else:
        from robustbench.utils import load_model  # imported lazily: heavy and needs network
        print(f"Loading {name}...")
        model = load_model(model_name=name, model_dir=MODEL_DIR, dataset="cifar10", threat_model="Linf")
    _MODELS[name] = (stamp, model.to(DEVICE).eval())
    return _MODELS[name][1]


def preprocess(image):
    """PIL image -> 1x3x32x32 tensor in [0, 1]."""
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    return transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)


def fgsm_attack(model, image_tensor, labels, epsilon):
    """Fast Gradient Sign Method: x_adv = clip(x + eps * sign(grad_x loss))."""
    if epsilon == 0:
        return image_tensor.detach()
    x = image_tensor.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), labels)
    model.zero_grad()
    loss.backward()
    return torch.clamp(x + epsilon * x.grad.sign(), 0, 1).detach()


def autoattack_attack(model, image_tensor, labels, epsilon, attack_type):
    from autoattack import AutoAttack  # imported lazily
    adversary = AutoAttack(model, norm="Linf", eps=epsilon, version="custom", verbose=False, device=DEVICE)
    adversary.attacks_to_run = [attack_type]
    return adversary.run_standard_evaluation(image_tensor, labels, bs=1)


def get_prediction(model, tensor):
    """Return a {label: probability} dict for the Gradio Label component."""
    with torch.no_grad():
        probs = F.softmax(model(tensor)[0], dim=0)
    return {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}


def amplify_noise(clean_tensor, adv_tensor, gain=50):
    # Signed and centred on grey: lighter where the attack added, darker where it removed.
    noise = torch.clamp(0.5 + (adv_tensor - clean_tensor) * gain, 0, 1)
    return transforms.ToPILImage()(noise.squeeze().cpu())


def enlarge(img):
    return img.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)


def top_label(probs):
    label = max(probs, key=probs.get)
    return label, probs[label]


TARGET_NOTES = {
    TARGET_ROBUST: "The attack was computed on the **robust model** (white-box). The standard model only sees the "
                   "finished image, so its line shows how well the attack carries over to it.",
    TARGET_STANDARD: "The attack was computed on the **standard model**. The robust model only sees the finished "
                     "image (a transfer attack, a weak test for it): choose *white-box* to attack it directly.",
}


NO_ATTACK_NOTE = "The attack strength is 0, so no attack was run: the attacked image is the original."


def summarize(clean_std, clean_rob, adv_std, adv_rob, attack_target=None, attacked=True):
    """One readable sentence per stage: did the attack change what each model sees?"""
    def line(clean, adv):
        (c, cp), (a, ap) = top_label(clean), top_label(adv)
        verdict = "✅ still correct" if a == c else "⚠️ fooled"
        return f"{c} ({cp:.0%}) → **{a}** ({ap:.0%}) {verdict}"

    if not attacked:
        note = f"*{NO_ATTACK_NOTE}*\n\n"
    else:
        note = f"*{TARGET_NOTES[attack_target]}*\n\n" if attack_target in TARGET_NOTES else ""
    return (
        "### Result\n"
        f"- **Standard model:** {line(clean_std, adv_std)}\n"
        f"- **Robust model:** {line(clean_rob, adv_rob)}\n\n"
        f"{note}"
        "*“Fooled” means the top class changed compared with the clean image.*"
    )


def to_epsilon(steps):
    """Slider value in 1/255 steps -> the 0-1 pixel scale that the attacks use."""
    return steps / EPSILON_SCALE


def attack_notice(attack_choice, device=None):
    """Warning to show before the run for attacks that are slow on a CPU ('' when there is nothing to warn about)."""
    if ATTACK_CHOICES.get(attack_choice, "fgsm") == "fgsm" or (device or DEVICE) != "cpu":
        return ""
    return (f"{attack_choice} takes many gradient steps or queries and this server has no GPU, so one image can "
            "take several minutes or more (FAB, Square and the targeted attacks are the slowest). "
            "FGSM (Fast) is a single step.")


def notice_box(attack_choice):
    """The text box under the attack menu: the warning for slow attacks, hidden when there is none."""
    notice = attack_notice(attack_choice)
    return gr.Markdown(f"⏱️ {notice}" if notice else "", visible=bool(notice))


def example_images(directory=EXAMPLES_DIR):
    """Paths of the sample images (PNG files in `directory`), in file-name order; [] if there are none."""
    if not os.path.isdir(directory):
        return []
    return [os.path.join(directory, name) for name in sorted(os.listdir(directory)) if name.lower().endswith(".png")]


@gpu
def run_attack(image, epsilon_255, robust_model_choice, attack_choice, attack_target=TARGET_ROBUST):
    """Attack one image (strength in 1/255 steps).

    Returns (original 32x32 image, adversarial image, noise image, standard label, robust label, summary).
    """
    if image is None:
        raise gr.Error("Please upload an image first.")

    clean = preprocess(image)
    standard = load_cifar_model("Standard")
    robust = load_cifar_model(model_choices()[robust_model_choice])
    victim = robust if attack_target == TARGET_ROBUST else standard

    # No ground truth for uploads: attack the victim's own prediction.
    with torch.no_grad():
        labels = victim(clean).argmax(1)

    epsilon = to_epsilon(epsilon_255)
    attack_type = ATTACK_CHOICES[attack_choice]
    notice = attack_notice(attack_choice)
    if notice and epsilon > 0:
        gr.Info(notice)
    if epsilon == 0:
        adv = clean
    elif attack_type == "fgsm":
        adv = fgsm_attack(victim, clean, labels, epsilon)
    else:
        try:
            adv = autoattack_attack(victim, clean, labels, epsilon, attack_type)
        except Exception as e:  # keep the demo usable, but say so
            gr.Warning(f"{attack_choice} failed ({e}); used FGSM instead.")
            adv = fgsm_attack(victim, clean, labels, epsilon)

    adv_std, adv_rob = get_prediction(standard, adv), get_prediction(robust, adv)
    summary = summarize(get_prediction(standard, clean), get_prediction(robust, clean), adv_std, adv_rob,
                        attack_target, attacked=epsilon > 0)
    return (
        enlarge(transforms.ToPILImage()(clean.squeeze().cpu())),  # what the models were given: the 32x32 image
        enlarge(transforms.ToPILImage()(adv.squeeze().cpu())),
        enlarge(amplify_noise(clean, adv)),
        adv_std,
        adv_rob,
        summary,
    )


def curve_rows(models, clean, epsilons_255=CURVE_EPSILONS_255):
    """For each model: the probability of its own clean answer after an FGSM attack on that model, per strength.

    The Epsilon column counts in 1/255 steps, like the slider.
    """
    rows = []
    for name, model in models.items():
        with torch.no_grad():
            label = model(clean).argmax(1)
        for steps in epsilons_255:
            adv = fgsm_attack(model, clean, label, to_epsilon(steps))
            with torch.no_grad():
                probability = float(F.softmax(model(adv)[0], dim=0)[label.item()])
            rows.append({"Model": name, "Epsilon": float(steps), "Probability": probability})
    return pd.DataFrame(rows)


@gpu
def run_curve(image, robust_model_choice):
    """FGSM at several strengths against each model itself (white-box): how fast does its confidence fall?"""
    if image is None:
        raise gr.Error("Please upload an image first.")
    clean = preprocess(image)
    models = {"Standard": load_cifar_model("Standard"),
              "Robust": load_cifar_model(model_choices()[robust_model_choice])}
    return curve_rows(models, clean)


def build_demo():
    with gr.Blocks() as demo:
        gr.Markdown("# Adversarial Attack Demo (RobustBench)")
        gr.Markdown("**Compare** a standard CIFAR-10 model against adversarially trained robust models under attack.")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(
                    "Upload an image from one of the CIFAR-10 categories: "
                    + " | ".join(f"**{n}**" for n in LABELS)
                    + "\n\n*It is resized to 32×32 pixels.*"
                )
                input_img = gr.Image(label="Upload Image (resized to 32x32)", type="pil", height=DISPLAY_SIZE)
                examples = example_images()
                if examples:  # click one to fill the box above; nothing runs until "Run Attack"
                    gr.Examples(examples=[[path] for path in examples], inputs=[input_img],
                                label="Or start from a CIFAR-10 test image", examples_per_page=len(examples))
                model_dropdown = gr.Dropdown(choices=list(model_choices()), value="Bartoldson2024 WRN-94-16",
                                             label="Select Robust Model")
                attack_dropdown = gr.Dropdown(choices=list(ATTACK_CHOICES), value=DEFAULT_ATTACK,
                                              label="Select Attack Method")
                attack_note = notice_box(DEFAULT_ATTACK)
                target_radio = gr.Radio(choices=[TARGET_ROBUST, TARGET_STANDARD], value=TARGET_ROBUST,
                                        label="Model to attack")
                epsilon_slider = gr.Slider(0, MAX_EPSILON_255, value=DEFAULT_EPSILON_255, step=1,
                                           label="Attack Strength (Epsilon, in 1/255 steps)",
                                           info="8 is the usual CIFAR-10 budget (8/255 ≈ 0.031). 0 means no attack.")
                run_btn = gr.Button("Run Attack", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown("### Visualization")
                with gr.Row():
                    original_out = gr.Image(label="Original (32×32)")
                    adv_image_out = gr.Image(label="Attacked (Adversarial)")
                noise_image_out = gr.Image(label="The Noise Pattern (Amplified 50x)")

        summary_out = gr.Markdown("Run an attack to see whether each model's prediction changes.")
        gr.Markdown("### Model Predictions on the Attacked Image")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Standard Model")
                std_label = gr.Label(num_top_classes=10)
            with gr.Column():
                gr.Markdown("### Robust Model")
                rob_label = gr.Label(num_top_classes=10)

        with gr.Accordion("How fast does each model give way? (strength curve)", open=False):
            gr.Markdown("Attacks the uploaded image with FGSM at eight strengths, each model on its own, and plots "
                        "how sure the model stays of its original answer. A curve that falls early is a fragile model.")
            curve_btn = gr.Button("Draw the curve")
            curve_plot = gr.LinePlot(x="Epsilon", y="Probability", color="Model", y_lim=[0, 1],
                                     x_title="Epsilon (in 1/255 steps)",
                                     label="Probability of the original answer")

        gr.Markdown(
            """
            ### Notes
            - **White-box (default):** the attack is computed on the robust model you selected, which is the real test
              of its robustness. **Transfer:** the image is attacked on the standard model and then shown to the robust
              model, a weak test that makes the robust model look stronger than it is.
            - **FGSM** is a single step; **APGD-CE/DLR**, **FAB**, **Square** and the targeted **APGD-T/FAB-T** attacks
              (from AutoAttack) are iterative and slower, especially on CPU.
            - **Original** is your image shrunk to 32×32 pixels, which is all the models ever see; the attacked image
              is that same picture plus the noise.
            - Attack strength is counted in 1/255 steps (one pixel level): 8 is the usual CIFAR-10 budget.
            - The first run of each model downloads its weights (large for the WRN-94-16 models).
            """
        )

        if len(model_choices()) > len(MODEL_CHOICES):
            gr.Markdown(
                "**Own …PreActResNet-18** models were trained for this project (FGSM from a random start, Wong et al. "
                "2020, or PGD for comparison) in minutes to hours on one GPU. They are far smaller than the RobustBench "
                "models, so expect them to resist less. Measure one with `evaluate.py` (see the README)."
            )

        run_btn.click(
            fn=run_attack,
            inputs=[input_img, epsilon_slider, model_dropdown, attack_dropdown, target_radio],
            outputs=[original_out, adv_image_out, noise_image_out, std_label, rob_label, summary_out],
        )
        attack_dropdown.change(fn=notice_box, inputs=attack_dropdown, outputs=attack_note)
        curve_btn.click(fn=run_curve, inputs=[input_img, model_dropdown], outputs=curve_plot)
    return demo


if __name__ == "__main__":
    build_demo().launch(
        share=os.environ.get("GRADIO_SHARE", "0") == "1",
        theme=gr.themes.Soft(),
    )
