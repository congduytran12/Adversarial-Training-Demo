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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = os.environ.get("MODEL_DIR", "./models")  # RobustBench downloads weights here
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

TARGET_STANDARD = "Standard model (then test on the robust model: transfer attack)"
TARGET_ROBUST = "Selected robust model (white-box: strongest test)"
DEFAULT_EPSILON = 0.031  # about 8/255, the usual CIFAR-10 Linf budget

CURVE_EPSILONS = (0, 0.004, 0.008, 0.016, 0.024, 0.031, 0.047, 0.063)

_MODELS = {}


def load_cifar_model(name):
    """Load (and cache) a RobustBench CIFAR-10 Linf model; weights download on first use."""
    if name not in _MODELS:
        from robustbench.utils import load_model  # imported lazily: heavy and needs network
        print(f"Loading {name}...")
        model = load_model(model_name=name, model_dir=MODEL_DIR, dataset="cifar10", threat_model="Linf")
        _MODELS[name] = model.to(DEVICE).eval()
    return _MODELS[name]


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


def summarize(clean_std, clean_rob, adv_std, adv_rob):
    """One readable sentence per stage: did the attack change what each model sees?"""
    def line(clean, adv):
        (c, cp), (a, ap) = top_label(clean), top_label(adv)
        verdict = "✅ still correct" if a == c else "⚠️ fooled"
        return f"{c} ({cp:.0%}) → **{a}** ({ap:.0%}) {verdict}"

    return (
        "### Result\n"
        f"- **Standard model:** {line(clean_std, adv_std)}\n"
        f"- **Robust model:** {line(clean_rob, adv_rob)}\n\n"
        "*“Fooled” means the top class changed compared with the clean image.*"
    )


@gpu
def run_attack(image, epsilon, robust_model_choice, attack_choice, attack_target=TARGET_STANDARD):
    """Attack one image and return (adversarial image, noise image, standard label, robust label, summary)."""
    if image is None:
        raise gr.Error("Please upload an image first.")

    clean = preprocess(image)
    standard = load_cifar_model("Standard")
    robust = load_cifar_model(MODEL_CHOICES[robust_model_choice])
    victim = robust if attack_target == TARGET_ROBUST else standard

    # No ground truth for uploads: attack the victim's own prediction.
    with torch.no_grad():
        labels = victim(clean).argmax(1)

    attack_type = ATTACK_CHOICES[attack_choice]
    if attack_type != "fgsm" and epsilon > 0 and DEVICE == "cpu":
        gr.Info(f"{attack_choice} is slow on a CPU: it can take a minute or more.")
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
    summary = summarize(get_prediction(standard, clean), get_prediction(robust, clean), adv_std, adv_rob)
    return (
        enlarge(transforms.ToPILImage()(adv.squeeze().cpu())),
        enlarge(amplify_noise(clean, adv)),
        adv_std,
        adv_rob,
        summary,
    )


def curve_rows(models, clean, epsilons=CURVE_EPSILONS):
    """For each model: the probability of its own clean answer after an FGSM attack on that model, per epsilon."""
    rows = []
    for name, model in models.items():
        with torch.no_grad():
            label = model(clean).argmax(1)
        for epsilon in epsilons:
            adv = fgsm_attack(model, clean, label, epsilon)
            with torch.no_grad():
                probability = float(F.softmax(model(adv)[0], dim=0)[label.item()])
            rows.append({"Model": name, "Epsilon": float(epsilon), "Probability": probability})
    return pd.DataFrame(rows)


@gpu
def run_curve(image, robust_model_choice):
    """FGSM at several strengths against each model itself (white-box): how fast does its confidence fall?"""
    if image is None:
        raise gr.Error("Please upload an image first.")
    clean = preprocess(image)
    models = {"Standard": load_cifar_model("Standard"),
              "Robust": load_cifar_model(MODEL_CHOICES[robust_model_choice])}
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
                input_img = gr.Image(label="Upload Image (resized to 32x32)", type="pil")
                model_dropdown = gr.Dropdown(choices=list(MODEL_CHOICES), value="Bartoldson2024 WRN-94-16",
                                             label="Select Robust Model")
                attack_dropdown = gr.Dropdown(choices=list(ATTACK_CHOICES), value="FGSM (Fast)",
                                              label="Select Attack Method")
                target_radio = gr.Radio(choices=[TARGET_STANDARD, TARGET_ROBUST], value=TARGET_STANDARD,
                                        label="Model to attack")
                epsilon_slider = gr.Slider(0, 0.1, value=DEFAULT_EPSILON, step=0.001,
                                           label="Attack Strength (Epsilon, L-infinity; 0.031 ≈ 8/255)")
                run_btn = gr.Button("Run Attack", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown("### Visualization")
                adv_image_out = gr.Image(label="Attacked Image (Adversarial)")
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
                                     label="Probability of the original answer")

        gr.Markdown(
            """
            ### Notes
            - **Transfer attack (default):** the image is attacked on the standard model and then shown to the robust
              model. This is a weak test for the robust model. Choose *white-box* to attack the robust model itself.
            - **FGSM** is a single step; **APGD-CE/DLR**, **FAB**, **Square** and the targeted **APGD-T/FAB-T** attacks
              (from AutoAttack) are iterative and slower, especially on CPU.
            - The first run of each model downloads its weights (large for the WRN-94-16 models).
            """
        )

        run_btn.click(
            fn=run_attack,
            inputs=[input_img, epsilon_slider, model_dropdown, attack_dropdown, target_radio],
            outputs=[adv_image_out, noise_image_out, std_label, rob_label, summary_out],
        )
        curve_btn.click(fn=run_curve, inputs=[input_img, model_dropdown], outputs=curve_plot)
    return demo


if __name__ == "__main__":
    build_demo().launch(
        share=os.environ.get("GRADIO_SHARE", "0") == "1",
        theme=gr.themes.Soft(),
    )
