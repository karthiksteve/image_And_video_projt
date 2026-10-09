from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Low_Dose_CT_Wave_CompGAN_Project_Review.pptx"

W, H = Inches(13.333), Inches(7.5)
BG = RGBColor(9, 18, 31)
PANEL = RGBColor(18, 34, 54)
PANEL_2 = RGBColor(24, 46, 70)
TEXT = RGBColor(239, 246, 255)
MUTED = RGBColor(169, 190, 211)
CYAN = RGBColor(75, 210, 218)
ORANGE = RGBColor(255, 174, 89)
GREEN = RGBColor(126, 224, 154)
RED = RGBColor(255, 112, 112)


def add_text(slide, text, x, y, w, h, size=18, color=TEXT, bold=False,
             align=PP_ALIGN.LEFT, font="Aptos", valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_rich_text(slide, paragraphs, x, y, w, h, size=16, color=TEXT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for idx, item in enumerate(paragraphs):
        if isinstance(item, str):
            item = (item, color, False)
        text, item_color, bold = item
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = text
        p.level = 0
        p.space_after = Pt(8)
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = item_color
    return box


def rect(slide, x, y, w, h, fill=PANEL, line=None, radius=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape


def pill(slide, text, x, y, w, color=CYAN):
    rect(slide, x, y, w, 0.34, color, color, True)
    add_text(slide, text, x, y + 0.02, w, 0.25, 10, BG, True, PP_ALIGN.CENTER)


def title(slide, number, heading, subtitle=None):
    add_text(slide, f"{number:02d}", 0.55, 0.35, 0.5, 0.3, 12, CYAN, True)
    add_text(slide, heading, 1.12, 0.28, 11.2, 0.55, 27, TEXT, True)
    if subtitle:
        add_text(slide, subtitle, 1.14, 0.92, 11.2, 0.35, 11, MUTED)
    rect(slide, 0.55, 1.34, 12.2, 0.02, CYAN)


def footer(slide, index, total):
    add_text(slide, "Wave-CompGAN • Low-Dose CT Denoising", 0.58, 7.13, 5.2, 0.2, 8, MUTED)
    add_text(slide, f"{index}/{total}", 12.1, 7.13, 0.65, 0.2, 8, MUTED, False, PP_ALIGN.RIGHT)
    if index > 1:
        add_text(slide, "HOME", 10.95, 7.1, 0.65, 0.25, 8, CYAN, True, PP_ALIGN.RIGHT)


def add_bullets(slide, bullets, x, y, w, h, size=17):
    paragraphs = []
    for bullet in bullets:
        paragraphs.append((f"•  {bullet}", TEXT, False))
    return add_rich_text(slide, paragraphs, x, y, w, h, size)


def add_arrow(slide, x, y, w, h, color=CYAN):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = color
    return shape


def make_deck():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]

    slides = []
    def new():
        slide = prs.slides.add_slide(blank)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = BG
        slides.append(slide)
        return slide

    # 1. Cover
    s = new()
    rect(s, 0, 0, 13.333, 7.5, BG)
    rect(s, 0, 0, 13.333, 0.12, CYAN)
    pill(s, "PROJECT REVIEW • 2026", 0.75, 0.72, 1.8, ORANGE)
    add_text(s, "Wave-CompGAN", 0.75, 1.55, 7.5, 0.75, 38, TEXT, True)
    add_text(s, "Low-Dose CT Image Denoising with\nWavelet-Guided Complementary Learning",
             0.78, 2.42, 8.4, 1.0, 25, CYAN, True)
    add_text(s, "A review-friendly story: problem → architecture → training → evidence",
             0.8, 3.75, 7.8, 0.35, 14, MUTED)
    rect(s, 9.25, 1.35, 3.2, 4.35, PANEL, CYAN, True)
    add_text(s, "CORE IDEA", 9.6, 1.72, 2.5, 0.3, 12, ORANGE, True, PP_ALIGN.CENTER)
    add_text(s, "Separate\nclean anatomy\nfrom noise\nresiduals", 9.62, 2.35, 2.45, 1.55, 25, TEXT, True, PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_arrow(s, 10.45, 4.3, 0.8, 0.45, CYAN)
    add_text(s, "realistic +\nmeasurable output", 9.72, 4.85, 2.25, 0.55, 15, GREEN, True, PP_ALIGN.CENTER)
    add_text(s, "Presented by: ____________________\nDepartment / Guide: ____________________",
             0.8, 6.35, 6.8, 0.6, 12, MUTED)

    # 2. Navigation
    s = new()
    title(s, 1, "How to use this deck", "Click a section to jump directly during the review.")
    items = [
        ("01", "Motivation", 3), ("02", "Data & pipeline", 4), ("03", "Architecture", 5),
        ("04", "Losses", 6), ("05", "GPU optimization", 7), ("06", "Training & evidence", 8),
        ("07", "Live demo", 10), ("08", "Conclusion / Q&A", 11),
    ]
    for i, (num, text, target) in enumerate(items):
        x = 0.8 + (i % 2) * 6.0
        y = 1.75 + (i // 2) * 1.05
        box = rect(s, x, y, 5.35, 0.76, PANEL, PANEL_2, True)
        add_text(s, num, x + 0.22, y + 0.18, 0.5, 0.25, 12, CYAN, True)
        label = add_text(s, text, x + 0.9, y + 0.16, 4.1, 0.3, 17, TEXT, True)
        label.click_action.target_slide = slides[target - 1] if target <= len(slides) else None
        box.click_action.target_slide = slides[target - 1] if target <= len(slides) else None
    add_text(s, "Tip: answer the “why?” first, then show the “how.”", 0.85, 6.3, 7.0, 0.35, 16, ORANGE, True)

    # 3. Motivation
    s = new()
    title(s, 2, "Why low-dose CT denoising?", "The clinical trade-off is simple: lower radiation often means noisier images.")
    rect(s, 0.8, 1.75, 3.65, 3.8, PANEL, PANEL_2, True)
    pill(s, "INPUT", 1.1, 2.05, 0.95, RED)
    add_text(s, "Low-dose CT", 1.1, 2.62, 2.8, 0.4, 22, TEXT, True)
    add_text(s, "• Photon noise\n• Streak artifacts\n• Weak edges\n• Lower diagnostic confidence", 1.1, 3.25, 2.9, 1.3, 16, MUTED)
    add_arrow(s, 4.85, 3.1, 1.2, 0.55, ORANGE)
    rect(s, 6.45, 1.75, 5.85, 3.8, PANEL, PANEL_2, True)
    pill(s, "GOAL", 6.8, 2.05, 0.9, GREEN)
    add_text(s, "Recover structure, suppress noise", 6.8, 2.62, 4.8, 0.4, 22, TEXT, True)
    add_bullets(s, [
        "Preserve clinically meaningful anatomy",
        "Avoid over-smoothing and hallucination",
        "Measure quality with PSNR and SSIM",
        "Run on a constrained 4 GB Intel Arc GPU",
    ], 6.8, 3.25, 4.8, 1.55, 16)
    add_text(s, "Review sentence: “We are not just making images look smoother; we are separating content from noise and measuring the trade-off.”",
             0.85, 6.1, 11.8, 0.55, 15, ORANGE, True)

    # 4. Data
    s = new()
    title(s, 3, "Data and end-to-end pipeline", "Prepared noisy/clean pairs make the experiment reproducible.")
    stages = [
        ("01", "CT slices", "3,684 PNG images"),
        ("02", "Pair creation", "1,040 NPZ pairs\nnoisy + clean"),
        ("03", "Split", "80% train\n10% validation\n10% test"),
        ("04", "Metrics", "PSNR + SSIM\ncomparison outputs"),
    ]
    for i, (num, head, body) in enumerate(stages):
        x = 0.7 + i * 3.15
        rect(s, x, 2.05, 2.45, 2.2, PANEL, PANEL_2, True)
        add_text(s, num, x + 0.2, 2.27, 0.45, 0.25, 12, CYAN, True)
        add_text(s, head, x + 0.2, 2.78, 2.0, 0.35, 18, TEXT, True)
        add_text(s, body, x + 0.2, 3.35, 2.0, 0.65, 14, MUTED)
        if i < 3:
            add_arrow(s, x + 2.55, 2.9, 0.55, 0.35, CYAN)
    rect(s, 0.9, 5.0, 11.4, 1.1, PANEL_2, PANEL_2, True)
    add_text(s, "Training view", 1.25, 5.25, 1.7, 0.25, 14, ORANGE, True)
    add_text(s, "Random 128×128 aligned crops → batch size 1 → full-slice validation",
             3.1, 5.23, 7.9, 0.3, 18, TEXT, True)

    # 5. Architecture
    s = new()
    title(s, 4, "Architecture: Wave-CompGAN", "The generator learns two complementary outputs; discriminators enforce realism in two domains.")
    rect(s, 0.65, 2.0, 2.1, 2.0, PANEL, PANEL_2, True)
    add_text(s, "NOISY CT", 1.05, 2.35, 1.3, 0.25, 14, RED, True, PP_ALIGN.CENTER)
    add_text(s, "1-channel\nimage", 1.02, 2.9, 1.35, 0.55, 20, TEXT, True, PP_ALIGN.CENTER)
    add_arrow(s, 2.9, 2.75, 0.75, 0.45, CYAN)
    rect(s, 3.85, 1.6, 3.0, 2.8, PANEL, CYAN, True)
    add_text(s, "U-Net encoder", 4.25, 2.0, 2.2, 0.3, 19, TEXT, True, PP_ALIGN.CENTER)
    add_text(s, "DWT / IDWT\nDirectional Attention\nmulti-scale features", 4.18, 2.65, 2.35, 1.0, 16, MUTED, False, PP_ALIGN.CENTER)
    add_arrow(s, 7.05, 2.15, 0.75, 0.45, GREEN)
    add_arrow(s, 7.05, 3.45, 0.75, 0.45, ORANGE)
    rect(s, 8.05, 1.55, 2.15, 1.05, PANEL_2, GREEN, True)
    add_text(s, "CLEAN HEAD", 8.35, 1.82, 1.55, 0.25, 14, GREEN, True, PP_ALIGN.CENTER)
    add_text(s, "anatomy-preserving output", 8.25, 2.18, 1.75, 0.25, 10, MUTED, False, PP_ALIGN.CENTER)
    rect(s, 8.05, 3.0, 2.15, 1.05, PANEL_2, ORANGE, True)
    add_text(s, "NOISE HEAD", 8.35, 3.27, 1.55, 0.25, 14, ORANGE, True, PP_ALIGN.CENTER)
    add_text(s, "predicted residual", 8.25, 3.63, 1.75, 0.25, 10, MUTED, False, PP_ALIGN.CENTER)
    add_text(s, "Complementary relation:  clean + noise ≈ noisy input", 2.4, 5.0, 8.5, 0.35, 20, CYAN, True, PP_ALIGN.CENTER)
    rect(s, 10.65, 1.7, 1.9, 2.35, PANEL, PANEL_2, True)
    add_text(s, "2-domain\njudges", 10.98, 2.05, 1.25, 0.55, 18, TEXT, True, PP_ALIGN.CENTER)
    add_text(s, "Spatial\nWavelet", 11.0, 3.0, 1.2, 0.55, 15, MUTED, False, PP_ALIGN.CENTER)

    # 6. Losses
    s = new()
    title(s, 5, "What does the model optimize?", "Each term protects a different property of the reconstruction.")
    losses = [
        ("0.1", "Adversarial", "Realistic outputs", CYAN),
        ("10.0", "Content L1", "Pixel-level structure", GREEN),
        ("5.0", "Noise L1", "Correct residual", ORANGE),
        ("2.0", "Sobel edge", "Sharp boundaries", RED),
        ("1.0", "Wavelet ortho", "Separate clean/noise", CYAN),
    ]
    for i, (weight, head, body, color) in enumerate(losses):
        x = 0.75 + (i % 3) * 4.15
        y = 1.85 + (i // 3) * 1.55
        rect(s, x, y, 3.55, 1.15, PANEL, color, True)
        add_text(s, weight, x + 0.2, y + 0.25, 0.75, 0.35, 22, color, True)
        add_text(s, head, x + 1.05, y + 0.18, 2.2, 0.25, 16, TEXT, True)
        add_text(s, body, x + 1.05, y + 0.57, 2.2, 0.25, 12, MUTED)
    rect(s, 0.95, 5.55, 11.3, 0.75, PANEL_2, PANEL_2, True)
    add_text(s, "Total G loss = 0.1·Adv + 10·Content + 5·Noise + 2·Edge + 1·Ortho",
             1.25, 5.79, 10.7, 0.3, 19, TEXT, True, PP_ALIGN.CENTER)

    # 7. Optimization
    s = new()
    title(s, 6, "Optimization for the Intel Arc A370M", "The project is tuned for the actual 4 GB VRAM constraint, not an idealized GPU.")
    facts = [
        ("DEVICE", "Intel Arc A370M\nXPU backend", CYAN),
        ("MEMORY", "4 GB VRAM\n16 GB system RAM", ORANGE),
        ("TRAINING", "batch 1\n128×128 crops", GREEN),
        ("PRECISION", "BF16 autocast\n+ gradient clipping", CYAN),
    ]
    for i, (head, body, color) in enumerate(facts):
        x = 0.75 + i * 3.1
        rect(s, x, 1.9, 2.55, 1.7, PANEL, color, True)
        add_text(s, head, x + 0.2, 2.18, 2.15, 0.25, 12, color, True, PP_ALIGN.CENTER)
        add_text(s, body, x + 0.2, 2.72, 2.15, 0.55, 17, TEXT, True, PP_ALIGN.CENTER)
    add_text(s, "Selection hierarchy", 0.85, 4.3, 2.4, 0.3, 18, TEXT, True)
    steps = [("1", "NVIDIA CUDA", CYAN), ("2", "AMD ROCm", ORANGE), ("3", "Intel Arc XPU", GREEN), ("4", "CPU fallback", MUTED)]
    for i, (num, label, color) in enumerate(steps):
        x = 0.9 + i * 3.0
        rect(s, x, 4.85, 2.45, 0.7, PANEL_2, PANEL_2, True)
        add_text(s, num, x + 0.2, 5.08, 0.3, 0.22, 13, color, True)
        add_text(s, label, x + 0.65, 5.08, 1.55, 0.22, 14, TEXT, True)
        if i < 3:
            add_arrow(s, x + 2.5, 5.08, 0.42, 0.28, color)
    add_text(s, "Stability safeguards: lower learning rate, BF16 autocast, finite-value checks, and per-epoch recovery checkpoints.",
             0.9, 6.25, 11.4, 0.35, 13, ORANGE, True, PP_ALIGN.CENTER)

    # 8. Training workflow
    s = new()
    title(s, 7, "Training workflow", "A repeatable experiment is more persuasive than a single output image.")
    flow = [
        ("Load", "NPZ noisy/clean\npairs"),
        ("Crop", "aligned 128×128\npatch"),
        ("Forward", "clean + noise\nheads"),
        ("Judge", "spatial + wavelet\ndiscriminators"),
        ("Validate", "full slices\nPSNR / SSIM"),
        ("Save", "best + latest\nrecovery checkpoints"),
    ]
    for i, (head, body) in enumerate(flow):
        x = 0.45 + i * 2.12
        rect(s, x, 2.05, 1.78, 1.55, PANEL, CYAN if i % 2 == 0 else ORANGE, True)
        add_text(s, head, x + 0.15, 2.35, 1.48, 0.25, 15, TEXT, True, PP_ALIGN.CENTER)
        add_text(s, body, x + 0.15, 2.82, 1.48, 0.5, 11, MUTED, False, PP_ALIGN.CENTER)
        if i < 5:
            add_arrow(s, x + 1.82, 2.65, 0.25, 0.28, CYAN)
    add_text(s, "Exactly 100 epochs are configured in configs/config.yaml", 1.0, 4.65, 11.3, 0.4, 22, CYAN, True, PP_ALIGN.CENTER)
    add_text(s, "Important distinction: training uses memory-saving crops; validation uses full slices so the reported metrics reflect the original image size.",
             1.0, 5.35, 11.3, 0.55, 15, MUTED, False, PP_ALIGN.CENTER)

    # 9. Evidence
    s = new()
    title(s, 8, "Evidence and honest reporting", "Separate verified facts from results that still require the final full run.")
    rect(s, 0.8, 1.8, 5.65, 3.9, PANEL, GREEN, True)
    pill(s, "VERIFIED", 1.15, 2.15, 1.15, GREEN)
    add_bullets(s, [
        "Intel Arc A370M detected through torch.xpu",
        "BF16 run stayed finite through epoch 45",
        "Best valid checkpoint: epoch 29",
        "PSNR 32.418 dB • SSIM 0.7432",
    ], 1.15, 2.85, 4.8, 1.9, 16)
    rect(s, 6.85, 1.8, 5.65, 3.9, PANEL, ORANGE, True)
    pill(s, "MEASURED OUTPUT", 7.2, 2.15, 1.8, ORANGE)
    add_bullets(s, [
        "10-sample noisy baseline: 26.675 dB / 0.4969",
        "10-sample denoised output: 32.262 dB / 0.7360",
        "Improvement: +5.587 dB / +0.2391 SSIM",
        "Panels saved in outputs/best_model_comparisons",
    ], 7.2, 2.85, 4.8, 1.9, 16)
    add_text(s, "Limitation: the Arc runtime lost the device at epoch 46; the highest-quality finite epoch-29 checkpoint was preserved.", 1.0, 6.2, 11.3, 0.35, 14, RED, True, PP_ALIGN.CENTER)

    # 10. Live demo
    s = new()
    title(s, 9, "Live demo: three commands", "Use this slide as your practical review script.")
    commands = [
        ("1", "Verify GPU", "python -c \"import torch; print(torch.xpu.is_available()); print(torch.xpu.get_device_name(0))\""),
        ("2", "Train", "python .\\train_wave_comp_gan.py --config .\\configs\\config.yaml"),
        ("3", "Evaluate", "python .\\evaluate.py --config .\\configs\\config.yaml --ckpt .\\checkpoints\\wave_comp_best.pth.tar"),
    ]
    for i, (num, head, cmd) in enumerate(commands):
        y = 1.8 + i * 1.35
        rect(s, 0.85, y, 11.55, 0.98, PANEL, PANEL_2, True)
        add_text(s, num, 1.1, y + 0.27, 0.35, 0.25, 16, CYAN, True)
        add_text(s, head, 1.65, y + 0.16, 1.25, 0.25, 16, ORANGE, True)
        add_text(s, cmd, 3.05, y + 0.17, 8.95, 0.45, 12, TEXT, False, font="Cascadia Mono")
    add_text(s, "If asked about speed: explain that the configuration trades batch size and crop size for stable 4 GB VRAM execution; the saved checkpoint is ready for inference.",
             1.0, 6.25, 11.3, 0.4, 15, MUTED, False, PP_ALIGN.CENTER)

    # 11. Conclusion / Q&A
    s = new()
    title(s, 10, "Conclusion and likely questions", "End with the contribution, the constraint, and the next experiment.")
    rect(s, 0.8, 1.75, 5.6, 3.9, PANEL, CYAN, True)
    add_text(s, "Three takeaways", 1.2, 2.1, 3.5, 0.3, 20, CYAN, True)
    add_bullets(s, [
        "Wavelets expose directional high-frequency information.",
        "Dual heads make clean content and residual noise explicit.",
        "The best finite model improves PSNR by 5.587 dB on 10 samples.",
    ], 1.2, 2.75, 4.7, 1.8, 17)
    rect(s, 6.75, 1.75, 5.65, 3.9, PANEL, ORANGE, True)
    add_text(s, "Be ready to answer", 7.15, 2.1, 3.8, 0.3, 20, ORANGE, True)
    add_bullets(s, [
        "Why PSNR and SSIM?",
        "Why two discriminators?",
        "Why random crops?",
        "How did you handle the epoch-46 device loss?",
    ], 7.15, 2.75, 4.7, 1.8, 17)
    add_text(s, "Thank you • Questions?", 3.7, 6.25, 5.9, 0.4, 25, GREEN, True, PP_ALIGN.CENTER)

    total = len(slides)
    for i, slide in enumerate(slides, 1):
        if i > 1:
            footer(slide, i, total)
    # Repair navigation links now that all slides exist.
    for slide in slides:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text == "HOME":
                shape.click_action.target_slide = slides[1]
    # Make the navigation slide links work after all slides are created.
    nav = slides[1]
    for shape in nav.shapes:
        if shape.has_text_frame and shape.text in {item[1] for item in items}:
            target = next(item[2] for item in items if item[1] == shape.text)
            shape.click_action.target_slide = slides[target - 1]

    prs.core_properties.title = "Wave-CompGAN Project Review"
    prs.core_properties.subject = "Interactive low-dose CT denoising project review"
    prs.core_properties.author = "Project Team"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    make_deck()
