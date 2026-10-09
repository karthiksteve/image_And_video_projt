"""
FastAPI Web Application for Interactive Low-Dose CT Denoising.
Enables uploading/inserting any medical or standard image and viewing real-time
denoised results, noise residuals, and diagnostic metrics.

Run:
  python app.py
  Then open: http://localhost:8000
"""

import os
import io
import glob
import base64
import random
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from models.novel_wave_comp_gan import WaveCompGenerator
from models.networks import GeneratorUNetDual
from models.baselines import REDCNN
from utils import psnr, ssim, select_training_device

app = FastAPI(title="Wave-CompGAN Low-Dose CT Denoising Studio")

device = select_training_device()
print(f"[*] Initializing Denoising Web Service on [{device}]...")

# Preload models
models = {}

def get_model(name='wave_comp'):
    if name not in models:
        if name == 'wave_comp':
            m = WaveCompGenerator(in_channels=1, base_features=32)
            ckpts = [
                'checkpoints/wave_comp_epoch_100_best.pth.tar',
                'checkpoints/wave_comp_best.pth.tar',
                'checkpoints/best.pth.tar'
            ]
        elif name == 'nac_gan':
            m = GeneratorUNetDual(in_channels=1, base_features=32)
            ckpts = ['checkpoints/best.pth.tar', 'essentials/checkpoints/best.pth.tar']
        elif name == 'red_cnn':
            m = REDCNN(in_channels=1, num_features=32)
            ckpts = []
        else:
            m = WaveCompGenerator(in_channels=1, base_features=32)
            ckpts = ['checkpoints/wave_comp_best.pth.tar']

        for c in ckpts:
            if os.path.exists(c):
                try:
                    ckpt = torch.load(c, map_location=device, weights_only=False)
                    state = ckpt['G_state'] if 'G_state' in ckpt else ckpt
                    m.load_state_dict(state)
                    print(f"[*] Preloaded {name} from {c}")
                    break
                except Exception as e:
                    print(f"[!] Warning loading {c}: {e}")
        m.to(device).eval()
        models[name] = m
    return models[name]


def array_to_base64_png(arr, colormap=None):
    """Converts a [0, 1] or normalized numpy array to base64 PNG data URL."""
    arr = np.clip(arr, 0.0, 1.0)
    uint8_img = (arr * 255.0).astype(np.uint8)
    img = Image.fromarray(uint8_img)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"


@app.get("/", response_class=HTMLResponse)
async def index():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Wave-CompGAN | Clinical Low-Dose CT Denoising Studio</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0f19;
      --card-bg: rgba(22, 29, 49, 0.7);
      --card-border: rgba(255, 255, 255, 0.08);
      --accent: #3b82f6;
      --accent-glow: rgba(59, 130, 246, 0.4);
      --accent-teal: #14b8a6;
      --text: #f3f4f6;
      --text-muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #1e293b 0%, var(--bg) 75%);
      color: var(--text);
      min-height: 100vh;
      padding: 30px 20px;
    }
    .container {
      max-width: 1280px;
      margin: 0 auto;
    }
    header {
      text-align: center;
      margin-bottom: 35px;
    }
    .badge {
      display: inline-block;
      padding: 6px 14px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 1px;
      text-transform: uppercase;
      border-radius: 999px;
      background: rgba(59, 130, 246, 0.15);
      border: 1px solid var(--accent);
      color: #93c5fd;
      margin-bottom: 12px;
    }
    h1 {
      font-size: 32px;
      font-weight: 800;
      letter-spacing: -0.5px;
      background: linear-gradient(135deg, #ffffff 30%, #93c5fd 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 8px;
    }
    .subtitle {
      color: var(--text-muted);
      font-size: 15px;
      max-width: 700px;
      margin: 0 auto;
    }
    .control-panel {
      background: var(--card-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 24px;
      margin-bottom: 30px;
      box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    .grid-controls {
      display: grid;
      grid-template-columns: 1fr 1fr auto;
      gap: 20px;
      align-items: center;
    }
    @media(max-width: 768px) {
      .grid-controls { grid-template-columns: 1fr; }
    }
    .upload-box {
      border: 2px dashed rgba(255, 255, 255, 0.2);
      border-radius: 12px;
      padding: 18px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(15, 23, 42, 0.4);
    }
    .upload-box:hover {
      border-color: var(--accent);
      background: rgba(59, 130, 246, 0.05);
    }
    .upload-box input { display: none; }
    .select-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    select {
      background: #0f172a;
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: var(--text);
      padding: 12px 16px;
      border-radius: 8px;
      font-size: 14px;
      outline: none;
      cursor: pointer;
    }
    .actions {
      display: flex;
      gap: 12px;
    }
    button {
      padding: 12px 24px;
      border-radius: 8px;
      border: none;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .btn-primary {
      background: linear-gradient(135deg, #2563eb, #3b82f6);
      color: white;
      box-shadow: 0 4px 14px var(--accent-glow);
    }
    .btn-primary:hover {
      background: linear-gradient(135deg, #1d4ed8, #2563eb);
      transform: translateY(-1px);
    }
    .btn-secondary {
      background: #1e293b;
      color: var(--text);
      border: 1px solid var(--card-border);
    }
    .btn-secondary:hover { background: #334155; }
    .results-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 20px;
      margin-top: 25px;
    }
    .result-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 16px;
      overflow: hidden;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }
    .card-title {
      font-size: 14px;
      font-weight: 700;
      color: var(--text);
    }
    .card-tag {
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
      padding: 3px 8px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.08);
      color: #93c5fd;
    }
    .img-preview {
      width: 100%;
      aspect-ratio: 1;
      background: #000;
      border-radius: 8px;
      object-fit: contain;
      border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .metrics-bar {
      display: flex;
      justify-content: space-around;
      background: rgba(15, 23, 42, 0.8);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 16px;
      margin-top: 25px;
    }
    .metric-item {
      text-align: center;
    }
    .metric-val {
      font-family: 'JetBrains Mono', monospace;
      font-size: 22px;
      font-weight: 700;
      color: #38bdf8;
    }
    .metric-lbl {
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 4px;
    }
    .spinner {
      display: none;
      text-align: center;
      padding: 30px;
      font-size: 15px;
      color: #93c5fd;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="badge">Next-Gen Medical Deep Learning</span>
      <h1>Wave-CompGAN CT Denoising Studio</h1>
      <p class="subtitle">Upload any low-dose CT slice or test clinical samples to reconstruct diagnostic anatomy with directional wavelet attention.</p>
    </header>

    <div class="control-panel">
      <div class="grid-controls">
        <div class="upload-box" id="dropArea" onclick="document.getElementById('fileInput').click()">
          <span id="fileName">📁 Click or Drop Low-Dose CT Image (PNG, JPG, NPZ)</span>
          <input type="file" id="fileInput" accept=".png,.jpg,.jpeg,.npz">
        </div>

        <div class="select-group">
          <label>Denoising Architecture</label>
          <select id="modelSelect">
            <option value="wave_comp" selected>★ Wave-CompGAN (Proposed Wavelet Model)</option>
            <option value="nac_gan">Baseline Dual-Head NAC-GAN</option>
            <option value="red_cnn">RED-CNN (Chen et al. Clinical Standard)</option>
          </select>
        </div>

        <div class="actions">
          <button class="btn-primary" onclick="processDenoising()">Denoise Image</button>
          <button class="btn-secondary" onclick="loadRandomSample()">Random Sample</button>
        </div>
      </div>
    </div>

    <div class="spinner" id="loadingSpinner">
      ⚡ Decomposing Wavelet Subbands and Reconstructing Anatomy...
    </div>

    <div id="resultsSection" style="display: none;">
      <div class="metrics-bar" id="metricsBar">
        <div class="metric-item">
          <div class="metric-val" id="metricPsnr">-- dB</div>
          <div class="metric-lbl">Restored PSNR</div>
        </div>
        <div class="metric-item">
          <div class="metric-val" id="metricSsim">--</div>
          <div class="metric-lbl">Structural SSIM</div>
        </div>
        <div class="metric-item">
          <div class="metric-val" id="metricGain">--</div>
          <div class="metric-lbl">Diagnostic Gain</div>
        </div>
        <div class="metric-item">
          <div class="metric-val" id="metricNoiseStd">--</div>
          <div class="metric-lbl">Extracted Noise Std</div>
        </div>
      </div>

      <div class="results-grid">
        <div class="result-card">
          <div class="card-header">
            <span class="card-title">1. Input Low-Dose CT</span>
            <span class="card-tag">NOISY</span>
          </div>
          <img class="img-preview" id="imgNoisy" src="">
        </div>

        <div class="result-card" style="border-color: rgba(59, 130, 246, 0.4);">
          <div class="card-header">
            <span class="card-title" style="color: #60a5fa;">2. Denoised Reconstruction</span>
            <span class="card-tag" style="background: rgba(59, 130, 246, 0.2); color: #93c5fd;">RESTORED</span>
          </div>
          <img class="img-preview" id="imgDenoised" src="">
        </div>

        <div class="result-card">
          <div class="card-header">
            <span class="card-title">3. Extracted Noise Residual</span>
            <span class="card-tag">STREAK FIELD</span>
          </div>
          <img class="img-preview" id="imgNoise" src="">
        </div>

        <div class="result-card" id="cardGroundTruth">
          <div class="card-header">
            <span class="card-title">4. Ground Truth Normal-Dose</span>
            <span class="card-tag">REFERENCE</span>
          </div>
          <img class="img-preview" id="imgClean" src="">
        </div>
      </div>
    </div>
  </div>

  <script>
    let selectedFile = null;

    document.getElementById('fileInput').addEventListener('change', function(e) {
      if (e.target.files.length > 0) {
        selectedFile = e.target.files[0];
        document.getElementById('fileName').innerText = '✅ ' + selectedFile.name;
      }
    });

    async function loadRandomSample() {
      document.getElementById('loadingSpinner').style.display = 'block';
      const model = document.getElementById('modelSelect').value;
      const res = await fetch(`/api/denoise_random?model=${model}`);
      const data = await res.json();
      displayResults(data);
    }

    async function processDenoising() {
      const model = document.getElementById('modelSelect').value;
      if (!selectedFile) {
        loadRandomSample();
        return;
      }
      document.getElementById('loadingSpinner').style.display = 'block';
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('model', model);

      const res = await fetch('/api/denoise_upload', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();
      displayResults(data);
    }

    function displayResults(data) {
      document.getElementById('loadingSpinner').style.display = 'none';
      document.getElementById('resultsSection').style.display = 'block';

      document.getElementById('imgNoisy').src = data.noisy_url;
      document.getElementById('imgDenoised').src = data.denoised_url;
      document.getElementById('imgNoise').src = data.noise_url;

      if (data.clean_url) {
        document.getElementById('imgClean').src = data.clean_url;
        document.getElementById('cardGroundTruth').style.display = 'block';
      } else {
        document.getElementById('cardGroundTruth').style.display = 'none';
      }

      document.getElementById('metricPsnr').innerText = data.psnr_out ? data.psnr_out.toFixed(2) + ' dB' : 'N/A';
      document.getElementById('metricSsim').innerText = data.ssim_out ? data.ssim_out.toFixed(4) : 'N/A';
      document.getElementById('metricGain').innerText = data.psnr_gain ? '+' + data.psnr_gain.toFixed(2) + ' dB' : 'N/A';
      document.getElementById('metricNoiseStd').innerText = data.noise_std ? data.noise_std.toFixed(4) : 'N/A';
    }
  </script>
</body>
</html>
"""


@app.get("/api/denoise_random")
async def denoise_random(model: str = 'wave_comp'):
    cand = glob.glob('pairs/*.npz') or glob.glob('essentials/pairs/*.npz')
    if not cand:
        return JSONResponse({"error": "No pairs found"}, status_code=404)
    choice = random.choice(cand)
    data = np.load(choice)
    noisy = data['noisy'].astype(np.float32)
    clean = data['clean'].astype(np.float32) if 'clean' in data else None

    if noisy.max() > 1.0: noisy /= 255.0
    if clean is not None and clean.max() > 1.0: clean /= 255.0

    denoiser = get_model(model)
    t_in = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        if isinstance(denoiser, (WaveCompGenerator, GeneratorUNetDual)):
            pc, pn = denoiser(t_in)
            denoised_np = np.clip(pc.squeeze().cpu().numpy(), 0.0, 1.0)
            noise_np = pn.squeeze().cpu().numpy()
        else:
            pc = denoiser(t_in)
            denoised_np = np.clip(pc.squeeze().cpu().numpy(), 0.0, 1.0)
            noise_np = noisy - denoised_np

    p_in = float(psnr(noisy, clean)) if clean is not None else None
    s_in = float(ssim(noisy, clean)) if clean is not None else None
    p_out = float(psnr(denoised_np, clean)) if clean is not None else None
    s_out = float(ssim(denoised_np, clean)) if clean is not None else None
    p_gain = float(p_out - p_in) if (p_out and p_in) else None

    # Map noise to [0, 1] for visualization
    noise_vis = (noise_np - noise_np.min()) / (noise_np.max() - noise_np.min() + 1e-8)

    return JSONResponse({
        "file": os.path.basename(choice),
        "noisy_url": array_to_base64_png(noisy),
        "denoised_url": array_to_base64_png(denoised_np),
        "noise_url": array_to_base64_png(noise_vis),
        "clean_url": array_to_base64_png(clean) if clean is not None else None,
        "psnr_in": p_in,
        "ssim_in": s_in,
        "psnr_out": p_out,
        "ssim_out": s_out,
        "psnr_gain": p_gain,
        "noise_std": float(noise_np.std())
    })


@app.post("/api/denoise_upload")
async def denoise_upload(file: UploadFile = File(...), model: str = Form('wave_comp')):
    contents = await file.read()
    filename = file.filename.lower()
    clean = None

    if filename.endswith('.npz'):
        data = np.load(io.BytesIO(contents))
        noisy = data['noisy'].astype(np.float32)
        if 'clean' in data:
            clean = data['clean'].astype(np.float32)
    else:
        img = Image.open(io.BytesIO(contents)).convert('L')
        noisy = np.array(img, dtype=np.float32)

    if noisy.max() > 1.0: noisy /= 255.0
    if clean is not None and clean.max() > 1.0: clean /= 255.0

    denoiser = get_model(model)
    t_in = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        if isinstance(denoiser, (WaveCompGenerator, GeneratorUNetDual)):
            pc, pn = denoiser(t_in)
            denoised_np = np.clip(pc.squeeze().cpu().numpy(), 0.0, 1.0)
            noise_np = pn.squeeze().cpu().numpy()
        else:
            pc = denoiser(t_in)
            denoised_np = np.clip(pc.squeeze().cpu().numpy(), 0.0, 1.0)
            noise_np = noisy - denoised_np

    p_in = float(psnr(noisy, clean)) if clean is not None else None
    s_in = float(ssim(noisy, clean)) if clean is not None else None
    p_out = float(psnr(denoised_np, clean)) if clean is not None else None
    s_out = float(ssim(denoised_np, clean)) if clean is not None else None
    p_gain = float(p_out - p_in) if (p_out and p_in) else None

    noise_vis = (noise_np - noise_np.min()) / (noise_np.max() - noise_np.min() + 1e-8)

    return JSONResponse({
        "file": file.filename,
        "noisy_url": array_to_base64_png(noisy),
        "denoised_url": array_to_base64_png(denoised_np),
        "noise_url": array_to_base64_png(noise_vis),
        "clean_url": array_to_base64_png(clean) if clean is not None else None,
        "psnr_in": p_in,
        "ssim_in": s_in,
        "psnr_out": p_out,
        "ssim_out": s_out,
        "psnr_gain": p_gain,
        "noise_std": float(noise_np.std())
    })


if __name__ == '__main__':
    print("[*] Starting Wave-CompGAN Studio at: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
