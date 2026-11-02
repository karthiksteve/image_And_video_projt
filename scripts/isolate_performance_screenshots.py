import os
import shutil

# Target directory: dedicated, clean folder with ONLY the essential performance proof screenshots
target_dirs = [
    os.path.join("performance_screenshots"),
    os.path.join("base_papers", "performance_tables_only")
]

source_dir = os.path.join("base_papers", "performance_screen_shots")

# Mapping of the exact essential performance proof screenshots
essential_files = [
    (
        "00_OUR_PAPER_Table_I_and_II_Benchmark.png",
        "01_Our_Paper_Wave_CompGAN_Benchmark_Table.png",
        "Wave-CompGAN (Ours) - Table I Benchmark & Table II Ablation"
    ),
    (
        "01_RED_CNN_Table_I_and_II_Quantitative.png",
        "02_RED_CNN_Published_Performance_Tables_I_and_II.png",
        "RED-CNN (Chen et al. 2017) - Table I (Abdominal CT) & Table II (Testing Dataset)"
    ),
    (
        "02_DnCNN_Table_II_BSD68_PSNR.png",
        "03_DnCNN_Published_Performance_Table_II.png",
        "DnCNN (Zhang et al. 2017) - Table II (BSD68 Benchmark across noise levels)"
    ),
    (
        "03_WGAN_VGG_Table_II_and_III_Quantitative.png",
        "04_WGAN_VGG_Published_Performance_Table_II_and_III.png",
        "WGAN-VGG (Yang et al. 2018) - Table II (CT Denoising Metrics) & Table III (HU Stats)"
    ),
    (
        "07_CPCE_3DCNN_Table_I_and_II_Quantitative.png",
        "05_Independent_Mayo_Clinical_Benchmark_Table_III.png",
        "CPCE 3D CNN (Shan et al. 2018) - Table III Independent Mayo CT Benchmark (RED-CNN: 31.39 dB, WGAN-VGG: 28.87 dB)"
    ),
    (
        "04_MWCNN_Table_1_Denoising_Benchmark.png",
        "06_MWCNN_Wavelet_Published_Performance_Table_1.png",
        "MWCNN (Liu et al. 2018) - Table 1 (Wavelet Denoising Benchmark)"
    ),
]

for t_dir in target_dirs:
    os.makedirs(t_dir, exist_ok=True)
    # Clear any old files
    for f in os.listdir(t_dir):
        fp = os.path.join(t_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)

    for src_name, dst_name, desc in essential_files:
        src_path = os.path.join(source_dir, src_name)
        dst_path = os.path.join(t_dir, dst_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"[{t_dir}] Copied: {dst_name}")

print("\nDone copying essential performance screenshots.")
