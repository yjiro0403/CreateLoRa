import os
import subprocess
import sys

# ==========================================
# 1. 設定エリア (ここを書き換えてください)
# ==========================================
# GoogleドライブのファイルID (画像zip)
GDRIVE_FILE_ID = "ここにGoogleドライブIDを貼り付け"

# プロジェクト名 (例: my_friend_sdxl)
PROJECT_NAME = "my_friend_sdxl" 

# ==========================================
# 2. SDXL用の設定 (ここが重要)
# ==========================================
# SDXLの実写系ベースモデル (RealVisXL V4.0)
MODEL_URL = "https://huggingface.co/SG161222/RealVisXL_V4.0/resolve/main/RealVisXL_V4.0.safetensors"
BASE_MODEL_PATH = "/workspace/models/RealVisXL_V4.0.safetensors"

# 各種パス
KOHYA_DIR = "/workspace/kohya_ss"
SD_SCRIPTS_DIR = os.path.join(KOHYA_DIR, "sd-scripts")
OUTPUT_DIR = f"/workspace/output/{PROJECT_NAME}"
IMG_DIR = f"/workspace/data/{PROJECT_NAME}/img"

# ==========================================
# 3. 準備処理
# ==========================================
def install_gdown():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])

def setup_environment():
    print("--- SDXL学習環境セットアップ ---")
    
    try:
        import gdown
    except ImportError:
        install_gdown()
        import gdown

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("/workspace/models", exist_ok=True)

    # モデルDL
    if not os.path.exists(BASE_MODEL_PATH):
        print(f"SDXLモデルをダウンロード中... (約6GB)")
        subprocess.run(["wget", "-O", BASE_MODEL_PATH, MODEL_URL], check=True)

    # データDL
    zip_path = f"/workspace/data/{PROJECT_NAME}/dataset.zip"
    if GDRIVE_FILE_ID and "ここに" not in GDRIVE_FILE_ID:
        print(f"学習データをダウンロード中...")
        url = f'https://drive.google.com/uc?id={GDRIVE_FILE_ID}'
        gdown.download(url, zip_path, quiet=False)
        
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(IMG_DIR)
    else:
        print("エラー: GoogleドライブIDが設定されていません")
        sys.exit(1)

    return IMG_DIR

# ==========================================
# 4. SDXL学習実行
# ==========================================
def run_training(train_data_dir):
    print("--- SDXL学習開始 ---")
    os.chdir(SD_SCRIPTS_DIR)

    # SDXL用の学習コマンド (sd-scripts/sdxl_train_network.py)
    command = [
        "accelerate", "launch",
        "--num_cpu_threads_per_process=2",
        "sdxl_train_network.py",                  # ★ここがSDXL専用
        f"--pretrained_model_name_or_path={BASE_MODEL_PATH}",
        f"--train_data_dir={train_data_dir}",
        f"--output_dir={OUTPUT_DIR}",
        f"--output_name={PROJECT_NAME}",
        "--network_module=networks.lora",
        "--learning_rate=1e-4",                   # SDXLは少し低めが良い
        "--max_train_epochs=10",                  # 画像枚数に応じて調整(10-15推奨)
        "--train_batch_size=1",                   # VRAM節約のため1推奨
        "--save_every_n_epochs=1",
        "--save_model_as=safetensors",
        "--mixed_precision=fp16",
        "--xformers",
        "--cache_latents",
        "--cache_latents_to_disk",
        "--gradient_checkpointing",               # メモリ節約必須
        "--network_dim=32",                       # SDXLは32-128くらい
        "--network_alpha=16"
    ]

    print("コマンド実行中...")
    subprocess.run(command, check=True)
    print(f"学習完了: {OUTPUT_DIR}/{PROJECT_NAME}.safetensors")

if __name__ == "__main__":
    img_directory = setup_environment()
    run_training(img_directory)