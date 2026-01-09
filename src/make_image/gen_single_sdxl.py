import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, AutoencoderKL
from diffusers.utils import load_image
from controlnet_aux import OpenposeDetector # 骨格抽出用
import os

# ==========================================
# 1. 設定エリア (ここを書き換えてください)
# ==========================================
# 参考画像のポーズを取らせる

# ① 参考にする画像 (ドラマのワンシーンやポーズ写真)
REF_IMAGE_PATH = "/Users/yjiro0403/Works/CreateLoRa/img/sample_scene/from_back.png"

# ② あなたのLoRAファイル (1人分)
LORA_PATH = "/Users/yjiro0403/Works/CreateLoRa/lora/sdxl/seaart_mai_shiraishi.safetensors"

# ③ ベースモデル (実写系 SDXL: RealVisXL V4.0など)
BASE_MODEL_ID = "SG161222/RealVisXL_V4.0"

# ④ プロンプト (LoRAのトリガーワードを忘れずに！)
# 例: "sks woman" がトリガーなら必ず入れる
PROMPT = "sks woman, masterpiece, best quality, 8k, ultra realistic, dslr, soft lighting"

# ネガティブプロンプト
NEGATIVE_PROMPT = "anime, cartoon, graphic, text, painting, crayon, graphite, abstract, glitch, deformed, mutated, ugly, disfigured"

# 保存ファイル名
OUTPUT_FILENAME = "result_single_pose.png"

# ==========================================
# 2. 生成ロジック
# ==========================================
def generate():
    print("--- 処理開始 ---")

    # GPUチェック (Mac)
    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
        print("Mac GPU (MPS) を使用します")
    else:
        print("GPUが見つかりません。CPUで実行します(遅いです)")
        device = "cpu"
        dtype = torch.float32

    # --------------------------------------
    # A. ポーズの抽出 (プリプロセス)
    # --------------------------------------
    print(f"参考画像を読み込み中: {REF_IMAGE_PATH}")
    if not os.path.exists(REF_IMAGE_PATH):
        print("エラー: 参考画像が見つかりません！")
        return

    ref_image = load_image(REF_IMAGE_PATH)

    print("画像から骨格(棒人間)を抽出中...")
    # OpenPose検出器をダウンロード＆実行
    detector = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
    
    # 骨格画像を生成 (AIへの入力用)
    pose_image = detector(ref_image)
    
    # 確認用に骨格画像を保存 (どんなポーズとして認識されたか確認できます)
    pose_image.save("debug_skeleton.png")
    print("骨格データを debug_skeleton.png に保存しました。")

    # --------------------------------------
    # B. パイプライン構築
    # --------------------------------------
    print(f"モデルをロード中... (初回は数GBのダウンロードが発生します)")

    # ControlNetモデル (SDXL用のOpenPose)
    controlnet = ControlNetModel.from_pretrained(
        "thibaud/controlnet-openpose-sdxl-1.0",
        torch_dtype=dtype,
        use_safetensors=True
    )

    # 生成パイプライン
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        BASE_MODEL_ID,
        controlnet=controlnet,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    
    # Mac最適化
    pipe.to(device)
    
    # LoRAロード
    if os.path.exists(LORA_PATH):
        print(f"LoRAを適用中: {LORA_PATH}")
        pipe.load_lora_weights(os.path.dirname(LORA_PATH), weight_name=os.path.basename(LORA_PATH))
    else:
        print("★警告: LoRAファイルが見つかりません。LoRAなしで実行します。")

    # --------------------------------------
    # C. 生成実行
    # --------------------------------------
    print("画像を生成中...")
    
    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=pose_image,                 # ここで骨格を渡す
        controlnet_conditioning_scale=1.0,# 1.0ならポーズ完全一致、下げると少し自由に
        num_inference_steps=30,
        guidance_scale=7.0,
        width=1024, # SDXL推奨サイズ
        height=1024,
    ).images[0]

    image.save(OUTPUT_FILENAME)
    print(f"--- 完了 ---")
    print(f"生成画像: {OUTPUT_FILENAME}")

if __name__ == "__main__":
    generate()