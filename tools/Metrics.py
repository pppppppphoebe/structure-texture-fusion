import cv2
import numpy as np
import torch
import lpips
from PIL import Image

import clip
from skimage.metrics import structural_similarity as ssim


def read_image_as_rgb(path: str) -> np.ndarray:
    """用 OpenCV 讀取並轉為 RGB (shape=(H,W,3), dtype=uint8)."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image from {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


# ---------------------------------------------------------------
# 1. SSIM
# ---------------------------------------------------------------
def compute_ssim(pathA: str, pathB: str) -> float:
    """
    以檔案路徑為輸入，計算兩張圖片之 SSIM (Structural Similarity).
    回傳 SSIM 值 (0~1, 越接近1越相似).
    """
    imgA = read_image_as_rgb(pathA)
    imgB = read_image_as_rgb(pathB)

    if imgA.shape != imgB.shape:
        raise ValueError("Images must have the same shape for SSIM calculation.")

    # scikit-image 的 structural_similarity 若是 RGB 需 multichannel=True
    # if imgA.ndim == 3 and imgA.shape[2] == 3:
    #     val_ssim = ssim(imgA, imgB, data_range=imgB.max() - imgB.min(), multichannel=True)
    # else:
    #     val_ssim = ssim(imgA, imgB, data_range=imgB.max() - imgB.min())

    val_ssim = ssim(imgA, imgB, 
                data_range=imgB.max() - imgB.min(),
                channel_axis=-1,  # 若shape是(H,W,3)
                win_size=3)

    return float(val_ssim)


# ---------------------------------------------------------------
# 2. ΔE (Lab 色差)
# ---------------------------------------------------------------
def compute_deltaE(pathA: str, pathB: str) -> float:
    """
    以檔案路徑為輸入，計算兩張圖片在 CIE Lab 空間中的平均 ΔE.
    值越小代表色彩越相近.
    """
    imgA = read_image_as_rgb(pathA)
    imgB = read_image_as_rgb(pathB)

    if imgA.shape != imgB.shape:
        raise ValueError("Images must have the same shape for DeltaE calculation.")

    # 若是 uint8, 轉 float32 [0,1]
    imgA_f = imgA.astype(np.float32) / 255.0
    imgB_f = imgB.astype(np.float32) / 255.0

    labA = cv2.cvtColor(imgA_f, cv2.COLOR_RGB2Lab)
    labB = cv2.cvtColor(imgB_f, cv2.COLOR_RGB2Lab)

    L1, a1, b1 = cv2.split(labA)
    L2, a2, b2 = cv2.split(labB)

    dL = L1 - L2
    da = a1 - a2
    db = b1 - b2
    deltaE_map = np.sqrt(dL**2 + da**2 + db**2)
    mean_deltaE = deltaE_map.mean()

    return float(mean_deltaE)


# ---------------------------------------------------------------
# 3. LPIPS
# ---------------------------------------------------------------
_lpips_model = None  # 全域物件, 避免重複載入

def compute_lpips(pathA: str, pathB: str, net: str = 'vgg') -> float:
    """
    以檔案路徑為輸入, 計算 LPIPS distance. 
    net 可選 'vgg' | 'alex' | 'squeeze'. 
    數值越小表示越相似.
    """
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net=net)
        # net='vgg' 是常用版本

    imgA = read_image_as_rgb(pathA)
    imgB = read_image_as_rgb(pathB)

    if imgA.shape != imgB.shape:
        raise ValueError("Images must have the same shape for LPIPS calculation.")

    # 轉成 Tensor: shape=(1,3,H,W), 並歸一化到 [-1,1]
    imgA_t = torch.Tensor(imgA).permute(2,0,1).unsqueeze(0)  # (1,3,H,W)
    imgB_t = torch.Tensor(imgB).permute(2,0,1).unsqueeze(0)
    imgA_t = imgA_t / 127.5 - 1.0
    imgB_t = imgB_t / 127.5 - 1.0

    with torch.no_grad():
        dist = _lpips_model(imgA_t, imgB_t)  # shape=(1,)
    return float(dist.item())


# ---------------------------------------------------------------
# 4. CLIP Cosine Similarity
# ---------------------------------------------------------------
_clip_model = None
_clip_preprocess = None

def compute_clip_cosine(pathA: str, pathB: str, device: str = 'cpu') -> float:
    """
    以檔案路徑為輸入, 計算 CLIP image embedding 的 cos sim.
    數值範圍約 -1~+1, 越大表示越相似 (在 CLIP 語意空間).
    """
    global _clip_model, _clip_preprocess
    if _clip_model is None or _clip_preprocess is None:
        _clip_model, _clip_preprocess = clip.load("ViT-B/32", device=device)
        _clip_model.eval()

    # 讀取
    imgA = read_image_as_rgb(pathA)
    imgB = read_image_as_rgb(pathB)

    # 轉為 PIL
    pilA = Image.fromarray(imgA)
    pilB = Image.fromarray(imgB)

    # preprocess
    inputA = _clip_preprocess(pilA).unsqueeze(0).to(device)
    inputB = _clip_preprocess(pilB).unsqueeze(0).to(device)

    with torch.no_grad():
        featA = _clip_model.encode_image(inputA)
        featB = _clip_model.encode_image(inputB)

        # 正規化 embedding
        featA = featA / featA.norm(dim=-1, keepdim=True)
        featB = featB / featB.norm(dim=-1, keepdim=True)

        cos_sim = (featA * featB).sum(dim=-1)  # (1,)

    return float(cos_sim.item())


# ---------------------------------------------------------------
# Main 測試
# ---------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python measure_eval.py <imgA_path> <imgB_path>")
        sys.exit(1)

    pathA = sys.argv[1]
    pathB = sys.argv[2]

    # 計算 SSIM
    val_ssim = compute_ssim(pathA, pathB)
    print(f"SSIM: {val_ssim:.4f}")

    # ΔE
    val_deltaE = compute_deltaE(pathA, pathB)
    print(f"DeltaE: {val_deltaE:.4f}")

    # LPIPS
    val_lpips = compute_lpips(pathA, pathB, net='vgg')
    print(f"LPIPS: {val_lpips:.4f}")

    # CLIP cos
    val_clip = ccompute_clip_cosine(pathA, pathB, device='cpu')
    print(f"CLIP Cosine Similarity: {val_clip:.4f}")
