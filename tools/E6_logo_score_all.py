# %%writefile recompute_all_logos_metrics_core.py
import os
import re
from glob import glob

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from PIL import Image
import metrics_core

# ---- import our GPU metrics toolkit ----
from metrics_core import (
    ensure_01, ensure_3ch, resize_with_antialias,
    ssim, psnr,
    lpips_distance, clip_image_image_similarity,
    histogram_similarity, ciede2000_deltaE,
)

# ================== 路徑設定（請依你的環境修改） ==================
ROOT_LOGO_FOLDERS = r"./workdir/e6"   # 含多個 logo 的總資料夾
TARGET_LOGO_DIR   = r"/images/logo"  # 放各 logo 原圖與 _mask.* 的資料夾
ALL_SUMMARY_XLSX  = os.path.join(ROOT_LOGO_FOLDERS, "AllLogos_metrics_core.xlsx")
IMAGE_SIZE = 512

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================== 小工具 ==================
def load_rgb_tensor(path, size=IMAGE_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    ten = torch.from_numpy(np.array(img)).permute(2,0,1).float() / 255.0  # (3,H,W) in [0,1]
    return img, ten.unsqueeze(0)  # (1,3,H,W)

def try_load_mask_for_logo(target_path, size=IMAGE_SIZE):
    """給定 target_path（logo 原圖），自動找同名 *_mask.*；找不到則回傳全 1 mask。"""
    # root, _ = os.path.splitext(target_path)
    # cands = [root + "_mask.png", root + "_mask.jpg", root + "_mask.jpeg"]
    # for p in cands:
    #     if os.path.exists(p):
    #         m = Image.open(p).convert("L").resize((size, size), Image.LANCZOS)
    #         m = torch.from_numpy(np.array(m)).float()/255.0
    #         m = (m > 0.5).float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    #         return m.to(DEVICE)
    #print(f"[提示] 找不到 logo mask（{root}_mask.*），HistSim/ΔE00 退回整張圖。")
    return torch.ones(1,1,size,size, dtype=torch.float32, device=DEVICE)

def extract_p_safe(path):
    """從 result_XX_Y.jpg 取出 p=XX；取不到回傳 inf 以便排最後。"""
    m = re.search(r"result_(\d+)_\d+", os.path.basename(path))
    return int(m.group(1)) if m else float("inf")

def find_target_logo_path(logo_name):
    """在 TARGET_LOGO_DIR 下找 <logo>.(jpg|png|jpeg)"""
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        p = os.path.join(TARGET_LOGO_DIR, logo_name + ext)
        if os.path.exists(p):
            return p
    return None

# ================== 核心：處理單一 logo ==================
def process_one_logo(logo_name, logo_folder, target_path):
    """
    logo_folder: 例如 C:/.../Texture/maxxis
    target_path: 例如 D:/.../images/logo/maxxis.jpg
    會回傳每個 metric 的 DataFrame（index=p，columns=材質名），並把每個 logo 自己的 Excel 存到 logo_folder。
    """
    print(f"\n=== 處理 Logo: {logo_name} ===")
    _, target = load_rgb_tensor(target_path, IMAGE_SIZE)
    target = target.to(DEVICE)
    mask = try_load_mask_for_logo(target_path, IMAGE_SIZE)  # 注意：給 target_path

    metrics = ["SSIM", "LPIPS", "CLIP", "MSE", "PSNR", "HistogramSim", "CIEDE2000"]
    metric_tables = {m: pd.DataFrame() for m in metrics}

    # 逐材質資料夾
    for material_name in sorted(os.listdir(logo_folder)):
        material_path = os.path.join(logo_folder, material_name)
        if not os.path.isdir(material_path):
            continue

        image_paths = sorted(
            glob(os.path.join(material_path, "result_*.jpg")),
            key=extract_p_safe
        )
        if not image_paths:
            continue

        rows_p = []
        vals = {m: [] for m in metrics}

        for img_path in image_paths:
            m = re.search(r"result_(\d+)_\d+\.jpg", os.path.basename(img_path))
            if not m:
                print(f"⛔ 檔名格式不符，已跳過：{img_path}")
                continue
            p = int(m.group(1))
            rows_p.append(p)

            try:
                _, img = load_rgb_tensor(img_path, IMAGE_SIZE)
            except Exception as e:
                print(f"讀圖失敗，跳過 {img_path}: {e}")
                continue
            img = img.to(DEVICE)

            with torch.no_grad():
                # --- 全圖指標 ---
                ssim_val = float(ssim(img, target).item())
                psnr_val = float(psnr(img, target).item())
                mse_01   = F.mse_loss(img, target).item()
                mse_255  = mse_01 * (255.0**2)

                try:
                    lpips_val = float(lpips_distance(img, target).item())
                except Exception:
                    lpips_val = np.nan
                try:
                    clip_val = float(clip_image_image_similarity(img, target).item())
                except Exception:
                    clip_val = np.nan

                # --- 掩膜區域（若無 mask 則為整張） ---
                try:
                    hist_sim_val = float(
                        histogram_similarity(img, target, mask=mask, bins=32, space="lab").item()
                    )
                except Exception:
                    hist_sim_val = np.nan
                ciede_val = float(ciede2000_deltaE(img, target, mask=mask).item())

            # 收集（可視需求做四捨五入）
            vals["SSIM"].append(round(ssim_val, 4))
            vals["LPIPS"].append(round(lpips_val, 4) if not np.isnan(lpips_val) else np.nan)
            vals["CLIP"].append(round(clip_val, 4) if not np.isnan(clip_val) else np.nan)
            vals["MSE"].append(round(mse_255, 2))
            vals["PSNR"].append(round(psnr_val, 2))
            vals["HistogramSim"].append(round(hist_sim_val, 4) if not np.isnan(hist_sim_val) else np.nan)
            vals["CIEDE2000"].append(round(ciede_val, 2))

        # 填入各 metric 的表（index=p；column=材質名）
        for mname in metrics:
            df = pd.DataFrame({material_name: vals[mname]}, index=rows_p)
            metric_tables[mname] = pd.concat([metric_tables[mname], df], axis=1)

    # 輸出單一 logo 的 Excel
    output_excel = os.path.join(logo_folder, f"{logo_name}_metrics_core.xlsx")
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        for m in metrics:
            metric_tables[m].sort_index().to_excel(writer, sheet_name=m)
    print(f"✅ 已輸出：{output_excel}")

    return metric_tables  # 給總表彙整用

# ================== 入口：遍歷所有 logo ==================
def main():
    print("Device:", DEVICE)
    if not os.path.isdir(ROOT_LOGO_FOLDERS):
        raise FileNotFoundError(f"找不到 ROOT_LOGO_FOLDERS：{ROOT_LOGO_FOLDERS}")
    if not os.path.isdir(TARGET_LOGO_DIR):
        raise FileNotFoundError(f"找不到 TARGET_LOGO_DIR：{TARGET_LOGO_DIR}")

    # 用來做總表彙整：每個 metric 對應一個 DataFrame，欄位為 MultiIndex (logo, material)
    metrics = ["SSIM", "LPIPS", "CLIP", "MSE", "PSNR", "HistogramSim", "CIEDE2000"]
    agg_tables = {m: pd.DataFrame() for m in metrics}

    # 遍歷所有 logo 資料夾（只看第一層）
    for logo_name in sorted(os.listdir(ROOT_LOGO_FOLDERS)):
        logo_folder = os.path.join(ROOT_LOGO_FOLDERS, logo_name)
        if not os.path.isdir(logo_folder):
            continue

        target_path = find_target_logo_path(logo_name)
        if target_path is None:
            print(f"⚠️  找不到目標 logo 圖：{logo_name}，已跳過（請放在 {TARGET_LOGO_DIR}/）。")
            continue

        # 跑單一 logo
        per_logo_tables = process_one_logo(logo_name, logo_folder, target_path)

        # 併入總表：把欄位改成 MultiIndex (logo, material)
        for m in metrics:
            df = per_logo_tables[m].copy()
            # 建立 MultiIndex 欄位：第一層是 logo_name，第二層是材質名
            df.columns = pd.MultiIndex.from_product([[logo_name], df.columns])
            # 以 p 為 index 合併
            agg_tables[m] = pd.concat([agg_tables[m], df], axis=1)

    # 輸出總表（每個 metric 一個 sheet）
    if any(len(t.columns) > 0 for t in agg_tables.values()):
        with pd.ExcelWriter(ALL_SUMMARY_XLSX, engine="openpyxl") as writer:
            for m in metrics:
                # 依 p 排序；若不同 logo 的 p 範圍不同會自動外連結
                agg_tables[m].sort_index().to_excel(writer, sheet_name=m)
        print(f"\n📒 已輸出總表：{ALL_SUMMARY_XLSX}")
    else:
        print("\n（未找到可彙整的結果，可能所有 logo 都被跳過）")

if __name__ == "__main__":
    main()
