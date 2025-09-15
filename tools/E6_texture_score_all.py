# %%writefile recompute_all_logos_texture_metrics.py
"""
遍歷 ROOT_FOLDERS 目錄下的所有 logo 資料夾，逐一計算：
  - SSIM_Full, SSIM_Patch
  - LPIPS_Full, LPIPS_Patch
  - CLIP_Full, CLIP_Patch
每個 logo 會輸出一份 Excel（放在該 logo 資料夾內），
同時在 ROOT_FOLDERS 下彙整成 AllLogos_Texture.xlsx（欄為 (logo, material)，列為 P）。
資料夾結構：
ROOT_FOLDERS/
  ├─ <logo_name>/
  │    ├─ <material_name>/
  │    │    ├─ <material_name>.jpg         # 該材質的參考圖
  │    │    ├─ result_<P>_<S>.jpg        # 你的生成結果（P=1~49）
  │    │    └─ ...
  │    └─ ...
  └─ ...
"""
import os, re, gc, torch, lpips, clip
import pandas as pd
from glob import glob
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.nn.functional import cosine_similarity
import piq  # pip install piq
import torch.nn.functional as F

# ===================== 參數設定 =====================
ROOT_FOLDERS   = r"./workdir/e6"            # 含多個 logo 的根路徑
IMAGE_SIZE   = 512                         # 需為 PATCH_SIZE 的整數倍
PATCH_SIZE   = 64
CLIP_BACKBONE = "ViT-B/32"
OUTPUT_ALL_XLSX = os.path.join(ROOT_FOLDERS, "AllRersultTextureSim.xlsx")

# 是否啟用 GramLoss（需額外 VGG 與較大算力；預設關）
ENABLE_GRAM = False

# ===================== 輔助函式 =====================
def extract_p_safe(path):
    m = re.search(r"result_(\d+)_\d+", os.path.basename(path))
    return int(m.group(1)) if m else float("inf")

def load_image_tensor(path, image_size=IMAGE_SIZE, device="cpu"):
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=Image.LANCZOS),
        transforms.ToTensor()
    ])
    ten = tfm(img).unsqueeze(0).to(device)  # (1,3,H,W) in [0,1]
    return img, ten

def split_patches_tensor(img_tensor, patch_size=PATCH_SIZE):
    # img_tensor: (1,3,H,W)
    patches = img_tensor.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.contiguous().view(-1, 3, patch_size, patch_size)  # (n,3,ps,ps)
    return patches

@torch.no_grad()
def pairwise_mean_ssim(piq_ssim_fn, A, B, data_range=1.0, chunk=64):
    # A,B: (n,3,H,W)
    n = A.size(0)
    total = 0.0
    for i in range(n):
        a_i = A[i].unsqueeze(0).repeat(n, 1, 1, 1)  # (n,3,H,W)
        s = 0.0
        for st in range(0, n, chunk):
            ed = min(st+chunk, n)
            s += piq_ssim_fn(a_i[st:ed], B[st:ed], data_range=data_range).sum().item()
        total += s
    return total / (n * n)

@torch.no_grad()
def pairwise_mean_lpips(lpips_model, A, B, chunk=64):
    n = A.size(0)
    total = 0.0
    for i in range(n):
        a_i = A[i].unsqueeze(0).repeat(n, 1, 1, 1)
        s = 0.0
        for st in range(0, n, chunk):
            ed = min(st+chunk, n)
            s += lpips_model(a_i[st:ed], B[st:ed]).sum().item()
        total += s
    return total / (n * n)

@torch.no_grad()
def pairwise_mean_clip_cos(clip_model, preprocess_clip, A, B, device, chunk=64):
    # A,B: (n,3,H,W) tensor in [0,1]
    def patches_to_clip_feats(patches):
        imgs = [preprocess_clip(transforms.ToPILImage()(p.cpu())) for p in patches]
        feats = []
        for st in range(0, len(imgs), chunk):
            ed = min(st+chunk, len(imgs))
            batch = torch.stack(imgs[st:ed]).to(device)
            feats.append(clip_model.encode_image(batch))
        feats = torch.cat(feats, dim=0)  # (n,d)
        feats = F.normalize(feats, dim=1)
        return feats
    fA = patches_to_clip_feats(A)
    fB = patches_to_clip_feats(B)
    sim_mat = fA @ fB.t()                # (n,n)
    return sim_mat.mean().item()

def build_df(table):
    """table: dict[material][p] = value -> DataFrame with 'P' column"""
    all_p = sorted({p for scores in table.values() for p in scores})
    df = pd.DataFrame({"P": all_p})
    for material, scores in table.items():
        df[material] = [scores.get(p, None) for p in all_p]
    return df

# =====================（可選）GramLoss =====================
if ENABLE_GRAM:
    from torchvision import models
    class VGG19Features(torch.nn.Module):
        def __init__(self, selected_layers=['1','3','6','8','22']):
            super().__init__()
            self.vgg_layers = models.vgg19(pretrained=True).features[:max(map(int, selected_layers)) + 1]
            self.selected_layers = [int(i) for i in selected_layers]
            for p in self.vgg_layers.parameters():
                p.requires_grad = False
        def forward(self, x):
            feats = []
            for i, layer in enumerate(self.vgg_layers):
                x = layer(x)
                if i in self.selected_layers:
                    feats.append(x)
            return feats
    def gram_matrix_batch(features):
        b, c, h, w = features.size()
        f = features.view(b, c, h * w)
        G = torch.bmm(f, f.transpose(1, 2)) / (c * h * w)
        return G
    def compute_gram_loss_batch(img1_batch, img2_batch, model):
        f1 = model(img1_batch)
        f2 = model(img2_batch)
        loss = 0.0
        for a, b in zip(f1, f2):
            G1 = gram_matrix_batch(a)
            G2 = gram_matrix_batch(b)
            loss += F.mse_loss(G1, G2)
        return loss.item() / img1_batch.size(0)
    @torch.no_grad()
    def pairwise_mean_gram(VGG, A, B, chunk=32):
        n = A.size(0)
        total = 0.0
        for i in range(n):
            a_i = A[i].unsqueeze(0).repeat(n, 1, 1, 1)
            s = 0.0
            for st in range(0, n, chunk):
                ed = min(st+chunk, n)
                s += compute_gram_loss_batch(B[st:ed], a_i[st:ed], VGG) * (ed - st)
            total += s
        return total / (n * n)

# ===================== 主流程 =====================
def process_one_logo(logo_dir, device):
    """
    給一個 logo 目錄（包含多個材質子資料夾），回傳每個 metric 的 dict[material][p]=value，
    並在該 logo 目錄下輸出 Texture.xlsx。
    """
    METRIC_KEYS = ["SSIM_Full","SSIM_Patch","LPIPS_Full","LPIPS_Patch","CLIP_Full","CLIP_Patch"]
    if ENABLE_GRAM:
        METRIC_KEYS += ["GramLoss_Full","GramLoss_Patch"]
    tables = {k: {} for k in METRIC_KEYS}

    # 模型（放在這裡可避免跨 logo 佔顯存；如要共用可移到外層）
    lpips_model = lpips.LPIPS(net='alex').to(device)
    clip_model, preprocess_clip = clip.load(CLIP_BACKBONE, device=device)
    if ENABLE_GRAM:
        vgg_model = VGG19Features().to(device)

    # 逐材質子資料夾
    for material in tqdm(sorted(os.listdir(logo_dir)), desc=f"[{os.path.basename(logo_dir)}] materials", leave=False):
        mat_dir = os.path.join(logo_dir, material)
        if not os.path.isdir(mat_dir):
            continue

        # 參考材質圖（<material>.jpg）
        tex_path = os.path.join(mat_dir, f"{material}.jpg")
        if not os.path.exists(tex_path):
            continue

        tex_img, tex_tensor = load_image_tensor(tex_path, IMAGE_SIZE, device)
        tex_patches = split_patches_tensor(tex_tensor)  # (n,3,ps,ps)

        # 生成結果
        image_paths = sorted(glob(os.path.join(mat_dir, "result_*.jpg")), key=extract_p_safe)
        for file in image_paths:
            m = re.search(r"result_(\d+)_\d+\.jpg", os.path.basename(file))
            if not m:
                continue
            p = int(m.group(1))

            res_img, res_tensor = load_image_tensor(file, IMAGE_SIZE, device)
            res_patches = split_patches_tensor(res_tensor)

            # Patch 指標
            ssim_patch  = pairwise_mean_ssim(piq.ssim, res_patches, tex_patches, data_range=1.0, chunk=64)
            lpips_patch = pairwise_mean_lpips(lpips_model, res_patches, tex_patches, chunk=64)
            clip_patch  = pairwise_mean_clip_cos(clip_model, preprocess_clip, res_patches, tex_patches, device, chunk=64)

            # Full-image 指標
            ssim_full  = piq.ssim(res_tensor, tex_tensor, data_range=1.0).item()
            lpips_full = lpips_model(res_tensor, tex_tensor).item()
            with torch.no_grad():
                t_clip_full = preprocess_clip(tex_img).unsqueeze(0).to(device)
                r_clip_full = preprocess_clip(res_img).unsqueeze(0).to(device)
                t_feat = clip_model.encode_image(t_clip_full)
                r_feat = clip_model.encode_image(r_clip_full)
                clip_full = cosine_similarity(t_feat, r_feat).item()

            # Gram（可選）
            if ENABLE_GRAM:
                gram_full  = compute_gram_loss_batch(tex_tensor, res_tensor, vgg_model)
                gram_patch = pairwise_mean_gram(vgg_model, res_patches, tex_patches, chunk=32)

            # 收集
            for k, v in [
                ("SSIM_Full", ssim_full), ("SSIM_Patch", ssim_patch),
                ("LPIPS_Full", lpips_full), ("LPIPS_Patch", lpips_patch),
                ("CLIP_Full", clip_full),   ("CLIP_Patch", clip_patch),
            ]:
                tables[k].setdefault(material, {})[p] = float(v)
            if ENABLE_GRAM:
                tables["GramLoss_Full"].setdefault(material, {})[p] = float(gram_full)
                tables["GramLoss_Patch"].setdefault(material, {})[p] = float(gram_patch)

            # 釋放暫存
            del res_tensor, res_patches, res_img
            torch.cuda.empty_cache() if device.type == "cuda" else None

        del tex_tensor, tex_patches, tex_img
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # 輸出單一 logo 的 Excel
    per_logo_xlsx = os.path.join(logo_dir, "Texture.xlsx")
    with pd.ExcelWriter(per_logo_xlsx) as writer:
        for key, table in tables.items():
            build_df(table).to_excel(writer, sheet_name=key, index=False)
    return tables, per_logo_xlsx

# ===================== 執行：遍歷所有 logo =====================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if not os.path.isdir(ROOT_FOLDERS):
        raise FileNotFoundError(f"找不到 ROOT_FOLDERS: {ROOT_FOLDERS}")

    # 彙整表：每個 metric 一個 DataFrame，欄位為 MultiIndex (logo, material)
    METRIC_KEYS = ["SSIM_Full","SSIM_Patch","LPIPS_Full","LPIPS_Patch","CLIP_Full","CLIP_Patch"]
    if ENABLE_GRAM:
        METRIC_KEYS += ["GramLoss_Full","GramLoss_Patch"]
    agg_tables = {k: pd.DataFrame() for k in METRIC_KEYS}

    logo_dirs = [d for d in sorted(os.listdir(ROOT_FOLDERS)) if os.path.isdir(os.path.join(ROOT_FOLDERS, d))]
    for logo_name in tqdm(logo_dirs, desc="Logos"):
        logo_dir = os.path.join(ROOT_FOLDERS, logo_name)
        try:
            per_tables, per_logo_xlsx = process_one_logo(logo_dir, device)
            print(f"{logo_name}: 輸出 {per_logo_xlsx}")
        except Exception as e:
            print(f"{logo_name}: 發生錯誤，已跳過 -> {e}")
            continue

        # 併入總表
        for key in METRIC_KEYS:
            df = build_df(per_tables[key])   # 'P' + materials
            df = df.set_index("P")
            # 兩層欄位：第一層 logo，第二層 material
            df.columns = pd.MultiIndex.from_product([[logo_name], df.columns])
            agg_tables[key] = pd.concat([agg_tables[key], df], axis=1)

        # 清理
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 輸出總表
    if any(len(t.columns) > 0 for t in agg_tables.values()):
        with pd.ExcelWriter(OUTPUT_ALL_XLSX) as writer:
            for key, df in agg_tables.items():
                df.sort_index().to_excel(writer, sheet_name=key)
        print(f"\n📒 已輸出總表：{OUTPUT_ALL_XLSX}")

if __name__ == "__main__":
    main()
