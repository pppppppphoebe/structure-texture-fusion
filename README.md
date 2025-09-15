

## Introduction
目標是**輸入一張 Logo（含對應 Mask）與一張材質圖**，輸出一張**在形狀與顏色色上保留 Logo 原貌、同時注入材質紋理起伏**的融合影像。方法透過在擴散模型的 self-attention 中**嵌入 \(k,v\)** 來實作結構保留與加入材質特徵，達到**結構—紋理的平衡**。

### Example
| Logo  | Mask | Texture | Output |
|---|---|---|---|
| ![set1 logo](workdir/example/img1/unitednations.jpg) | ![set1 mask](workdir/example/img1/unitednations_mask.png) | ![set1 texture](workdir/example/img1/hammered_matal1.jpg) | ![set1 out](workdir/example/img1/result_unitednations_hammered_matal1_.jpg) |
| ![set1 logo](workdir/example/img2/reebok.jpg) | ![set1 mask](workdir/example/img2/reebok_mask.png) | ![set1 texture](workdir/example/img2/quilted_01.jpg) | ![set1 out](workdir/example/img2/result_quilted_01.jpg) |
| ![set1 logo](workdir/example/img3/sprite.jpg) | ![set1 mask](workdir/example/img3/sprite_mask.png) | ![set1 texture](workdir/example/img3/yarn_08.jpg) | ![set1 out](workdir/example/img3/result_sprite_yarn_08_.jpg) |

## Setup

環境：**Python 3.10.0**、**PyTorch 2.8 + CUDA 12.8**（建議使用 Conda 建立虛擬環境）。

安裝：
```bash
pip install -r requirements.txt
```

---

## Configuration

執行請依需求設定： **`config_main.py`**

```python
# 輸出圖像結果的資料夾
out_dir = "./workdir/exp"

# 材質圖像所在的資料夾
texture_dir = "./images/Texture"

# mask 所在的資料夾
mask_dir = "./images/mask"

# logo 所在的資料夾
logo_dir = "./images/logo"

# 單張推論使用（main.py）
logo_name = "nike_01"
texture_name = "fabric_09"
```

> **命名與對應**  
> - `logo_dir/`、`texture_dir/` 放對應圖片。  
> - `mask_dir/` 中的 mask 檔名需與 `logo_name` 對應（例如 `nike_01.png`，mask為 `nike_01_mask.png` ）。

---

## Inference Options

### 1) 單張生成：`main.py`

**用途**：指定單一 `(logo_name, texture_name)` 生成結果。  
**在 `config_main.py` 需設定**：
- `out_dir`、`texture_dir`、`mask_dir`、`logo_dir`  
- `logo_name`、`texture_name`

**執行：**
```bash
python main.py
```

**輸出**：結果寫入 `out_dir/`。

---

### 2) 多張生成（按資料夾）：`main_all.py`

**用途**：遍歷資料夾執行一批生成，不需逐一改檔名。  
**在 `config_main.py` 需設定**：
- 只需設定 **資料夾相關欄位**：`out_dir`、`texture_dir`、`mask_dir`、`logo_dir`  

**執行：**
```bash
python main_all.py
```

**行為與輸出**： 
- 輸出寫入 `out_dir/`。

---

### 3) 實驗列舉所有P下的結果（Logo×Texture×P=1..49）：`main_E6_all.py`

**用途**：遍歷 `logo_dir/` 與 `texture_dir/` **所有圖片**兩兩配對，在 **p = 1 ~ 49** 的設定下逐一生成。  
**在 `config_main.py` 需設定**：
- 只需設定 **資料夾相關欄位**：`out_dir`、`texture_dir`、`mask_dir`、`logo_dir`  

**執行：**
```bash
python main_E6_all.py
```

**輸出結構**：
```
{out_dir}/
  ├─ {logo_name}/
  │    └─ {texture_name}/
  │         ├─ result_1_{S1}.png
  │         ├─ result_2_{S2}.png
  │         ├─ ...
  │         └─ result_49_{S49}.png
  ├─ ...
```

**計算實驗結果相似度數值**：
- 結果與Logo的相似度 : 在tools/E6_logo_score_all.py設定ROOT_FLODER(實驗結果的跟目錄)並執行。
- 結果與材質的相似度 : 在tools/E6_texture_score_all.py設定ROOT_FLODER(實驗結果的跟目錄)並執行。
- 數值會存放在ROOT_FLODER下的AllRersultLogoSim.xlsx和AllRersultTetxureSim.xlsx
---
## Notes  
- **VRAM <= 8G**：可使用 enable_sequential_cpu_offload() 避免記憶體不足。    
---
