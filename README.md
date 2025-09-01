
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

### 1) 單張推論：`main.py`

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

### 2) 批次推論（按資料夾）：`main_all.py`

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

---

## Notes  
- **GPU 設定**：可用 `CUDA_VISIBLE_DEVICES` 指定 GPU；或於程式內設定 `device`。    

---
