# === 路徑與檔名參數設定 ===

# 輸出圖像結果的資料夾
out_dir = "./workdir/e6"

# 材質圖像所在的資料夾
texture_dir = './images/Texture_e6'

# mask所在的資料夾
mask_dir = './images/mask'

# logo所在的資料夾
logo_dir = './images/logo_e6'

# Logo 圖像與材質圖的檔案稱
logo_name = "nike_01"
texture_name = "fabric_09" 

# Logo 與其對應的 mask 檔案位置
target_image_path = f"{logo_dir}/{logo_name}.jpg"
logo_mask_path = f"{mask_dir}/{logo_name}_mask.png"

# 加入雜訊的強度（越高代表越多雜訊）
noise_level = 60

# Block ID (根據 U-Net 架構)對應的對應的Self-attention layer
block1_attn = [0,1]
block2_attn = [2,3]
block3_attn = [4,5]
block7_attn = [7,8,9]
block8_attn = [10,11,12]
block9_attn = [13,14,15]

# 實際嵌入 k,v 的 Self-attention layer
layer_idx = block8_attn+block9_attn