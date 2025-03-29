import os
import cv2
import torch
import torchvision
import pandas as pd
from tqdm import tqdm
import numpy as np
import scipy.signal
from PIL import Image
import torch.nn.functional as F
from diffusers import DDIMScheduler
from torchvision.io import read_image
from torchvision.utils import save_image
from masactrl.masactrl import MutualSelfAttentionControl
from masactrl.diffuser_utils_inversion_kv import MasaCtrlPipeline
from masactrl.masactrl_utils import regiter_attention_editor_diffusers
from masactrl.masactrl_inversion import MutualSelfAttentionControlInversion
from tools.Metrics import compute_deltaE, compute_clip_cosine, compute_lpips, compute_ssim

#使用第二顆gpu
device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")

def save_values_to_txt(file_path, value1, value2, value3, labels=("P1", "S1", "R1")):
    with open(file_path, "w") as f:
        f.write(f"{labels[0]}: {value1}\n")
        f.write(f"{labels[1]}: {value2}\n")
        f.write(f"{labels[2]}: {value3}\n")
    print(f"Values saved to {file_path}")

def rotate_image(image_path, angles):
    """
    angles (list): 要旋轉得角度（例如 [45, 90, 180]）。
    """
    image = load_image(image_path,512,device)
    rotated_tensors = []
    for angle in angles:
        rotated_image = torchvision.transforms.functional.rotate(image, angle, expand=False)
        rotated_tensors.append(rotated_image)

    return rotated_tensors

def load_image(image_path, res, device):
    image = read_image(image_path)
    image = image[:3].unsqueeze_(0).float() / 127.5 - 1.  # [-1, 1]
    image = F.interpolate(image, (res, res))
    image = image.to(device)
    return image

def save_similarity(startstep,endstep,lipis_values,l2_values,clip_values,filepath):
    steps = list(range(startstep, endstep-1))  # Step从15到35

    # 创建一个字典来存放数据
    data = {
        'Step': steps,
        'Lipis': lipis_values,
        'L2': l2_values,
        'Clip': clip_values
    }
    df = pd.DataFrame(data)
    df.to_excel(filepath, index=False)


def add_noise(path,noise_level,output,mask_path,only_bg = False):
    image = Image.open(path)
    image = image.convert("RGB")  
    image_array = np.array(image)
    height, width, channels = image_array.shape

    mask = Image.open(mask_path)
    mask = mask.convert("L").resize((height,width))
    mask_array = np.array(mask) / 255.0  
    mask_array = np.expand_dims(mask_array, axis=-1) 

    noise = np.random.randint(-noise_level, noise_level, (height, width, channels), dtype=np.int16)

    if only_bg:
        noise = noise*(1-mask_array) 

    noisy_image_array = image_array.astype(np.int16) + noise
    noisy_image_array = np.clip(noisy_image_array, 0, 255).astype(np.uint8)
    noisy_image = Image.fromarray(noisy_image_array)
    noisy_image.save(output)


def get_jpg_filenames(folder_path):
    jpg_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith('.jpg'):  # 检查是否是 .jpg 文件（忽略大小写）
            jpg_files.append(os.path.splitext(file)[0])
    return jpg_files
    
def save_experiment_log(excel_path, logs):
    """
    將實驗資料存到 Excel 檔 (xlsx).
    
    excel_path: 輸出檔名 (str), e.g. "my_experiments.xlsx"
    logs: list of dict，每個 dict 代表一筆紀錄.
        範例: 
        logs = [
          {
            "step_start_injection": 10,
            "difference": 0.1234,
            "clip_score": 0.88,
            "ssim": 0.91,
            "lpips": 0.12,
            "deltaE": 3.45,
          },
          ...
        ]
    """
    # 將 logs 轉成 DataFrame
    df = pd.DataFrame(logs)
    
    df.to_excel(excel_path, index=False)
    print(f"已儲存實驗紀錄到 {excel_path}")

# ================================== change config here! ========================================

P1,P2 = 50,50
S1,S2 = 50,50
thres1,thres2 = 0,0
res_block = "res_block1"
attn_block = ""#"attn_block89"
inv = False

# 圖片存放位置
out_dir = "./workdir/exp/"
res_feature_dir = "./workdir/resblock_feature/"

logo_name = "genshin_01"#"mcdonald_01" 
texture_name = "quilted_01"#"fabric_12" #"yarn_01"
texture_dir = './images/Texture'
texture_name_list = get_jpg_filenames(texture_dir)

target_image_path = os.path.join("./images/Logo/", f"{logo_name}.jpg") #'./images/Logo/adidas_02.jpg'
logo_mask_path = os.path.join("./images/mask/", f"{logo_name}.jpg") #'./images/mask/adidas_02.jpg'

#加入noise擾動的量
noise_level = 60

# 建構一個新資料夾儲存Result
os.makedirs(out_dir, exist_ok=True)
sample_count = len(os.listdir(out_dir))
out_dir = os.path.join(out_dir, f"Sample_{sample_count}_{logo_name}_e5")
os.makedirs(out_dir, exist_ok=True)

#Logo
add_noise(target_image_path,noise_level,os.path.join(out_dir, f"target.jpg"),logo_mask_path)
target_image = load_image(os.path.join(out_dir, f"target.jpg"), 512, device)

#Block
block1_res = [0,1] 
block2_res = [2,3]
block3_res = [4,5]
block4_res = [6,7]
block6_res = [10,11,12]
block7_res = [13,14,15]
block8_res = [16,17,18]
block9_res = [19,20,21]

block1_attn = [0,1]
block2_attn = [2,3]
block3_attn = [4,5]
block7_attn = [7,8,9]
block8_attn = [10,11,12]
block9_attn = [13,14,15]

layer_idx = block8_attn+block9_attn

experiment_data = []

# ================================== config end ========================================

## 0. prepare 準備模型
model_path = "CompVis/stable-diffusion-v1-4"
scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)
model = MasaCtrlPipeline.from_pretrained(model_path, scheduler=scheduler).to(device)
model.enable_model_cpu_offload(gpu_id=1)


## 1. invert references (取得參考圖片的原始雜訊圖)
ref_images = torch.cat( rotate_image(os.path.join(texture_dir, f"{texture_name}.jpg"),angles=[0]), dim=0)
ref_num = ref_images.shape[0]
save_image(ref_images, os.path.join(out_dir, f"{texture_name}.jpg"), normalize=True)
start_code_ref, latents_list_ref = model.invert(ref_images, [""] * ref_num, num_inference_steps=50, return_intermediates=True)

## 2. invert target to get IR (取得目標圖片的原始雜訊)
_, latents_list_target_self = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True)

## 3. 跑過一次完整嵌入logo的inversion流程，找到差值最低處的step
editor = MutualSelfAttentionControlInversion(50, layer_idx=layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, "inversion_{0}"),inject_v=True)
regiter_attention_editor_diffusers(model, editor,controller = None)
start_code_tgt, latents_x = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
editor.save_lap_value(P1,os.path.join(out_dir, f"sharpness_{logo_name}_1.xlsx"))

## get p
sharpness_values = editor.get_step_value().to_numpy()
peaks, _ = scipy.signal.find_peaks(sharpness_values)
if len(peaks) > 0:
    best_peak = peaks[np.argmax(sharpness_values[peaks])]
else:
    best_peak = None
print("best_peak: ",best_peak)
thres = editor.getDownSampleBlockSharpness(best_peak)
P = best_peak

editor = MutualSelfAttentionControlInversion(P, layer_idx=layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, "inversion_{0}"),inject_v=True)
regiter_attention_editor_diffusers(model, editor,controller = None)
start_code_tgt, latents_x = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
editor.save_lap_value(P1,os.path.join(out_dir, f"sharpness_{logo_name}_2.xlsx"))

start_code = torch.cat([start_code_ref, start_code_tgt])
editor = MutualSelfAttentionControl(50,  layer_idx=layer_idx, ref_num=ref_num,mask_path=logo_mask_path,threshold=thres) #layer_idx=block1_attn
regiter_attention_editor_diffusers(model, editor, controller = None)
image_masactrl,_,latents_x = model([""] * (ref_num) + [""],latents=start_code,ref_intermediate_latents=latents_list_ref,return_intermediates=True)
save_image(image_masactrl[-1:], os.path.join(out_dir, f"result_{texture_name}.jpg"))
editor.save_lap_value(P1,os.path.join(out_dir, f"sharpness_{logo_name}_sampling.xlsx"))

'''
i=0
for latent in latents_x:
    img = model.latent2image(latent,return_type="pt")
    if img.shape[0] == 2:
        save_image(img[1], os.path.join(out_dir, f"latent_{i}.jpg"), normalize=True)
    else:
        save_image(img, os.path.join(out_dir, f"latent_{i}.jpg"), normalize=True)
    i= i+1


# 記錄所有p值情況下，latent niose是否在difference最小處有最佳的維持顏色以及結構效果....


for p in range(1,51):

    experiment_data.append({
        "step": p,
        "ssim": compute_ssim(os.path.join(out_dir,  f"latent_{p}.jpg"),target_image_path),
        "lpips": compute_lpips(os.path.join(out_dir,  f"latent_{p}.jpg"),target_image_path),
        "deltaE": compute_deltaE(os.path.join(out_dir,  f"latent_{p}.jpg"),target_image_path),       
    })

save_experiment_log(os.path.join(out_dir,"e1.xlsx"), experiment_data)   
'''



 



