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

# ================================== change config here! ========================================

# 圖片存放位置
out_dir = "./workdir/exp/"

logo_name = "esso"
texture_name = "quilted_01"
texture_dir = './images/Texture'

target_image_path = os.path.join("./images/logo/", f"{logo_name}.jpg") #'./images/Logo/adidas_02.jpg'
logo_mask_path = os.path.join("./images/mask/", f"{logo_name}_mask.png") #'./images/mask/adidas_02.jpg'

#加入noise的程度
noise_level = 60

# 建構一個新資料夾儲存Result
os.makedirs(out_dir, exist_ok=True)
sample_count = len(os.listdir(out_dir))
out_dir = os.path.join(out_dir, f"Sample_{sample_count}_{logo_name}_e5")
os.makedirs(out_dir, exist_ok=True)

# Logo
add_noise(target_image_path,noise_level,os.path.join(out_dir, f"target.jpg"),logo_mask_path)
target_image = load_image(os.path.join(out_dir, f"target.jpg"), 512, device)

# Unet_Self-attention Block ID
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


## Stage1 : (a) Get Target Latent
_, latents_list_target_self = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True)

model.enable_sequential_cpu_offload()

## Stage1 : (b) Injection Step Determination
editor = MutualSelfAttentionControlInversion(50, layer_idx=layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, "inversion_{0}"),inject_v=True)
regiter_attention_editor_diffusers(model, editor,controller = None)
start_code_tgt, latents_x = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
#editor.save_lap_value(os.path.join(out_dir, f"sharpness_{logo_name}_1.xlsx"))

# find P
sharpness_values = editor.get_step_value().to_numpy()
peaks, _ = scipy.signal.find_peaks(sharpness_values)
if len(peaks) > 0:
    best_peak = peaks[np.argmax(sharpness_values[peaks])]
else:
    best_peak = None
print("best_peak: ",best_peak)
thres = editor.getDownSampleBlockSharpness(best_peak)
P = best_peak

## Stage2 : Structure-Preserving Inversion 
editor = MutualSelfAttentionControlInversion(P, layer_idx=layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, "inversion_{0}"),inject_v=True)
regiter_attention_editor_diffusers(model, editor,controller = None)
start_code_tgt, latents_x = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
#editor.save_lap_value(os.path.join(out_dir, f"sharpness_{logo_name}_2.xlsx"))

## Stage3 : (a) Get texture Latent
ref_images = torch.cat( rotate_image(os.path.join(texture_dir, f"{texture_name}.jpg"),angles=[0]), dim=0)
ref_num = ref_images.shape[0]
save_image(ref_images, os.path.join(out_dir, f"{texture_name}.jpg"), normalize=True)
start_code_ref, latents_list_ref = model.invert(ref_images, [""] * ref_num, num_inference_steps=50, return_intermediates=True)
start_code = torch.cat([start_code_ref, start_code_tgt])

## Stage3 : (b) Texture-Driven Sampling
editor = MutualSelfAttentionControl(50,  layer_idx=layer_idx, ref_num=ref_num,mask_path=logo_mask_path,threshold=thres) #layer_idx=block1_attn
regiter_attention_editor_diffusers(model, editor, controller = None)
image_masactrl,_,latents_x = model([""] * (ref_num) + [""],latents=start_code,ref_intermediate_latents=latents_list_ref,return_intermediates=True)
save_image(image_masactrl[-1:], os.path.join(out_dir, f"result_{texture_name}.jpg"))
#editor.save_lap_value(os.path.join(out_dir, f"sharpness_{logo_name}_sampling.xlsx"))
