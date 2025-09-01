import os
import abc
import math
import cv2
import torch
import torchvision
import pandas as pd
from tqdm import tqdm
import numpy as np
from PIL import Image
import config_main
import scipy.signal
from einops import rearrange
import torch.nn.functional as F
from diffusers import DDIMScheduler
from torchvision.io import read_image
from torchvision.utils import save_image
from pytorch_lightning import seed_everything
from masactrl.masactrl_utils import AttentionBase
from masactrl.masactrl import MutualSelfAttentionControl
from typing import Optional, Union, Tuple, List, Callable, Dict
from masactrl.diffuser_utils_inversion_kv import MasaCtrlPipeline
from masactrl.masactrl_utils import regiter_attention_editor_diffusers
from tools.attention_utils import AttentionStore
from masactrl.masactrl_inversion import MutualSelfAttentionControlInversion

device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")

def save_values_to_txt(file_path, value1, value2, labels=("P1", "S1")):
    with open(file_path, "w") as f:
        f.write(f"{labels[0]}: {value1}\n")
        f.write(f"{labels[1]}: {value2}\n")
    print(f"Values saved to {file_path}")

def load_image(image_path, res, device):
    image = read_image(image_path)
    image = image[:3].unsqueeze_(0).float() / 127.5 - 1.  # [-1, 1]
    image = F.interpolate(image, (res, res))
    image = image.to(device)
    return image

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
    #noise = np.random.normal(loc=0, scale=noise_level, size=(height, width, channels))

    if only_bg:
        noise = noise*(1-mask_array) 

    #noisy_image_array = image_array + noise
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
    

## preprocessing

#取得資料夾中所有配對的檔案圖片
texture_name_list = get_jpg_filenames(config_main.texture_dir)
logo_name_list = get_jpg_filenames(config_main.logo_dir)

# 建構一個新資料夾儲存Result
os.makedirs(config_main.out_dir, exist_ok=True)
sample_count = len(os.listdir(config_main.out_dir))
out_dir = os.path.join(config_main.out_dir, f"Sample_{sample_count}")
os.makedirs(out_dir, exist_ok=True)

## 0. prepare 準備模型

model_path = "CompVis/stable-diffusion-v1-4"
scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)
model = MasaCtrlPipeline.from_pretrained(model_path, scheduler=scheduler).to(device)
model.enable_model_cpu_offload(gpu_id=1)

model.enable_sequential_cpu_offload()

for logo_name in logo_name_list:

    ## Input Target Image and Mask
    target_image_name = os.path.join(config_main.logo_dir, f"{logo_name}.jpg") 
    logo_mask_path = os.path.join(config_main.mask_dir, f"{logo_name}_mask.png") 
    add_noise(target_image_name,config_main.noise_level,os.path.join(out_dir, f"{logo_name}.jpg"),logo_mask_path)
    target_image = load_image(os.path.join(out_dir, f"{logo_name}.jpg"), 512, device)

    ## Stage1 : (a) Get Target Latent
    _, latents_list_target_self = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True)

    ## Stage2 : (b) Injection Step Determination
    editor = MutualSelfAttentionControlInversion(50, layer_idx=config_main.layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, f"{logo_name}_inversion_{0}"),inject_v=True)
    regiter_attention_editor_diffusers(model, editor,controller = None)
    start_code_tgt, _ = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
    editor.save_lap_value(os.path.join(out_dir, f"lapvar_{logo_name}_0.xlsx"))

    ## Stage2 : (b) Determine P
    sharpness_values = editor.get_step_value().to_numpy()
    peaks, _ = scipy.signal.find_peaks(sharpness_values)
    if len(peaks) > 0:
        best_peak = peaks[np.argmax(sharpness_values[peaks])]
    else:
        best_peak = None
    print("best_peak: ",best_peak)
    thres = editor.getDownSampleBlockSharpness(best_peak)
    P = best_peak

    ## Stage2 : Structure-preserving Inversion
    editor = MutualSelfAttentionControlInversion(P, layer_idx=config_main.layer_idx, ref_num=1,mask_path=logo_mask_path,save_path=os.path.join(out_dir, f"{logo_name}_inversion_{1}"),inject_v=True)  # inversion target with target itself.
    regiter_attention_editor_diffusers(model, editor,controller = None)
    start_code_tgt, _ = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
    editor.save_lap_value(os.path.join(out_dir, f"lapvar_{logo_name}_1.xlsx"))


    for texture in texture_name_list:

        ## Input Texture Image
        ref_images = torch.cat( rotate_image(os.path.join(config_main.texture_dir, f"{texture}.jpg"),angles=[0]), dim=0 )
        ref_num = ref_images.shape[0]
        save_image(ref_images, os.path.join(out_dir, f"{texture}.jpg"), normalize=True)

        ## Stage3 : (a) Get Texture Latent
        start_code_ref, latents_list_ref = model.invert(ref_images, [""] * ref_num, num_inference_steps=50, return_intermediates=True)
        
        ## Stage3 : (b) Tetxure-Driven Sampling
        editor = MutualSelfAttentionControl(50,  layer_idx=config_main.layer_idx, ref_num=ref_num,mask_path=logo_mask_path,threshold=thres)
        regiter_attention_editor_diffusers(model, editor, controller = None)
        start_code = torch.cat([start_code_ref, start_code_tgt])
        image_masactrl = model([""] * (ref_num) + [""],latents=start_code,ref_intermediate_latents=latents_list_ref)
        editor.save_lap_value(os.path.join(out_dir, f"lapvar_S_{logo_name}_{texture}.xlsx"))
        S1 = editor.step_idx[0]
        save_image(image_masactrl[-1:], os.path.join(out_dir, f"result_{logo_name}_{texture}_.jpg"))
    
    save_values_to_txt(os.path.join(out_dir, f"config_{logo_name}.txt"),P,S1)



