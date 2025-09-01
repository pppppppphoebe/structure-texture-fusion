import os
from glob import glob
import numpy as np
import torch
import torchvision
from tqdm import tqdm
import config_main
from PIL import Image
from diffusers import DDIMScheduler
from torchvision.io import read_image
from torchvision.utils import save_image
from masactrl.masactrl import MutualSelfAttentionControl
from masactrl.diffuser_utils_inversion_kv import MasaCtrlPipeline
from masactrl.masactrl_utils import regiter_attention_editor_diffusers
from masactrl.masactrl_inversion import MutualSelfAttentionControlInversion
import scipy.signal
import torch.nn.functional as F

device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")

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

def save_values_to_txt(file_path, value1, value2, labels=("P1", "S1")):
    with open(file_path, "w") as f:
        f.write(f"{labels[0]}: {value1}\n")
        f.write(f"{labels[1]}: {value2}\n")
    print(f"Values saved to {file_path}")

def add_noise(path, noise_level, output, mask_path, only_bg=False, seed=None):
    if seed is not None:
        np.random.seed(seed)  # 設定固定的 seed

    image = Image.open(path)
    image = image.convert("RGB")  
    image_array = np.array(image)
    height, width, channels = image_array.shape

    mask = Image.open(mask_path)
    mask = mask.convert("L").resize((height, width))
    mask_array = np.array(mask) / 255.0  
    mask_array = np.expand_dims(mask_array, axis=-1) 

    noise = np.random.randint(-noise_level, noise_level, (height, width, channels), dtype=np.int16)

    if only_bg:
        noise = noise * (1 - mask_array)

    noisy_image_array = image_array.astype(np.int16) + noise
    noisy_image_array = np.clip(noisy_image_array, 0, 255).astype(np.uint8)
    noisy_image = Image.fromarray(noisy_image_array)
    noisy_image.save(output)

def run_single_experiment(logo_path, mask_path, texture_path, output_dir, logo_name, texture_name, config):

    # Logo
    add_noise(logo_path,config_main.noise_level,os.path.join(output_dir, f"target.jpg"),mask_path,seed=42)
    target_image = load_image(os.path.join(output_dir, f"target.jpg"), 512, device)

    experiment_data = []

    # ================================== config end ========================================

    ## 0. prepare 準備模型
    model_path = "CompVis/stable-diffusion-v1-4"
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)
    model = MasaCtrlPipeline.from_pretrained(model_path, scheduler=scheduler).to(device)
    model.enable_model_cpu_offload(gpu_id=1)

    ## Stage1 : (a) Get Target Latent
    _, latents_list_target_self,pred_latent = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True)

    ## Stage1 : (b) Injection Step Determination
    editor = MutualSelfAttentionControlInversion(50, layer_idx=config_main.layer_idx, ref_num=1,mask_path=mask_path,is_save=True,save_path=os.path.join(output_dir, f"Stage1(b)"),inject_v=True)
    regiter_attention_editor_diffusers(model, editor,controller = None)
    start_code_tgt, latents_x, pred_latent = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
    editor.save_lap_value(os.path.join(output_dir, f"sharpness_{logo_name}_Stage1.xlsx"))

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
    editor = MutualSelfAttentionControlInversion(P, layer_idx=config_main.layer_idx, ref_num=1,mask_path=mask_path,is_save=True,save_path=os.path.join(output_dir, f"Stage2"),inject_v=True)
    regiter_attention_editor_diffusers(model, editor,controller = None)
    start_code_tgt, latents_x,pred_latent = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
    editor.save_lap_value(os.path.join(output_dir, f"sharpness_{logo_name}_Stage2_{P}.xlsx"))

    ## Stage3 : (a) Get texture Latent
    ref_images = torch.cat( rotate_image(texture_path,angles=[0]), dim=0)
    ref_num = ref_images.shape[0]
    save_image(ref_images, os.path.join(output_dir, f"{texture_name}.jpg"), normalize=True)
    start_code_ref, latents_list_ref, pred_latent = model.invert(ref_images, [""] * ref_num, num_inference_steps=50, return_intermediates=True)
    start_code = torch.cat([start_code_ref, start_code_tgt])

    ## Stage3 : (b) Texture-Driven Sampling
    editor = MutualSelfAttentionControl(50,  layer_idx=config_main.layer_idx, ref_num=ref_num,mask_path=mask_path,is_save=True,save_path=os.path.join(output_dir, f"Stage3"),threshold=thres) #layer_idx=block1_attn
    regiter_attention_editor_diffusers(model, editor, controller = None)
    image_masactrl, pred_latent, latents_x = model([""] * (ref_num) + [""],latents=start_code,ref_intermediate_latents=latents_list_ref,return_intermediates=True)
    S1 = editor.step_idx[0]

    save_image(image_masactrl[-1:], os.path.join(output_dir, f"result_{texture_name}.jpg"))
    save_values_to_txt(os.path.join(output_dir, f"config.txt"),P,S1)
    editor.save_lap_value(os.path.join(output_dir, f"sharpness_{logo_name}_Stage3_{P}_{S1}.xlsx"))

    ## Stage3 : (b) Texture-Driven Sampling
    for k in range(1,50):
        ## Stage2 : Structure-Preserving Inversion 
        editor = MutualSelfAttentionControlInversion(k, layer_idx=config_main.layer_idx, ref_num=1,mask_path=mask_path,is_save=True,save_path=os.path.join(output_dir, f"Stage2_{k}"),inject_v=True)
        regiter_attention_editor_diffusers(model, editor,controller = None)
        start_code_tgt, latents_x,pred_latent = model.invert(target_image, "", num_inference_steps=50, return_intermediates=True, ref_intermediate_latents=latents_list_target_self)
        editor.save_lap_value(os.path.join(output_dir, f"sharpness_{logo_name}_Stage2_{k}.xlsx"))
        start_code = torch.cat([start_code_ref, start_code_tgt])

        thres = editor.getDownSampleBlockSharpness(k)

        editor = MutualSelfAttentionControl(50,  layer_idx=config_main.layer_idx, ref_num=ref_num,mask_path=mask_path,is_save=True,save_path=os.path.join(output_dir, f"STage3_{k}"),threshold=thres)#threshold=thres) #layer_idx=block1_attn
        regiter_attention_editor_diffusers(model, editor, controller = None)
        image_masactrl, pred_latent, latents_x = model([""] * (ref_num) + [""],latents=start_code,ref_intermediate_latents=latents_list_ref,return_intermediates=True)
        if len(editor.step_idx) == 0:
            S1 = 50
        else:
            S1 = editor.step_idx[0]

        save_image(image_masactrl[-1:], os.path.join(output_dir, f"result_{k}_{S1}.jpg"))
        editor.save_lap_value(os.path.join(output_dir, f"sharpness_{logo_name}_Stage3_{k}_{S1}.xlsx"))

def get_jpg_filenames(folder_path):
    return sorted([os.path.splitext(f)[0] for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])

def main():
    logo_dir = config_main.logo_dir            # e.g., "./data/logos"
    texture_dir = config_main.texture_dir      # e.g., "./data/textures"
    output_root = config_main.out_dir          # e.g., "./results"

    logo_names = get_jpg_filenames(logo_dir)
    texture_names = get_jpg_filenames(texture_dir)

    for logo_name in tqdm(logo_names, desc="Processing Logos"):
        logo_path = os.path.join(logo_dir, f"{logo_name}.jpg")
        mask_path = os.path.join(config_main.mask_dir, f"{logo_name}_mask.png")

        for texture_name in texture_names:
            texture_path = os.path.join(texture_dir, f"{texture_name}.jpg")

            # 結果儲存： {output_root}/{logo}/{texture}/
            output_dir = os.path.join(output_root, logo_name, texture_name)
            os.makedirs(output_dir, exist_ok=True)
            print(output_dir)

            run_single_experiment(
                logo_path=logo_path,
                mask_path=mask_path,
                texture_path=texture_path,
                output_dir=output_dir,
                logo_name=logo_name,
                texture_name=texture_name,
                config=config_main 
            )


if __name__ == "__main__":
    main()
