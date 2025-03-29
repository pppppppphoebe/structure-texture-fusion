import abc
import copy
import math
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from typing import List
import torch
import torch.nn.functional as F
from einops import rearrange

from skimage.metrics import structural_similarity as ssim
import pandas as pd
from scipy.spatial import distance

LOW_RESOURCE = False 

class AttentionControl(abc.ABC):
    
    def step_callback(self, x_t):
        return x_t
    
    def between_steps(self):
        return

    @property
    def num_uncond_att_layers(self):
        return self.num_att_layers if LOW_RESOURCE else 0
    
    @abc.abstractmethod
    def forward (self, attn, is_cross: bool, place_in_unet: str):
        raise NotImplementedError

    def __call__(self, attn, is_cross: bool, place_in_unet: str):
        if self.cur_att_layer >= self.num_uncond_att_layers:
            if LOW_RESOURCE:
                attn = self.forward(attn, is_cross, place_in_unet)
            else:
                if attn.shape[0] == 8:
                    attn = self.forward(attn, is_cross, place_in_unet)
                else:
                    #num = attn.shape[0] // 8
                    h = attn.shape[0]
                    attn[h-8:] = self.forward(attn[h-8:], is_cross, place_in_unet)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers + self.num_uncond_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
            self.between_steps()
        return attn
    
    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0

    def __init__(self):
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0


class AttentionStore(AttentionControl):

    @staticmethod
    def get_empty_store():
        return {"down_cross": [], "mid_cross": [], "up_cross": [],
                "down_self": [],  "mid_self": [],  "up_self": []}

    def forward(self, attn, is_cross: bool, place_in_unet: str):
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        #if attn.shape[1] <= 32 ** 2:  # avoid memory overhead
        #    self.step_store[key].append(attn)
        attn_tmp = attn.to("cuda:0")
        self.step_store[key].append(attn_tmp)
        return attn

    def between_steps(self):
        if len(self.attention_store) == 0:
            self.attention_store = copy.deepcopy(self.step_store)
        else:
            for key in self.attention_store:
                for i in range(len(self.attention_store[key])):
                    if self.attention_store[key][i].shape != self.step_store[key][i].shape:
                        attn_resized = F.interpolate(self.step_store[key][i], size=self.attention_store[key][i].shape[-1], mode='linear', align_corners=False)
                        self.step_store[key][i] = attn_resized

                    self.attention_store[key][i] += self.step_store[key][i]

        self.step_store = self.get_empty_store()

    def get_average_attention(self):
        average_attention = {key: [item / self.cur_step for item in self.attention_store[key]] for key in self.attention_store}
        return average_attention
    
    def get_cur_layer(self):
        return self.cur_att_layer

    def get_cur_attention(self):
        cur_attention = {key: [item for item in self.step_store[key]] for key in self.step_store}
        return cur_attention

    def reset(self):
        super(AttentionStore, self).reset()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

    def __init__(self,save_path: str = None,logo_path:str = None,texture_path:str = None,logo_mask_path:str = None):
        super(AttentionStore, self).__init__()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

        self.save_path = save_path

        logo_img = Image.open(logo_path).convert('L').resize((256, 256))  # 調整大小
        self.logo_np = np.array(logo_img)
        texture_img = Image.open(texture_path).convert('L').resize((256, 256))  # 調整大小
        self.texture_np = np.array(texture_img)
        mask_img = Image.open(logo_mask_path).convert('L')  # 調整大小
        self.mask = mask_img.resize((64,64))

        # 保存圖片到文件
        logo_pil = Image.fromarray(self.logo_np)
        logo_pil.save(os.path.join(self.save_path,'saved_logo_image.png'), index=False) 

        self.all_attn = {}

        self.df_logo_ssim = None
        self.df_texture_ssim = None
        self.df_attn = None

    def aggregate_attention(self, from_where: List[str], is_cross: bool):
        out = []
        attention_maps = self.attention_store.get_average_attention()
        for location in from_where:
            for item in attention_maps[f"{location}_{'cross' if is_cross else 'self'}"]:
                res = int(math.sqrt(item.shape[1]))
                self_maps = item.reshape(-1, res, res, item.shape[-1])
                out.append(self_maps)

        num_layer = len(out)
        for i in range(num_layer):
            out[i] = out[i].sum(0) / out[i].shape[0]
            out[i] = out[i].to("cuda:0")
        return out
    def single_step_attention(self, from_where: List[str], is_cross: bool):
        out = []
        attention_maps = self.get_cur_attention()

        for location in from_where:
            for item in attention_maps[f"{location}_{'cross' if is_cross else 'self'}"]:
                res = int(math.sqrt(item.shape[1]))
                #self_maps = item.reshape(-1, res, res, item.shape[-1])
                #out.append(self_maps)
                out.append(item)

        num_layer = len(out)
        for i in range(num_layer):
            out[i] = out[i].sum(0) / out[i].shape[0]
            out[i] = out[i].to("cuda:0")
        return out
    
    def show_self_attention_comp(self, from_where: List[str], cur_step :bool = False,step = 0):
    
        attention_maps = {}
        if cur_step:
            attention_maps = self.single_step_attention(from_where, False)
        else:
            attention_maps = self.aggregate_attention(from_where, False)
            
        images = []
        ssim_logo_scores = []
        ssim_texture_scores = []
        attn_stength=[]
        res = 0

        for i in range(len(attention_maps)):
            
            res = int(math.sqrt(attention_maps[i].shape[-1]))
            attention_map = attention_maps[i] #[4096,4096]
            attention_map = attention_map.reshape(res, res, attention_map.shape[-1]) #[64,64,4096]

            '''
            # 作PCA(SVD)
            attention_map = attention_maps[i].reshape(res ** 2, res ** 2)
            u, s, vh = torch.linalg.svd(attention_map - torch.mean(attention_map, dim=1, keepdim=True))
            image_gray = vh[0].reshape(res, res).cpu().numpy()  
            '''
            
            attention_map = attention_map.cpu().numpy()                     # 這行要保留
            mask = np.where(np.array(self.mask.resize((res,res)))>50,1,0)   # 這行要保留
            
            
            # 印出其中一個STEP中其中一層的所有attention map
            np_attn = rearrange(attention_map, "i j k -> k i j")
            #print("step:",step)
            if i==5 and step==20:
                print("start to save attn!!!!")
                print("len(attention_maps) : ",len(attention_maps))
                print("step : ",step)
                for k in range(attention_map.shape[-1]):
                    row = k // res
                    col = k % res
                    img = 255 * (np_attn[k] - np_attn[k].min()) / (np_attn[k].max() - np_attn[k].min())
                    img = img.astype(np.uint8)
                    self.all_attn[(row,col)] = img
                self.save_all_attn(mask)
            


            # 以下所有是計算attention map與logo與texture的相似性與儲存結果
            mask = mask.reshape(res**2) #[4096]
            attention_map = (attention_map)*mask

            mask = mask.reshape(res,res)           
            attention_sum = np.sum(attention_map, axis=2)
            image_gray = attention_sum
            score_all = np.sum(attention_sum)

            score = np.sum(attention_sum*mask)
            attn_stength.append(score/(score_all+0.00001))

            # 使用 PIL 處理並調整大小
            #print("min: ",image_gray.min(),"max: ",image_gray.max())
            image_gray = 255 * image_gray#(image_gray - image_gray.min()) / (image_gray.max() - image_gray.min())
            image_gray = image_gray.astype(np.uint8)
            image_gray = Image.fromarray(image_gray).resize((256, 256))
            #image_np = np.array(image_gray)

            # 計算形狀相似性 (SSIM)
            # score = np.abs(compute_structure_similarity(image_np, self.logo_np))
            # ssim_logo_scores.append(score)

            # 計算形狀相似性 (SSIM)
            # score = np.abs(compute_structure_similarity(image_np, self.texture_np))
            # ssim_texture_scores.append(score)

            images.append(image_gray)
            
        '''
        if self.df_logo_ssim is None:
            self.df_logo_ssim = pd.DataFrame([ssim_logo_scores], columns=[f'Layer_{i}' for i in range(len(ssim_logo_scores))])
        else:
            # 新的數據作為新的行
            df_new = pd.DataFrame([ssim_logo_scores], columns=self.df_logo_ssim.columns)
            # 將新數據與現有數據合併
            self.df_logo_ssim = pd.concat([self.df_logo_ssim, df_new], ignore_index=True)

        if self.df_texture_ssim is None:
            self.df_texture_ssim = pd.DataFrame([ssim_texture_scores], columns=[f'Layer_{i}' for i in range(len(ssim_texture_scores))])
        else:
            df_new = pd.DataFrame([ssim_texture_scores], columns=self.df_texture_ssim.columns)
            self.df_texture_ssim = pd.concat([self.df_texture_ssim, df_new], ignore_index=True)
        
        if self.df_attn is None:
            self.df_attn = pd.DataFrame([attn_stength], columns=[f'Layer_{i}' for i in range(len(attn_stength))])
        else:
            df_new = pd.DataFrame([attn_stength], columns=self.df_attn.columns)
            self.df_attn = pd.concat([self.df_attn, df_new], ignore_index=True)
        '''
        # 将所有图片水平拼接
        concatenated_image = np.concatenate([np.array(img) for img in images], axis=1)
        result_image = Image.fromarray(concatenated_image)
        filename = f"attnmap_{self.cur_step}.jpg"
        full_save_path = os.path.join(self.save_path, filename)
        result_image.save(full_save_path)
        print(f"Self-attention components saved as {full_save_path}")


    def save_logo_ssim(self,filename:str = None):
        self.df_logo_ssim.to_excel(os.path.join(self.save_path, filename), index=False)

    def save_texture_ssim(self,filename:str = None):
        self.df_texture_ssim.to_excel(os.path.join(self.save_path, filename), index=False)

    def save_attn_strength(self,filename:str = None):
        self.df_attn.to_excel(os.path.join(self.save_path, filename), index=False)

    # 存下其中一步其中一個layer的key所有位置的query情況    
    def save_all_attn(self,mask):
        dir_name_logo = os.path.join(self.save_path, "4096_logo")
        os.makedirs(dir_name_logo, exist_ok=True)
        dir_name_bg = os.path.join(self.save_path, "4096_bg")
        os.makedirs(dir_name_bg, exist_ok=True)
        for x in range(mask.shape[0]):
            for y in range(mask.shape[1]):
                img = Image.fromarray(self.all_attn.get((x,y)))
                img = img.resize((256, 256))
                if mask[x][y] == 0: #是背景
                    img.save(os.path.join(dir_name_bg, f"{x}_{y}.jpg"))
                else :
                    img.save(os.path.join(dir_name_logo, f"{x}_{y}.jpg"))
                    


def compute_structure_similarity(img1, img2):
    # 計算標準差
    sigma_x = np.std(img1)
    sigma_y = np.std(img2)
    
    # 計算兩張圖像的協方差
    sigma_xy = np.mean((img1 - np.mean(img1)) * (img2 - np.mean(img2)))
    
    # 計算結構相似性
    structure_similarity = sigma_xy / (sigma_x * sigma_y)
    
    return structure_similarity     

