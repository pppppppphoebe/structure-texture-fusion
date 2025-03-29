import os
import cv2
import numpy as np
import torch
import pandas as pd
import torch.types
from einops import rearrange
import torch.nn.functional as F
from torchvision.transforms import Resize
from PIL import Image

from .masactrl_utils import AttentionBase

class MutualSelfAttentionControlInversion(AttentionBase):
    MODEL_TYPE = {
        "SD": 16,
        "SDXL": 70
    }
    def __init__(self, start_step=4, start_layer=10, ref_num=1, layer_idx=None, 
                 step_idx=None, total_steps=50, save_path=None, mask_path=None, model_type="SD",check = False,inject_v = False):
        """
        Mutual self-attention control for Stable-Diffusion model
        Args:
            start_step: the step to start mutual self-attention control
            start_layer: the layer to start mutual self-attention control
            layer_idx: list of the layers to apply mutual self-attention control
            step_idx: list the steps to apply mutual self-attention control
            total_steps: the total number of steps
            model_type: the model type, SD or SDXL
        """
        super().__init__()
        self.total_steps = total_steps
        self.total_layers = self.MODEL_TYPE.get(model_type, 16)
        self.start_step = start_step
        self.start_layer = start_layer
        self.layer_idx = layer_idx if layer_idx is not None else list(range(start_layer, self.total_layers))
        self.step_idx = step_idx if step_idx is not None else list(range(0, start_step))
        self.ref_num = ref_num
        
        #紀錄嵌入attention前後差別
        self.df_attn_diff = None
        self.step_diff_value = []
        self.resize = Resize((64, 64))

        #紀錄Laplacian var in excel
        self.df_clearity = None
        self.step_clearity = []

        #紀錄logo attention
        self.lattn_image = []
        self.save_path = save_path
        self.is_save = False

        #do detection
        self.check = check

        #is inject v
        self.inject_v = inject_v

        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        print("MasaCtrl at denoising steps: ", self.step_idx)
        print("MasaCtrl at U-Net layers: ", self.layer_idx)
        print("ref_num = ", self.ref_num)

        # new add
        self.mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
    def save_logo_attn(self):
        concatenated_image = np.concatenate([np.array(img) for img in self.lattn_image], axis=1)
        result_image = Image.fromarray(concatenated_image)
        filename = f"attnmap_{self.cur_step}.jpg"
        full_save_path = os.path.join(self.save_path, filename)
        result_image = result_image.convert("L")
        result_image.save(full_save_path)
        #print(f"Self-attention components saved as {full_save_path}")

        self.lattn_image = []

    def logo_laplacian_var(self, attn,save= True):
        """
        Laplacian 模糊度評估：通過 Laplacian 方差衡量清晰度
        """
        logo_attn = attn.cpu().detach().numpy()
        logo_attn = 255 * logo_attn.astype(np.float64)

        if logo_attn.shape[0] != 64:
            logo_attn = cv2.resize(logo_attn, (64, 64), interpolation=cv2.INTER_LINEAR)

        #記錄下大小皆為64*64的logo attention
        if save:
            self.lattn_image.append(logo_attn)
        
        laplacian = cv2.Laplacian(logo_attn, cv2.CV_64F)  
        variance = laplacian.var() 

        return variance
    
    def record_lap_var(self,variance,cur_layer):
        self.step_clearity.append(variance)
        #將數值記錄下來
        if cur_layer == self.total_layers - 1:
            self.save_logo_attn()
            sum = np.sum([self.step_clearity[idx] for idx in self.layer_idx])
            self.step_clearity.append(sum)
            if self.df_clearity is None:
                m_list = list(range(0, self.total_layers))
                m_list.append("total")
                self.df_clearity = pd.DataFrame([self.step_clearity], columns=m_list)
            else:
                df_new = pd.DataFrame([self.step_clearity], columns=self.df_clearity.columns)
                self.df_clearity = pd.concat([self.df_clearity, df_new], ignore_index=True)
            self.step_clearity = []

    
    def logo_attention(self, attn):
        DEVICE = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
        size = torch.tensor(attn.shape[1], device=DEVICE)
        length = int(np.sqrt(size.item()))

        mask_resized = cv2.resize(self.mask, (length, length), interpolation=cv2.INTER_LINEAR)
        mask_binary = (mask_resized > 100)#.astype(np.float16)
        mask = torch.tensor(mask_binary, device=DEVICE)
        mask = mask.reshape(size)

        # Move attention tensor to cuda:0 and compute
        attn = attn.to(DEVICE)
        attn_tmp = attn.sum(0) / attn.shape[0]
        attn_tmp = torch.reshape(attn_tmp, (length, length, attn.shape[2]))
        attn_tmp = attn_tmp * mask #.unsqueeze(-1)  # Unsqueeze mask to match dimensions
        attn_tmp = attn_tmp.sum(dim=-1)

        return attn_tmp

    #new
    def check_logo_attention(self,attn,attn_orig,layer):

        attn_tmp = self.logo_attention(attn)
        attn_orig_tmp = self.logo_attention(attn_orig)

        #相減查看差異
        result = abs( self.logo_laplacian_var(attn_tmp,False) - self.logo_laplacian_var(attn_orig_tmp,False) )
        result = result.sum()

        return result.item()
        
    #orig
    def attn_batch(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs):
        """
        Performing attention for a batch of queries, keys, and values
        """
        b = q.shape[0] // num_heads
        q = rearrange(q, "(b h) n d -> h (b n) d", h=num_heads)
        k = rearrange(k, "(b h) n d -> h (b n) d", h=num_heads)
        v = rearrange(v, "(b h) n d -> h (b n) d", h=num_heads)

        sim = torch.einsum("h i d, h j d -> h i j", q, k) * kwargs.get("scale")
        attn = sim.softmax(-1)

        out = torch.einsum("h i j, h j d -> h i d", attn, v)
        out = rearrange(out, "h (b n) d -> b n (h d)", b=b)
        return out,attn

    #new
    def attn_batch_auto(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads,cur_layer, **kwargs):
        """
        Performing attention for a batch of queries, keys, and values
        """
        b = q.shape[0] // num_heads
        sim = torch.einsum("h i d, h j d -> h i j", q, k) * kwargs.get("scale")
        
        attn_tmp = sim.softmax(-1)
        
        #new
        if cur_layer == self.layer_idx[0]: 
            self.step_diff_value = []

        diff_value = self.check_logo_attention(attn=attn_tmp,attn_orig=attn,layer=cur_layer)
        self.step_diff_value.append(diff_value)

        if cur_layer == self.layer_idx[-1]:
            sum = np.sum(self.step_diff_value)
            self.step_diff_value.append(sum)
            if self.df_attn_diff is None:
                self.df_attn_diff = pd.DataFrame([self.step_diff_value], columns=[*self.layer_idx,"total"])
            else:
                df_new = pd.DataFrame([self.step_diff_value], columns=self.df_attn_diff.columns)
                self.df_attn_diff = pd.concat([self.df_attn_diff, df_new], ignore_index=True)
            self.step_diff_value = []
        
        out = torch.einsum("h i j, h j d -> h i d", attn_tmp, v)
            
        out = rearrange(out, "h (b n) d -> b n (h d)", b=b)
        return out,attn_tmp

    def forward(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs):
        """
        Attention forward function
        """
        if is_cross or self.cur_step not in self.step_idx or self.cur_att_layer // 2 not in self.layer_idx:
            #record logo attn and its sharpness
            if is_cross is False:
                logo_attn = self.logo_attention(attn[num_heads * self.ref_num:])
                sharpness = self.logo_laplacian_var(logo_attn)
                self.record_lap_var(sharpness,self.cur_att_layer // 2)
            return super().forward(q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs),attn
        
        ### new 
        inject_larp = self.logo_laplacian_var(self.logo_attention(attn[:num_heads * self.ref_num]),save = False)
        cur_larp = self.logo_laplacian_var(self.logo_attention(attn[num_heads * self.ref_num:]),save = False)
        
        if inject_larp >= cur_larp and self.check:
            self.step_idx = list(range(0,self.cur_step))
            print("stop inject v at ",self.cur_step)
            logo_attn = self.logo_attention(attn[num_heads * self.ref_num:])
            sharpness = self.logo_laplacian_var(logo_attn)
            self.record_lap_var(sharpness,self.cur_att_layer // 2)
            return super().forward(q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs),attn
        ### new

        out_c_ref = super().forward(q[:num_heads * self.ref_num], k[:num_heads * self.ref_num], v[:num_heads * self.ref_num], sim[:num_heads*self.ref_num][:num_heads*self.ref_num], attn[:num_heads*self.ref_num][:num_heads*self.ref_num], is_cross, place_in_unet, num_heads, **kwargs)
        if self.inject_v:
            out_c_tgt,attn = self.attn_batch_auto(q[num_heads * self.ref_num:], k[num_heads * self.ref_num:], v[:num_heads * self.ref_num], sim[num_heads*self.ref_num:], attn[num_heads*self.ref_num:], is_cross, place_in_unet, num_heads,cur_layer=self.cur_att_layer // 2, **kwargs)
        else:
            out_c_tgt,attn = self.attn_batch_auto(q[num_heads * self.ref_num:], k[:num_heads * self.ref_num], v[:num_heads * self.ref_num], sim[num_heads*self.ref_num:], attn[num_heads*self.ref_num:], is_cross, place_in_unet, num_heads,cur_layer=self.cur_att_layer // 2, **kwargs)
        
        logo_attn = self.logo_attention(attn)
        sharpness = self.logo_laplacian_var(logo_attn)
        self.record_lap_var(sharpness,self.cur_att_layer // 2)
        out = torch.cat([out_c_ref, out_c_tgt], dim=0)

        return out,attn
    
    def save_diff_value(self,filepath:str = None):
        """
        記錄所有嵌入kv前後差值，並回傳最低點處
        """
        min_index = self.df_attn_diff["total"].idxmin()
        min_value = self.df_attn_diff["total"].min()
        self.df_attn_diff.to_excel(filepath, index=False)
        print("min_index: ",min_index,"min_value: ",min_value)
        return min_index, min_value
    
    def save_lap_value(self,filepath:str = None):
        self.df_clearity.to_excel(filepath, index=False)
    
    def get_max_value(self):
        max_index = self.df_clearity["total"].idxmax()
        max_value = self.df_clearity["total"].max()
        print("max_index: ",max_index,"max_value: ",max_value)
        return max_index, max_value
    
    def get_step_value(self,id):
        #max_index = self.df_clearity[id].idxmax()
        value = self.df_clearity["total"][id]
        print(f"{id}_value: ",value)
        return value
    
    def get_step_value(self):
        #max_index = self.df_clearity[id].idxmax()
        value = self.df_clearity["total"]
        return value
    
    def get_max_value_index(self,index):
        max_index = self.df_clearity["total"].loc[index].idxmax()
        max_value = self.df_clearity["total"].loc[index].max()
        print("max_index: ",max_index,f"max_value in {index}: ",max_value)
        return max_index, max_value
    
    def getDownSampleBlockSharpness(self,step):
        df = self.df_clearity[[0,1,2,3]].sum(axis=1)
        return df[step]
    
    

    # def check_s(self,id,filepath:str = None):
    
    #     #這邊要藉著取最大值作為Sampling時的threhold 
    #     max_index = self.df_clearity["total"].idxmax()
    #     max_value = self.df_clearity["total"].max()
    #     self.df_clearity.to_excel(filepath, index=False)
    #     print("max_index: ",max_index,"max_value: ",max_value)
    #     return max_index, max_value
