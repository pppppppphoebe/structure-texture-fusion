import cv2
import os
import numpy as np
import torch
from einops import rearrange
import pandas as pd
from PIL import Image
#from torchmetrics.image.ssim import SSIM
import torch.nn.functional as F

from .masactrl_utils import AttentionBase


class MutualSelfAttentionControl(AttentionBase):
    MODEL_TYPE = {
        "SD": 16,
        "SDXL": 70
    }

    def __init__(self, start_step=4, start_layer=10, ref_num=1, layer_idx=None, step_idx=None, total_steps=50,threshold=None, mask_path=None,is_save = False,save_path= None, model_type="SD",attn_mask=False):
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
        self.step_idx = step_idx if step_idx is not None else list(range(start_step, self.total_steps))
        self.ref_num = ref_num
        
        #new
        self.threshold = threshold
        self.clearity_total = 0
        #self.attn_mask = attn_mask
        self.attn_mask = False

        #紀錄Laplacian var in excel
        self.df_clearity = None
        self.step_clearity = []

        #紀錄logo attention
        self.lattn_image = []
        self.save_path = save_path
        self.is_save = is_save

        if is_save and not os.path.exists(self.save_path):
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

    def record_lap_var(self,variance,cur_layer):
        self.step_clearity.append(variance)
        #將數值記錄下來
        if cur_layer == self.total_layers - 1:
            self.save_logo_attn()
            if self.df_clearity is None:
                m_list = list(range(0, self.total_layers))
                self.df_clearity = pd.DataFrame([self.step_clearity], columns=m_list)
            else:
                df_new = pd.DataFrame([self.step_clearity], columns=self.df_clearity.columns)
                self.df_clearity = pd.concat([self.df_clearity, df_new], ignore_index=True)
            self.step_clearity = []

    def logo_laplacian_var(self, attn, cur_layer):
        """
        Laplacian 模糊度評估：通過 Laplacian 方差衡量清晰度
        """
        logo_attn = attn.cpu().detach().numpy()
        logo_attn = 255*logo_attn.astype(np.float64)

        if logo_attn.shape[0] != 64:
            logo_attn = cv2.resize(logo_attn, (64, 64), interpolation=cv2.INTER_LINEAR)
        
        laplacian = cv2.Laplacian(logo_attn, cv2.CV_64F)  
        variance = laplacian.var()

        if  self.is_save:
            self.lattn_image.append(logo_attn)

        if cur_layer in [0,1,2,3] :
            self.clearity_total = self.clearity_total + float(variance)

        if cur_layer == self.total_layers-1 :
            self.clearity_total = 0

        return variance
    

    def logo_attention(self,attn):

        DEVICE = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
        size = torch.tensor(attn.shape[1])
        length = int(np.sqrt(size.item()))

        mask_resized = cv2.resize(self.mask, (length, length), interpolation=cv2.INTER_LINEAR)
        mask_binary = (mask_resized > 150).astype(np.float32)
        mask = torch.tensor(mask_binary)
        mask = mask.reshape(size)
        mask = mask.to(DEVICE)

        attn_tmp = attn.sum(0)/attn.shape[0]
        attn_tmp = torch.reshape(attn_tmp,(length,length,attn.shape[2]))
        attn_tmp = attn_tmp*mask
        attn_tmp = attn_tmp.sum(dim=-1)

        return attn_tmp

    def apply_mask(self, object,flip = False):
        DEVICE = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
        o = torch.empty_like(object).copy_(object)
        size = torch.tensor(o.shape[1])
        length = int(np.sqrt(size.item()))

        mask_resized = cv2.resize(self.mask, (length, length), interpolation=cv2.INTER_LINEAR)
        mask_binary = (mask_resized > 150).astype(np.float32)
        mask = torch.tensor(mask_binary)
        mask = mask.reshape(size)
        mask = mask.to(DEVICE)
        
        o = rearrange(o.clone(),"h i d -> h d i")
        if flip : mask = (1-mask)
        o = o*mask
        o = rearrange(o,"h d i -> h i d")

        return o
    
    def save_lap_value(self,filepath:str = None):
        self.df_clearity.to_excel(filepath, index=False)

    def attn_batch_mask(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs):
        """
        Performing attention for a batch of queries, keys, and values
        """
        b = q.shape[0] // num_heads
        q = rearrange(q, "(b h) n d -> h (b n) d", h=num_heads)
        k = rearrange(k, "(b h) n d -> h (b n) d", h=num_heads)
        v = rearrange(v, "(b h) n d -> h (b n) d", h=num_heads)

        q_logo = self.apply_mask(q,False)
        q_bg = self.apply_mask(q,True)

        # logo
        sim_logo = torch.einsum("h i d, h j d -> h i j", q_logo, k) * kwargs.get("scale")
        attn_logo = sim.softmax(-1)
        out_logo = torch.einsum("h i j, h j d -> h i d", attn_logo, v)
        
        # bg
        sim_bg = torch.einsum("h i d, h j d -> h i j", q_bg, k) * kwargs.get("scale")
        attn_bg = sim.softmax(-1)
        out_bg = torch.einsum("h i j, h j d -> h i d", attn_bg, v)

        out_logo = self.apply_mask(out_logo,False)
        out_bg = self.apply_mask(out_bg,True)

        out = out_logo + out_bg

        out = rearrange(out,"h (b n) d -> b n (h d)", b=b)
        return out, attn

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
        out = rearrange(out,"h (b n) d -> b n (h d)", b=b)
        return out, attn
    

    def forward(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs):
        """
        Attention forward function
        """ 

        if is_cross or self.cur_step not in self.step_idx or self.cur_att_layer // 2 not in self.layer_idx : #change
            if is_cross is False:
                logo_attn = self.logo_attention(attn[num_heads * self.ref_num:])
                sharpness = self.logo_laplacian_var(logo_attn,self.cur_att_layer // 2)
                self.record_lap_var(sharpness,self.cur_att_layer//2)

                if self.cur_att_layer // 2 == 3 and self.cur_step not in self.step_idx and self.threshold is not None and self.clearity_total > self.threshold:
                    self.step_idx = list(range(self.cur_step, self.total_steps))
                    print("start embedded at ",self.cur_step)

            return super().forward(q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs) ,attn

        out_c_ref = super().forward(q[:num_heads * self.ref_num], k[:num_heads * self.ref_num], v[:num_heads * self.ref_num], sim[:num_heads*self.ref_num][:num_heads*self.ref_num], attn[:num_heads*self.ref_num][:num_heads*self.ref_num], is_cross, place_in_unet, num_heads, **kwargs)
        logo_attn = self.logo_attention(attn[num_heads * self.ref_num:])
        sharpness = self.logo_laplacian_var(logo_attn,self.cur_att_layer // 2)
        self.record_lap_var(sharpness,self.cur_att_layer//2)
        
        if self.attn_mask:
            out_c_tgt,attn = self.attn_batch_mask(q[num_heads * self.ref_num:], k[:num_heads * self.ref_num], v[:num_heads * self.ref_num], sim[:num_heads * self.ref_num], attn, is_cross, place_in_unet, num_heads, **kwargs)
        else: 
            out_c_tgt,attn = self.attn_batch(q[num_heads * self.ref_num:], k[:num_heads * self.ref_num], v[:num_heads * self.ref_num], sim[:num_heads * self.ref_num], attn, is_cross, place_in_unet, num_heads, **kwargs)
        
        # logo_attn = self.logo_attention(attn)
        # sharpness = self.logo_laplacian_var(logo_attn,self.cur_att_layer // 2)
        # self.record_lap_var(sharpness,self.cur_att_layer//2)
                    
        out = torch.cat([out_c_ref, out_c_tgt], dim=0)

        return out,attn


 
