
from __future__ import annotations
import math
from typing import Optional, Tuple, List
import torch
import torch.nn.functional as F
from torch import nn

def ensure_01(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    if x.max() > 1.5:
        x = x.clamp(0,255)/255.0
    else:
        x = x.clamp(0,1)
    return x

def ensure_3ch(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.size(1) == 1:
        x = x.repeat(1,3,1,1)
    return x

def resize_with_antialias(x: torch.Tensor, size: Tuple[int,int]) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)

def extract_patches(x: torch.Tensor, patch: int, stride: int):
    B,C,H,W = x.shape
    unfold = F.unfold(x, kernel_size=patch, stride=stride)
    L = unfold.shape[-1]
    patches = unfold.transpose(1,2).reshape(B*L, C, patch, patch)
    coords = []
    ny = (H - patch)//stride + 1
    nx = (W - patch)//stride + 1
    for by in range(ny):
        for bx in range(nx):
            coords.append((by*stride, bx*stride))
    coords = coords * B
    return patches, coords

IMAGENET_MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
VGG_LAYERS_4 = (0,5,10,19)
VGG_LAYERS_5 = (0,5,10,19,28)

class VGG19Features(nn.Module):
    def __init__(self, selected_layers: Tuple[int,...]=VGG_LAYERS_4, upsample_size: int = 224):
        super().__init__()
        from torchvision import models
        try:
            self.vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:max(selected_layers)+1].eval()
        except Exception:
            self.vgg = models.vgg19(pretrained=True).features[:max(selected_layers)+1].eval()
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", IMAGENET_MEAN, persistent=False)
        self.register_buffer("std", IMAGENET_STD, persistent=False)
        self.layers = tuple(sorted(selected_layers))
        self.upsz = upsample_size

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.upsz is not None:
            x = resize_with_antialias(x, (self.upsz, self.upsz))
        x = ensure_01(x)
        x = (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)
        outs = []
        idx = 0
        for i,layer in enumerate(self.vgg):
            x = layer(x)
            if idx < len(self.layers) and i == self.layers[idx]:
                outs.append(x); idx += 1
        return outs

def gram_matrix(f: torch.Tensor, mask: Optional[torch.Tensor]=None, eps: float=1e-8) -> torch.Tensor:
    B,C,H,W = f.shape
    if mask is not None:
        m = resize_with_antialias(mask, (H,W))
        f = f * m
        denom = (C * (m.square().sum(dim=(2,3)).clamp_min(eps))).view(B,1,1)
    else:
        denom = C*H*W
    Fm = f.view(B,C,H*W)
    return torch.bmm(Fm, Fm.transpose(1,2)) / denom

@torch.no_grad()
def gram_loss(img: torch.Tensor, ref: torch.Tensor, feat: VGG19Features,
              mask: Optional[torch.Tensor]=None, layer_weights: Optional[List[float]]=None) -> torch.Tensor:
    fx = feat(img); fs = feat(ref)
    assert len(fx)==len(fs)
    L = len(fx)
    if layer_weights is None:
        layer_weights = [1.0]*L
    total = 0.0
    for w, ax, bs in zip(layer_weights, fx, fs):
        m = mask if mask is not None else None
        Gx = gram_matrix(ax, m); Gs = gram_matrix(bs, m)
        total = total + w * F.mse_loss(Gx, Gs)
    return total / (sum(layer_weights) if sum(layer_weights)>0 else 1.0)

def gram_similarity(loss_val: torch.Tensor, mode: str="inv", eps: float=1e-12) -> torch.Tensor:
    lv = loss_val.clamp_min(0.0)
    if mode == "inv":
        return 1.0 / (1.0 + lv)
    elif mode == "exp":
        return torch.exp(-lv)
    elif mode == "neglog":
        return 1.0 / (1.0 + torch.log1p(lv+eps))
    else:
        raise ValueError("unknown mode")

def _gaussian_window(channels: int, size: int=11, sigma: float=1.5, device=None, dtype=None):
    coords = torch.arange(size, device=device, dtype=dtype) - (size-1)/2
    g = torch.exp(-0.5*(coords/sigma)**2)
    g = (g / g.sum()).unsqueeze(1)
    kernel = (g @ g.t())
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1,1,size,size).repeat(channels,1,1,1)
    return kernel

def ssim(x: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor]=None, window_size: int=11, sigma: float=1.5, data_range: float=1.0) -> torch.Tensor:
    x = ensure_01(ensure_3ch(x)); y = ensure_01(ensure_3ch(y))
    B,C,H,W = x.shape
    device, dtype = x.device, x.dtype
    window = _gaussian_window(C, window_size, sigma, device=device, dtype=dtype)
    def _filter(img): return F.conv2d(img, window, padding=window_size//2, groups=C)
    mu_x = _filter(x); mu_y = _filter(y)
    mu_x2 = mu_x*mu_x; mu_y2 = mu_y*mu_y; mu_xy = mu_x*mu_y
    sigma_x2 = _filter(x*x) - mu_x2
    sigma_y2 = _filter(y*y) - mu_y2
    sigma_xy = _filter(x*y) - mu_xy
    C1 = (0.01*data_range)**2; C2 = (0.03*data_range)**2
    ssim_map = ((2*mu_xy + C1)*(2*sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1)*(sigma_x2 + sigma_y2 + C2) + 1e-12)
    if mask is not None:
        m = resize_with_antialias(mask, (H,W))
        ssim_map = (ssim_map.mean(1, keepdim=True) * m).sum(dim=(2,3)) / (m.sum(dim=(2,3)).clamp_min(1e-8))
        return ssim_map.mean()
    else:
        return ssim_map.mean()

@torch.no_grad()
def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0, eps: float = 1e-12) -> torch.Tensor:
    x = ensure_01(ensure_3ch(x)); y = ensure_01(ensure_3ch(y))
    mse = F.mse_loss(x, y)
    return 10.0 * torch.log10((data_range ** 2) / (mse + eps))

def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    x = ensure_01(ensure_3ch(x))
    def srgb_to_linear(u):
        return torch.where(u <= 0.04045, u/12.92, ((u+0.055)/1.055)**2.4)
    r,g,b = x[:,0:1], x[:,1:2], x[:,2:3]
    rL, gL, bL = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    X = 0.4124564*rL + 0.3575761*gL + 0.1804375*bL
    Y = 0.2126729*rL + 0.7151522*gL + 0.0721750*bL
    Z = 0.0193339*rL + 0.1191920*gL + 0.9503041*bL
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    x = X / Xn; y = Y / Yn; z = Z / Zn
    eps = 216/24389; kappa = 24389/27
    def f(t): return torch.where(t > eps, t.pow(1/3), (kappa*t + 16.)/116.)
    fx, fy, fz = f(x), f(y), f(z)
    L = 116*fy - 16; a = 500*(fx - fy); b = 200*(fy - fz)
    return torch.cat([L, a, b], dim=1)

def deltaE_ciede2000(lab1: torch.Tensor, lab2: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
    L1,a1,b1 = lab1[:,0], lab1[:,1], lab1[:,2]
    L2,a2,b2 = lab2[:,0], lab2[:,1], lab2[:,2]
    C1 = torch.sqrt(a1*a1 + b1*b1); C2 = torch.sqrt(a2*a2 + b2*b2)
    C_ave = 0.5*(C1 + C2)
    G = 0.5*(1 - torch.sqrt((C_ave**7) / (C_ave**7 + (25**7))))
    a1p = (1+G)*a1; a2p = (1+G)*a2
    C1p = torch.sqrt(a1p*a1p + b1*b1); C2p = torch.sqrt(a2p*a2p + b2*b2)
    h1p = torch.atan2(b1, a1p) % (2*math.pi); h2p = torch.atan2(b2, a2p) % (2*math.pi)
    dLp = L2 - L1; dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > math.pi, dhp - 2*math.pi, dhp)
    dhp = torch.where(dhp < -math.pi, dhp + 2*math.pi, dhp)
    dHp = 2*torch.sqrt(C1p*C2p)*torch.sin(dhp/2)
    Lp_ave = 0.5*(L1 + L2); Cp_ave = 0.5*(C1p + C2p)
    hp_ave = (h1p + h2p) / 2
    hp_ave = torch.where((h1p - h2p).abs() > math.pi, hp_ave + math.pi, hp_ave) % (2*math.pi)
    T = 1 - 0.17*torch.cos(hp_ave - math.radians(30)) + 0.24*torch.cos(2*hp_ave) + 0.32*torch.cos(3*hp_ave + math.radians(6)) - 0.20*torch.cos(4*hp_ave - math.radians(63))
    d_ro = 30*math.pi/180 * torch.exp(-((hp_ave*180/math.pi - 275)/25)**2)
    Rc = 2*torch.sqrt((Cp_ave**7) / (Cp_ave**7 + (25**7)))
    Sl = 1 + (0.015*(Lp_ave - 50)**2) / torch.sqrt(20 + (Lp_ave - 50)**2)
    Sc = 1 + 0.045*Cp_ave
    Sh = 1 + 0.015*Cp_ave*T
    Rt = -torch.sin(2*d_ro) * Rc
    kL=kC=kH=1.0
    dE = torch.sqrt((dLp/(kL*Sl))**2 + (dCp/(kC*Sc))**2 + (dHp/(kH*Sh))**2 + Rt*(dCp/(kC*Sc))*(dHp/(kH*Sh)))
    if mask is not None:
        m = resize_with_antialias(mask, dE.shape[-2:]).squeeze(1).clamp(0,1)
        num = (dE * m).sum(dim=(1,2)); den = m.sum(dim=(1,2)).clamp_min(1e-8)
        return (num/den).mean()
    return dE.mean()

def ciede2000_deltaE(img: torch.Tensor, ref: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
    lab1 = rgb_to_lab(img); lab2 = rgb_to_lab(ref)
    return deltaE_ciede2000(lab1, lab2, mask=mask)

def ciede2000_similarity(img: torch.Tensor, ref: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
    de = ciede2000_deltaE(img, ref, mask=mask); return 1.0 / (1.0 + de)

def histogram_similarity(img: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor, bins: int=32, space: str="rgb", metric: str="bhattacharyya") -> torch.Tensor:
    img = ensure_01(ensure_3ch(img)); ref = ensure_01(ensure_3ch(ref))
    B,C,H,W = img.shape
    m = resize_with_antialias(mask, (H,W)).clamp(0,1)
    if space.lower() == "lab":
        img_lab = rgb_to_lab(img); ref_lab = rgb_to_lab(ref)
        img_ch = [img_lab[:,0:1]/100.0, (img_lab[:,1:2]+128)/255.0, (img_lab[:,2:3]+128)/255.0]
        ref_ch = [ref_lab[:,0:1]/100.0, (ref_lab[:,1:2]+128)/255.0, (ref_lab[:,2:3]+128)/255.0]
    else:
        img_ch = [img[:,i:i+1] for i in range(3)]
        ref_ch = [ref[:,i:i+1] for i in range(3)]
    edges = torch.linspace(0,1,bins+1, device=img.device, dtype=img.dtype)
    sims = []
    for ci in range(3):
        xi = img_ch[ci].view(B, -1); xr = ref_ch[ci].view(B, -1); wm = m.view(B, -1)
        hi = []; hr = []
        for b in range(B):
            idx_i = torch.bucketize(xi[b], edges).clamp(1,bins)-1
            idx_r = torch.bucketize(xr[b], edges).clamp(1,bins)-1
            h_i = torch.zeros(bins, device=img.device, dtype=img.dtype)
            h_r = torch.zeros(bins, device=img.device, dtype=img.dtype)
            h_i.scatter_add_(0, idx_i, wm[b]); h_r.scatter_add_(0, idx_r, wm[b])
            h_i = h_i / h_i.sum().clamp_min(1e-8); h_r = h_r / h_r.sum().clamp_min(1e-8)
            hi.append(h_i); hr.append(h_r)
        hi = torch.stack(hi); hr = torch.stack(hr)
        if metric == "bhattacharyya":
            sims.append((torch.sqrt(hi*hr).sum(dim=1)).clamp(0,1))
        else:
            num = (hi*hr).sum(dim=1); den = torch.norm(hi, dim=1)*torch.norm(hr, dim=1)
            sims.append((num/den.clamp_min(1e-8)).clamp(0,1))
    sim = torch.stack(sims, dim=1).mean(dim=1)
    return sim.mean()

_lpips_net = None
def lpips_distance(img: torch.Tensor, ref: torch.Tensor, net: str="alex") -> torch.Tensor:
    try:
        import lpips  # type: ignore
    except Exception as e:
        raise ImportError("Please install lpips: pip install lpips") from e
    global _lpips_net
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net=net).to(img.device).eval()
    x = ensure_01(ensure_3ch(img))*2-1; y = ensure_01(ensure_3ch(ref))*2-1
    with torch.no_grad():
        d = _lpips_net(x, y)
    return d.view(-1).mean()

_clip_model = None; _clip_preprocess = None
def _load_clip(model_name: str, device):
    try:
        import clip  # type: ignore
    except Exception as e:
        raise ImportError("Install CLIP: pip install git+https://github.com/openai/CLIP.git") from e
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        _clip_model, _clip_preprocess = clip.load(model_name, device=device, jit=False)
        _clip_model.eval()
    return _clip_model, _clip_preprocess

@torch.no_grad()
def clip_image_image_similarity(img: torch.Tensor, ref: torch.Tensor, model_name: str="ViT-B/32") -> torch.Tensor:
    device = img.device
    model, _ = _load_clip(model_name, device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1,3,1,1)
    std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1,3,1,1)
    def prep(z):
        z = resize_with_antialias(ensure_01(ensure_3ch(z)), (224,224))
        return (z - mean)/std
    zi = prep(img); zr = prep(ref)
    ei = model.encode_image(zi); er = model.encode_image(zr)
    ei = ei/ei.norm(dim=-1, keepdim=True); er = er/er.norm(dim=-1, keepdim=True)
    return (ei*er).sum(dim=-1).mean()

__all__ = [
    "ensure_01","ensure_3ch","resize_with_antialias","extract_patches",
    "VGG19Features","VGG_LAYERS_4","VGG_LAYERS_5","gram_loss","gram_similarity",
    "ssim","psnr",
    "rgb_to_lab","deltaE_ciede2000","ciede2000_deltaE","ciede2000_similarity",
    "histogram_similarity",
    "lpips_distance","clip_image_image_similarity"
]
