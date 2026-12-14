import math
import copy
from pathlib import Path
from random import random
from functools import partial
from collections import namedtuple
from multiprocessing import cpu_count
from typing import Any, Optional

import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange

from tqdm.auto import tqdm

import numpy as np
from timm.models.layers import to_2tuple
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim import Adam
from ema_pytorch import EMA
from accelerate import Accelerator
import os
import glob
from torch.utils.tensorboard import SummaryWriter

import xformers
import xformers.ops


# constants

ModelPrediction =  namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

# helpers functions

def find_npy_files(folder_path):
    file_pattern = os.path.join(folder_path, '*.npy')
    npy_files = glob.glob(file_pattern)

    return npy_files

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def identity(t, *args, **kwargs):
    return t

def cycle(dl):
    while True:
        for data in dl:
            yield data

def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def convert_image_to_fn(img_type, image):
    if image.mode != img_type:
        return image.convert(img_type)
    return image

# normalization functions

def normalize_to_neg_one_to_one(img):
    return img * 2 - 1

def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5

# classifier free guidance functions

def uniform(shape, device):
    return torch.zeros(shape, device = device).float().uniform_(0, 1)

def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device = device, dtype = torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device = device, dtype = torch.bool)
    else:
        return torch.zeros(shape, device = device).float().uniform_(0, 1) < prob

# small helper modules

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

def Upsample(dim, dim_out = None):
    return nn.Sequential(
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding = 1)
    )

def Downsample(dim, dim_out = None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)

class WeightStandardizedConv2d(nn.Conv2d):
    """
    https://arxiv.org/abs/1903.10520
    weight standardization purportedly works synergistically with group normalization
    """
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight
        mean = reduce(weight, 'o ... -> o 1 1 1', 'mean')
        var = reduce(weight, 'o ... -> o 1 1 1', partial(torch.var, unbiased = False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv2d(x, normalized_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim = 1, unbiased = False, keepdim = True)
        mean = torch.mean(x, dim = 1, keepdim = True)
        return (x - mean) * (var + eps).rsqrt() * self.g

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

# sinusoidal positional embeds

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    """ following @crowsonkb 's lead with random (learned optional) sinusoidal pos emb """
    """ https://github.com/crowsonkb/v-diffusion-jax/blob/master/diffusion/models/danbooru_128.py#L8 """

    def __init__(self, dim, is_random = False):
        super().__init__()
        assert (dim % 2) == 0
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad = not is_random)

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim = -1)
        fouriered = torch.cat((x, fouriered), dim = -1)
        return fouriered

# building block modules

class Block(nn.Module):
    def __init__(self, dim, dim_out, groups = 8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding = 1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift = None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x

class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim = None, classes_emb_dim = None, groups = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(int(time_emb_dim) + int(classes_emb_dim), dim_out * 2)
        ) if exists(time_emb_dim) or exists(classes_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups = groups)
        self.block2 = Block(dim_out, dim_out, groups = groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb = None, class_emb = None):

        scale_shift = None
        if exists(self.mlp) and (exists(time_emb) or exists(class_emb)):
            cond_emb = tuple(filter(exists, (time_emb, class_emb)))
            cond_emb = torch.cat(cond_emb, dim = -1)
            cond_emb = self.mlp(cond_emb)
            cond_emb = rearrange(cond_emb, 'b c -> b c 1 1')
            scale_shift = cond_emb.chunk(2, dim = 1)

        h = self.block1(x, scale_shift = scale_shift)

        h = self.block2(h)

        return h + self.res_conv(x)

class LinearAttention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)

        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            LayerNorm(dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h = self.heads), qkv)

        q = q.softmax(dim = -2)
        k = k.softmax(dim = -1)

        q = q * self.scale
        v = v / (h * w)

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y', h = self.heads, x = h, y = w)
        return self.to_out(out)

class Attention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h = self.heads), qkv)

        q = q * self.scale

        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim = -1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x = h, y = w)
        return self.to_out(out)

# model

class Unet(nn.Module):
    def __init__(
        self,
        dim,
        num_classes,
        cond_drop_prob = 0.5,
        init_dim = None,
        out_dim = None,
        dim_mults=(1, 2, 4, 8),
        channels = 3,
        resnet_block_groups = 8,
        learned_variance = False,
        learned_sinusoidal_cond = False,
        random_fourier_features = False,
        learned_sinusoidal_dim = 16,
        well_cond = False,
        use_spatial_transformer=False,    # custom transformer support
        transformer_depth=1,              # custom transformer support
        context_dim=None,                 # custom transformer support
        num_heads=4,                      # custom transformer support
        context_in=1,
        add_pos=True,
    ):
        super().__init__()

        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            self.image_to_token = Imagetotoken(context_in, context_dim, add_pos=add_pos)
            self.null_imag_emb = nn.Parameter(torch.randn(1, context_dim)) # for classifier free guidance for image condition
        self.context_dim = context_dim
        # classifier free guidance stuff

        self.cond_drop_prob = cond_drop_prob

        # determine dimensions

        self.channels = channels
        input_channels = channels

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 7, padding = 3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups = resnet_block_groups)

        # time embeddings

        time_dim = dim * 4

        self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

        if self.random_or_learned_sinusoidal_cond:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, random_fourier_features)
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # well embeddings
        self.well_cond = well_cond
        if self.well_cond:
            self.well_dim = 256
            self.well_length = 64
            self.well_mlp = nn.Sequential(
                nn.Linear(self.well_length, self.well_dim),
                nn.GELU(),
                nn.Linear(self.well_dim, self.well_dim)
            )
            self.well_pos = SinusoidalPosEmb(dim)
            
        
        # class embeddings

        self.classes_emb = nn.Embedding(num_classes, dim) if num_classes > 0 else None
        self.null_classes_emb = nn.Parameter(torch.randn(dim)) if num_classes > 0 else None

        classes_dim = dim * 4 if num_classes > 0 else 0
        
        self.classes_mlp = nn.Sequential(
            nn.Linear(dim, classes_dim),
            nn.GELU(),
            nn.Linear(classes_dim, classes_dim)
        ) if num_classes > 0 else None
        
        if self.well_cond:
            classes_dim = classes_dim + self.well_dim + dim
            self.null_well_emb = nn.Parameter(torch.randn(self.well_dim+self.well_length)) # uncommented this for classifier free guidance for well condition

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            dim_head = dim_in // num_heads
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim = time_dim, classes_emb_dim = classes_dim),
                block_klass(dim_in, dim_in, time_emb_dim = time_dim, classes_emb_dim = classes_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))) if not use_spatial_transformer else SpatialTransformer(
                            dim_in, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        ),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding = 1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim, classes_emb_dim = classes_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim))) if not use_spatial_transformer else SpatialTransformer(
                            mid_dim, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        )
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim, classes_emb_dim = classes_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim, classes_emb_dim = classes_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim, classes_emb_dim = classes_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))) if not use_spatial_transformer else SpatialTransformer(
                            dim_out, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        ),
                Upsample(dim_out, dim_in) if not is_last else  nn.Conv2d(dim_out, dim_in, 3, padding = 1)
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim = time_dim, classes_emb_dim = classes_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward_with_cond_scale(
        self,
        *args,
        cond_scale = 1.,
        **kwargs
    ):
        # only when sampling, we will set cond_drop to 0 or 1 to use the condition or not
        # logits = self.forward(*args, cond_drop_prob = 0., **kwargs)
        logits = self.forward(*args, cond_drop_prob = 0., cond_drop_prob_well= 0., cond_drop_prob_imag=0.,**kwargs) # uncommented this for classifier free guidance for well condition and image condition

        if cond_scale == 1:
            return logits

        # null_logits = self.forward(*args, cond_drop_prob = 1., **kwargs)
        null_logits = self.forward(*args, cond_drop_prob = 1., cond_drop_prob_well=1., cond_drop_prob_imag=1.,**kwargs) # uncommented this for classifier free guidance for well condition and image condition
        return null_logits + (logits - null_logits) * cond_scale

    def forward(
        self,
        x,
        time,
        classes,
        cond_drop_prob = None,
        cond_drop_prob_well = None, # uncommented this for classifier free guidance for well condition
        cond_drop_prob_imag = None, # uncommented this for classifier free guidance for image condition
        well_log = None,
        context = None
    ):
        batch, device = x.shape[0], x.device

        cond_drop_prob = default(cond_drop_prob, self.cond_drop_prob)
        cond_drop_prob_well = default(cond_drop_prob_well, self.cond_drop_prob) # uncommented this for classifier free guidance for well condition
        cond_drop_prob_imag = default(cond_drop_prob_imag, self.cond_drop_prob) # uncommented this for classifier free guidance for image condition

        # derive condition, with condition dropout for classifier free guidance        

        if exists(self.classes_emb):
            classes_emb = self.classes_emb(classes)

            if cond_drop_prob > 0:
                keep_mask = prob_mask_like((batch,), 1 - cond_drop_prob, device = device)
                null_classes_emb = repeat(self.null_classes_emb, 'd -> b d', b = batch)

                classes_emb = torch.where(
                    rearrange(keep_mask, 'b -> b 1'),
                    classes_emb,
                    null_classes_emb
                )

            c = self.classes_mlp(classes_emb)
        else:
            c = None
        
        if self.well_cond: 
            if well_log is not None:
                well_emb_vec = self.well_mlp(well_log[0].to(x.device))
            else:
                raise ValueError('Warning: no well log information, using the noised well log from current batch, please check the well condition for the diffusion model')
            # well_pe = self.well_pos(well_log[1])
            # c = torch.cat(tuple(filter(exists, (c, well_emb_vec, well_pe))), dim=1)
            
            ########## classifier free guidance for well condition ##########
            well_pe = self.well_pos(well_log[1])
            well_emb = torch.cat((well_emb_vec, well_pe), dim=1)
            if cond_drop_prob_well > 0:
                keep_mask_well = prob_mask_like((batch,), 1 - cond_drop_prob_well, device=device)
                null_well_emb = repeat(self.null_well_emb, 'd -> b d', b = batch)
                well_emb = torch.where(
                    rearrange(keep_mask_well, 'b -> b 1'),
                    well_emb,
                    null_well_emb
                )
            c = torch.cat(tuple(filter(exists, (c, well_emb))), dim=1)            

        # context : image to token 
        if context is not None:
            context = self.image_to_token(context)
            # use classifier free guidance for image condition
            if cond_drop_prob_imag > 0:
                keep_mask_imag = prob_mask_like((batch,), 1 - cond_drop_prob_imag, device=device)
                null_imag_emb = repeat(self.null_imag_emb, '1 d -> b n d', b=batch, n=context.shape[1])
                context = torch.where(
                    rearrange(keep_mask_imag, 'b -> b 1 1'),
                    context,
                    # self.null_imag_emb, 
                    null_imag_emb
                )
            
            
        # unet

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        h = []

        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t, c)
            h.append(x)

            x = block2(x, t, c)
            # x = attn(x, context = context)
            x = attn(x, context = context) if context is not None else attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, t, c)
        x = self.mid_attn(x, context = context) if context is not None else self.mid_attn(x)
        x = self.mid_block2(x, t, c)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1)
            x = block1(x, t, c)

            x = torch.cat((x, h.pop()), dim = 1)
            x = block2(x, t, c)
            x = attn(x, context = context) if context is not None else attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim = 1)

        x = self.final_res_block(x, t, c)
        return self.final_conv(x)

# gaussian diffusion trainer class

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype = torch.float64)

def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype = torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        *,
        image_size,
        timesteps = 1000,
        sampling_timesteps = None,
        loss_type = 'l1',
        objective = 'pred_noise',
        beta_schedule = 'cosine',
        p2_loss_weight_gamma = 0., # p2 loss weight, from https://arxiv.org/abs/2204.00227 - 0 is equivalent to weight of 1 across time - 1. is recommended
        p2_loss_weight_k = 1,
        ddim_sampling_eta = 1.
    ):
        super().__init__()
        assert not (type(self) == GaussianDiffusion and model.channels != model.out_dim)
        assert not model.random_or_learned_sinusoidal_cond

        self.model = model
        self.channels = self.model.channels

        self.image_size = to_2tuple(image_size)

        self.objective = objective

        assert objective in {'pred_noise', 'pred_x0', 'pred_v'}, 'objective must be either pred_noise (predict noise) or pred_x0 (predict image start) or pred_v (predict v [v-parameterization as defined in appendix D of progressive distillation paper, used in imagen-video successfully])'

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value = 1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        # sampling related parameters

        self.sampling_timesteps = default(sampling_timesteps, timesteps) # default num sampling timesteps to number of timesteps at training

        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # helper function to register buffer from float64 to float32

        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min =1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        # calculate p2 reweighting

        register_buffer('p2_loss_weight', (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod)) ** -p2_loss_weight_gamma)

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def predict_v(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start
        )

    def predict_start_from_v(self, x_t, t, v):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def model_predictions(self, x, t, classes, cond_scale = 3., clip_x_start = False, well_log=None, context=None):
        model_output = self.model.forward_with_cond_scale(x, t, classes, cond_scale = cond_scale, well_log=well_log, context=context)
        maybe_clip = partial(torch.clamp, min = -1., max = 1.) if clip_x_start else identity

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)
            x_start = maybe_clip(x_start)

        elif self.objective == 'pred_x0':
            x_start = model_output
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        elif self.objective == 'pred_v':
            v = model_output
            x_start = self.predict_start_from_v(x, t, v)
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        return ModelPrediction(pred_noise, x_start)

    def p_mean_variance(self, x, t, classes, cond_scale, clip_denoised = True, well_log=None, context=None):
        preds = self.model_predictions(x, t, classes, cond_scale, well_log=well_log, context=context)
        x_start = preds.pred_x_start

        if clip_denoised:
            x_start.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start = x_start, x_t = x, t = t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    @torch.no_grad()
    def p_sample(self, x, t: int, classes, cond_scale = 3., clip_denoised = True, well_log=None, context=None):
        b, *_, device = *x.shape, x.device
        batched_times = torch.full((x.shape[0],), t, device = x.device, dtype = torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x = x, t = batched_times, classes = classes, cond_scale = cond_scale, clip_denoised = clip_denoised, well_log=well_log, context=context)
        noise = torch.randn_like(x) if t > 0 else 0. # no noise if t == 0
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start

    @torch.no_grad()
    def p_sample_loop(self, classes, shape, cond_scale = 3., well_log=None, context=None, clip_denoised = True, store_history = False):
        batch, device = shape[0], self.betas.device

        img = torch.randn(shape, device=device)
        if store_history:
            imgs = [] 

        x_start = None

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc = 'sampling loop time step', total = self.num_timesteps):
            img, x_start = self.p_sample(img, t, classes, cond_scale, well_log=well_log, context=context, clip_denoised=clip_denoised)
            if store_history:
                imgs.append(img.cpu().numpy())

        if store_history:
            np.save('sample_history.npy', np.array(imgs))
        img = unnormalize_to_zero_to_one(img)
        return img

    @torch.no_grad()
    def ddim_sample(self, classes, shape, cond_scale = 3., clip_denoised = True, well_log=None, context=None, store_history = False):
        batch, device, total_timesteps, sampling_timesteps, eta, objective = shape[0], self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)   # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:])) # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        img = torch.randn(shape, device = device)

        x_start = None

        for time, time_next in tqdm(time_pairs, desc = 'sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start, *_ = self.model_predictions(img, time_cond, classes, cond_scale = cond_scale, clip_x_start = clip_denoised, well_log=well_log, context=context)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(img)

            img = x_start * alpha_next.sqrt() + \
                  c * pred_noise + \
                  sigma * noise

        img = unnormalize_to_zero_to_one(img)
        return img

    @torch.no_grad()
    def sample(self, classes, cond_scale = 3., well_log=None, context=None, clip_denoised = True, store_history = False):
        batch_size = tuple(filter(exists, (classes, well_log, context)))[0].shape[0]
        image_size, channels = self.image_size, self.channels
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        return sample_fn(classes, (batch_size, channels, image_size[0], image_size[1]), cond_scale, well_log=well_log, context=context, clip_denoised=clip_denoised, store_history=store_history)

    def cond_fn(self, x, y, mask, alpha_t, weight_factor=1.0):
        assert y is not None
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            rec_loss = F.mse_loss(x_in * mask, y * mask, reduction='none').sum()
            return torch.autograd.grad(rec_loss, x_in)[0] * weight_factor * alpha_t * 0.5
    
    def sample_reconstruction_guidance(self, classes_sample, well_log, context, target_mask, target, cond_scale, weight_factor):
        batch_size, image_size, channels = classes_sample.shape[0], self.image_size, self.channels
        device = self.betas.device
        img = torch.randn((batch_size, channels, image_size[0], image_size[1]), device = device)
        for t in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling with reconstruction guided loop time step', total=self.num_timesteps):
            batched_times = torch.full((img.shape[0],), t, device = img.device, dtype = torch.long)
            alpha_t = torch.sqrt(self.alphas_cumprod[t])
            
            with torch.enable_grad():
                img.detach().requires_grad = True
                preds = self.model_predictions(img, batched_times, classes_sample, cond_scale, well_log=well_log, context=context)
                x_start = preds.pred_x_start
                x_start.clamp_(-1., 1.)
                cond = self.cond_fn(x_start, normalize_to_neg_one_to_one(target).to(device), target_mask, alpha_t, weight_factor)
                x_start = x_start - cond
            model_mean, _, posterior_log_variance_clipped = self.q_posterior(x_start = x_start, x_t = img, t = batched_times)
            noise = torch.randn_like(img) if t > 0 else 0. # no noise if t == 0
            img = model_mean + (0.5 * posterior_log_variance_clipped).exp() * noise
        # img = img * (1 - target_mask) + normalize_to_neg_one_to_one(target).to(device) * target_mask    
        
            
        img = img.clamp_(-1, 1)
        return img
    
    @torch.no_grad()
    def interpolate(self, x1, x2, t = None, lam = 0.5):
        b, *_, device = *x1.shape, x1.device
        t = default(t, self.num_timesteps - 1)

        assert x1.shape == x2.shape

        t_batched = torch.stack([torch.tensor(t, device = device)] * b)
        xt1, xt2 = map(lambda x: self.q_sample(x, t = t_batched), (x1, x2))

        img = (1 - lam) * xt1 + lam * xt2
        for i in tqdm(reversed(range(0, t)), desc = 'interpolation sample time step', total = t):
            img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long))

        return img

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    @property
    def loss_fn(self):
        if self.loss_type == 'l1':
            return F.l1_loss
        elif self.loss_type == 'l2':
            return F.mse_loss
        else:
            raise ValueError(f'invalid loss type {self.loss_type}')

    def p_losses(self, x_start, t, *, classes, noise = None, xmin=None, xmax=None):
        b, c, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))

        # noise sample

        x = self.q_sample(x_start = x_start, t = t, noise = noise)

        # predict and take gradient step
        
        # check whether to mask well log
        if self.model.well_cond:
            well_index = torch.randint(3, 60, (b,)).long().to(x_start.device) # random selection of the well location between 20 and 44
            well_log = (x_start[torch.arange(b),0,:,well_index], well_index)
        else:
            well_log = None
            
        if self.model.context_dim is not None:
            context = vel_to_reflection(x_start, xmin, xmax) 
        else:
            context = None
            
        model_out = self.model(x, t, classes, well_log=well_log, context=context)

        if self.objective == 'pred_noise':
            target = noise
        elif self.objective == 'pred_x0':
            target = x_start
        elif self.objective == 'pred_v':
            v = self.predict_v(x_start, t, noise)
            target = v
        else:
            raise ValueError(f'unknown objective {self.objective}')

        loss = self.loss_fn(model_out, target, reduction = 'none')
        loss = reduce(loss, 'b ... -> b (...)', 'mean')

        loss = loss * extract(self.p2_loss_weight, t, loss.shape)
        return loss.mean()

    def forward(self, img, *args, **kwargs):
        b, c, h, w, device, img_size, = *img.shape, img.device, self.image_size
        assert h == img_size[0] and w == img_size[1], f'height {h} and width {w} of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()

        img = normalize_to_neg_one_to_one(img)
        return self.p_losses(img, t, *args, **kwargs)


# trainer class

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        folder,
        *,
        train_batch_size = 16,
        gradient_accumulate_every = 1,
        augment_horizontal_flip = True,
        train_lr = 1e-4,
        train_num_steps = 100000,
        ema_update_every = 10,
        ema_decay = 0.995,
        adam_betas = (0.9, 0.99),
        save_and_sample_every = 1000,
        num_samples = 25,
        results_folder = './results',
        amp = True,
        convert_image_to = None
    ):
        super().__init__()

        self.accelerator = Accelerator(split_batches=True)

        self.accelerator.native_amp = amp

        self.model = diffusion_model

        assert has_int_squareroot(num_samples), 'number of samples must have an integer square root'
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size

        # dataset and dataloader
        self.class_dict = ['CurveFaultA', 'CurveFaultB',  'CurveVelB',  'CurveVelA',  'FlatFaultA',  'FlatFaultB',  'FlatVelA',  'FlatVelB']
        # self.class_dict = ['CurveFaultB', 'CFBSmooth15', 'CFBSmooth5']
        h_o, w_o = 70, 70
        train_x, train_y = [], []
        for ci, c_v in enumerate(self.class_dict):
            files_path = find_npy_files(folder + c_v)
            print(f'loading files at: {folder + c_v}')
            for f_v in files_path:
                print(f_v)
                x_tmp = np.load(f_v).reshape(-1, h_o, w_o)[:,:64,:64]
                train_x.append(x_tmp)
                train_y.append(np.ones(x_tmp.shape[0]) * ci)
        
        train_x, train_y = np.concatenate(train_x, axis=0), np.concatenate(train_y, axis=0)
        self.xmin, self.xmax = train_x.min(), train_x.max()
        # xmin, xmax = 1400, 6500
        train_x = ((torch.Tensor(train_x).unsqueeze(-1)-self.xmin)/(self.xmax-self.xmin)).permute(0,3,1,2)
        # train_x = split_data_to_size(train_x, self.image_size, [10,40])
        train_y = torch.Tensor(train_y).to(torch.int32)
        self.ds = TensorDataset(train_x,train_y)
        
        # self.ds = Dataset(folder, self.image_size, augment_horizontal_flip = augment_horizontal_flip, convert_image_to = convert_image_to)
        dl = DataLoader(self.ds, batch_size = train_batch_size, shuffle = True, pin_memory = True)
        # optimizer

        self.opt = Adam(diffusion_model.parameters(), lr = train_lr, betas = adam_betas)

        # for logging results in a folder periodically

        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta = ema_decay, update_every = ema_update_every)

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok = True)

        # step counter state

        self.step = 0

        # prepare model, dataloader, optimizer with accelerator

        self.model, self.opt, dl = self.accelerator.prepare(self.model, self.opt, dl)
        self.dl = cycle(dl)

    def save(self, milestone):
        # self.accelerator.save_state(str(self.results_folder / f'model-{milestone}.pt'))
        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None,
        }

        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        # self.accelerator.load_state(str(self.results_folder / f'model-{milestone}.pt'))
        accelerator = self.accelerator
        device = accelerator.device

        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=device)

        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])

        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        if self.accelerator.is_main_process:
            self.ema.load_state_dict(data["ema"])

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device
        if accelerator.is_main_process:
            sw = SummaryWriter(str(self.results_folder / f'tensorbord'))

        with tqdm(initial = self.step, total = self.train_num_steps, disable = not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:

                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    data, label = next(self.dl)
                    data, label = data.to(device), label.to(device)

                    with self.accelerator.autocast():
                        loss = self.model(data, classes=label, xmin=self.xmin, xmax=self.xmax)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                # accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                pbar.set_description(f'Step: {self.step}; loss: {total_loss:.4f}')

                accelerator.wait_for_everyone()

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                self.step += 1
                if accelerator.is_main_process:
                    sw.add_scalar('train/loss', total_loss, self.step)
                    self.ema.to(device)
                    self.ema.update()

                    if self.step != 0 and self.step % self.save_and_sample_every == 0:
                        self.ema.ema_model.eval()

                        with torch.no_grad():
                            milestone = self.step // self.save_and_sample_every
                            if self.ema.ema_model.model.well_cond:
                                idexs = torch.randint(0,len(self.ds),(self.num_samples,))
                                x_start_test, classes_sample = self.ds.__getitem__(idexs)
                                classes_sample = classes_sample.to(device)
                                x_start_test = x_start_test.to(device)
                                well_index = torch.randint(3, 60, (self.num_samples,)).long().to(device) # random selection of the well location between 20 and 44
                                well_log = (normalize_to_neg_one_to_one(x_start_test[torch.arange(self.num_samples),0,:,well_index]), well_index)
                                context = vel_to_reflection(normalize_to_neg_one_to_one(x_start_test[:,:,:,:]), self.xmin, self.xmax).to(device) if self.ema.ema_model.model.context_dim is not None else None
                                all_images_list = list(self.ema.ema_model.sample(classes=classes_sample, cond_scale=5., well_log=well_log, context=context))
                            else:
                                idexs = torch.randint(0,len(self.ds),(self.num_samples,))
                                x_start_test, classes_sample = self.ds.__getitem__(idexs)
                                classes_sample = classes_sample.to(device)
                                well_log = None
                                context = vel_to_reflection(normalize_to_neg_one_to_one(x_start_test[:,:,:,:]), self.xmin, self.xmax).to(device) if self.ema.ema_model.model.context_dim is not None else None
                                all_images_list = list(self.ema.ema_model.sample(classes=classes_sample, cond_scale=5., well_log=well_log, context=context))

                        all_images = torch.cat(all_images_list, dim = 0)
                        tensor_to_image(all_images, self.xmin, self.xmax, str(self.results_folder / f'sample-{milestone}.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=self.class_dict)
                        torch.save(all_images, str(self.results_folder / f'sample-{milestone}.pt'))
                        if self.ema.ema_model.model.context_dim is not None:
                            tensor_to_reflect(context[:,0], self.xmin, self.xmax, str(self.results_folder / f'sample-{milestone}-reflect.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=self.class_dict)
                            torch.save(context, str(self.results_folder / f'sample-{milestone}-reflect.pt'))
                        if self.ema.ema_model.model.well_cond:
                            tensor_to_profile(unnormalize_to_zero_to_one(well_log[0]), all_images[torch.arange(self.num_samples),:,well_index],self.xmin, self.xmax, str(self.results_folder / f'sample-{milestone}-well.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=self.class_dict, well_index=well_index)
                            torch.save(well_log, str(self.results_folder / f'sample-{milestone}-masked.pt')) 
                        self.save(milestone)

                pbar.update(1)

        accelerator.print('training complete')
            
    def test(self, cond_rec=False, weight_factor=1.0, target=None, target_mask=None, classes_samples=None, well_log=None, context=None, cond_scale=5.0, clip_denoised=True, store_history=False):
        accelerator = self.accelerator
        if accelerator.is_main_process:
            self.ema.to(accelerator.device)
            self.ema.ema_model.eval()
            
            with torch.no_grad():
                if classes_samples is None:
                    class_label = None
                    classes_sample = torch.randint(0,len(self.class_dict),(self.num_samples,)).to(accelerator.device) 
                else:
                    class_label = self.class_dict
                    classes_sample = classes_samples.to(accelerator.device)
                context = vel_to_reflection(normalize_to_neg_one_to_one(context[:,:,:,:]),self.xmin, self.xmax).to(accelerator.device) if context is not None else None
                if cond_rec:
                    img = self.ema.ema_model.sample_reconstruction_guidance(classes_sample = classes_sample, well_log = well_log, context=context, target_mask = target_mask.to(accelerator.device), target = target.to(accelerator.device), cond_scale = cond_scale, weight_factor = weight_factor)
                    all_images = unnormalize_to_zero_to_one(img).squeeze(1)
                else:
                    well_log = (well_log[0].to(accelerator.device), well_log[1].to(accelerator.device)) if well_log is not None else None
                    all_images_list = list(self.ema.ema_model.sample(classes=classes_sample, cond_scale=5., well_log=well_log, context=context, clip_denoised=clip_denoised, store_history=store_history))
                    all_images = torch.cat(all_images_list, dim = 0)
                    
                tensor_to_image(all_images, self.xmin, self.xmax, str(self.results_folder / f'test-sample.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=class_label)
                torch.save(all_images, str(self.results_folder / f'test-sample.pt')) 
                if class_label is not None:
                    torch.save(classes_sample, str(self.results_folder / f'test-sample-classes.pt')) 
                if cond_rec:
                    tensor_to_image(target.squeeze(1), self.xmin, self.xmax, str(self.results_folder / f'test-sample-ref-well.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=class_label)
                    torch.save(target.squeeze(1), str(self.results_folder / f'test-sample-ref-well.pt'))
                if well_log is not None:
                    tensor_to_profile(unnormalize_to_zero_to_one(well_log[0]), all_images[torch.arange(self.num_samples),:,well_log[1]], self.xmin, self.xmax, str(self.results_folder / f'sample-well-compare.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=None, well_index=well_log[1])
                    torch.save(well_log, str(self.results_folder / f'test-sample-well-compare.pt'))
                if context is not None:
                    tensor_to_reflect(context[:,0], self.xmin, self.xmax, str(self.results_folder / f'test-sample-reflect.png'), nrow = int(math.sqrt(self.num_samples)), class_samples=classes_sample, label=class_label)
                    torch.save(context, str(self.results_folder / f'test-sample-reflect.pt'))
    
def denormalize(data, min_, max_):
    return data * (max_ - min_) + min_
    
def tensor_to_image(data, min_, max_, path, nrow, class_samples, label):
    h_f, w_f = to_2tuple(nrow)
    fig, axs = plt.subplots(h_f, w_f, figsize=(nrow*2,nrow*2), sharex = True, sharey = True)
    for i in range(h_f):
        for j in range(w_f):
            ax = axs[i,j]
            im = ax.imshow(denormalize(data[i*w_f+j].cpu().numpy(), min_, max_),cmap='jet', vmin=min_, vmax=max_)
            if label is not None:
                ax.set_title(f'{label[class_samples[i*w_f + j]]}')
    fig.subplots_adjust(hspace=-0.3) 
    plt.colorbar(im, ax=axs, shrink=0.6)
    plt.savefig(path, bbox_inches='tight', dpi=500)
    
def tensor_to_reflect(data, min_, max_, path, nrow, class_samples, label):
    h_f, w_f = to_2tuple(nrow)
    minx, maxx = data.min(), data.max()
    fig, axs = plt.subplots(h_f, w_f, figsize=(nrow*2,nrow*2), sharex = True, sharey = True)
    for i in range(h_f):
        for j in range(w_f):
            ax = axs[i,j]
            im = ax.imshow(data[i*w_f+j].cpu().numpy(),vmin=minx, vmax=maxx, cmap='gray')
            if label is not None:
                ax.set_title(f'{label[class_samples[i*w_f + j]]}')
    fig.subplots_adjust(hspace=-0.3) 
    plt.colorbar(im, ax=axs, shrink=0.6)
    plt.savefig(path, bbox_inches='tight', dpi=500)
    
def tensor_to_profile(data, pred, min_, max_, path, nrow, class_samples, label, well_index):
    h_f, w_f = to_2tuple(nrow)
    fig, axs = plt.subplots(h_f, w_f, figsize=(nrow*2,nrow*2), sharex = True, sharey = True)
    for i in range(h_f):
        for j in range(w_f):
            ax = axs[i,j]
            ax.plot(denormalize(data[i*w_f+j].cpu().numpy(), min_, max_), label='condition')
            ax.plot(denormalize(pred[i*w_f+j].cpu().numpy(), min_, max_), label='prediction')
            ax.legend()
            ax.set_ylim(min_, max_)
            if label is not None:
                ax.set_title(f'{label[class_samples[i*w_f + j]]}-{(well_index[i*w_f + j])}')
            else:
                ax.set_title(f'{(well_index[i*w_f + j])}')
    plt.savefig(path, bbox_inches='tight', dpi=500)
    
def split_data_to_size(data, size, stride):
    b, c, h, w = data.shape
    h_split, w_split =  (h-size[0]+1)//stride[0], (w-size[1]+1)//stride[1]
    b_new, c_new, h_new, w_new = b, h_split * w_split, size[0],size[1]
    data_split = torch.zeros(b_new,c_new,h_new,w_new)
    for i in range(h_split):
        for j in range(w_split):
            data_split[:,i*w_split+j,:,:] = data[:,0,i*stride[0]:i*stride[0]+h_new,j*stride[1]:j*stride[1]+w_new]
    return data_split.reshape(-1,1,h_new,w_new)

def random_masking(x, mask_ratio):
    """
    Perform per-sample random masking by per-sample shuffling.
    Per-sample shuffling is done by argsort random noise.
    x: [N, L, D], sequence
    """
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))
        
    noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
        
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([N, L], device=x.device)
    mask[:, :len_keep] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)

    return x_masked, mask, ids_restore

class WellEmbed(nn.Module):
    """ Vel to Well Embedding
    """
    def __init__(self, img_size=224, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        self.img_size = img_size
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=img_size[1], stride=img_size[1])

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x.reshape(-1,1,W)).transpose(1, 2).reshape(B, H, -1)
        return x

def get_mask(well_log):
    non_zero_elements = (well_log != 0).int()
    all_zero_cols = (non_zero_elements.sum(dim=-1) == 0)
    mask = torch.zeros_like(all_zero_cols)
    mask[all_zero_cols] = 1
    return (1 - mask.int())

class MemoryEfficientCrossAttention(nn.Module):
    # https://github.com/MatthieuTPHR/diffusers/blob/d80b531ff8060ec1ea982b65a1b8df70f73aa67c/src/diffusers/models/attention.py#L223
    def __init__(
        self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0, **kwargs
    ):
        super().__init__()
        print(
            f"Setting up {self.__class__.__name__}. Query dim is {query_dim}, context_dim is {context_dim} and using "
            f"{heads} heads with a dimension of {dim_head}."
        )
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.attention_op: Optional[Any] = None

    def forward(
        self,
        x,
        context=None,
        mask=None,
        additional_tokens=None,
        n_times_crossframe_attn_in_self=0,
    ):
        if additional_tokens is not None:
            # get the number of masked tokens at the beginning of the output sequence
            n_tokens_to_mask = additional_tokens.shape[1]
            # add additional token
            x = torch.cat([additional_tokens, x], dim=1)
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        if n_times_crossframe_attn_in_self:
            # reprogramming cross-frame attention as in https://arxiv.org/abs/2303.13439
            assert x.shape[0] % n_times_crossframe_attn_in_self == 0
            # n_cp = x.shape[0]//n_times_crossframe_attn_in_self
            k = repeat(
                k[::n_times_crossframe_attn_in_self],
                "b ... -> (b n) ...",
                n=n_times_crossframe_attn_in_self,
            )
            v = repeat(
                v[::n_times_crossframe_attn_in_self],
                "b ... -> (b n) ...",
                n=n_times_crossframe_attn_in_self,
            )

        b, _, _ = q.shape
        q, k, v = map(
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        # actually compute the attention, what we cannot get enough of
        out = xformers.ops.memory_efficient_attention(
            q, k, v, attn_bias=None, op=self.attention_op
        )

        # TODO: Use this directly in the attention operation, as a bias
        if exists(mask):
            raise NotImplementedError
        out = (
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        if additional_tokens is not None:
            # remove additional token
            out = out[:, n_tokens_to_mask:]
        return self.to_out(out)

class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim,
        context_dim=None,
        heads=8,
        dim_head=64,
        dropout=0.0,
        backend=None,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head**-0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.backend = backend

    def forward(
        self,
        x,
        context=None,
        mask=None,
        additional_tokens=None,
        n_times_crossframe_attn_in_self=0,
    ):
        h = self.heads

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        ## old
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        sim = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', sim, v)

        # del q, k, v
        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)

        return self.to_out(out)
    
class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=False):
        super().__init__()
        # self.attn1 = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention
        self.attn1 = MemoryEfficientCrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        # self.attn2 = CrossAttention(query_dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        self.attn2 = MemoryEfficientCrossAttention(query_dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None):
        return checkpoint(self._forward, (x, context), self.parameters(), self.checkpoint)

    def _forward(self, x, context=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x

class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)
    
class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)
    
def checkpoint(func, inputs, params, flag):
    """
    Evaluate a function without caching intermediate activations, allowing for
    reduced memory at the expense of extra compute in the backward pass.
    :param func: the function to evaluate.
    :param inputs: the argument sequence to pass to `func`.
    :param params: a sequence of parameters `func` depends on but does not
                   explicitly take as arguments.
    :param flag: if False, disable gradient checkpointing.
    """
    if flag:
        args = tuple(inputs) + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)


class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])

        with torch.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
        with torch.enable_grad():
            # Fixes a bug where the first op in run_function modifies the
            # Tensor storage in place, which is not allowed for detach()'d
            # Tensors.
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
            output_tensors = ctx.run_function(*shallow_copies)
        input_grads = torch.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )
        del ctx.input_tensors
        del ctx.input_params
        del output_tensors
        return (None, None) + input_grads

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    """
    def __init__(self, in_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels,
                                 inner_dim,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim)
                for d in range(depth)]
        )

        self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                              in_channels,
                                              kernel_size=1,
                                              stride=1,
                                              padding=0))
    # @torch.cuda.amp.autocast()
    def forward(self, x, context=None):
        # note: if no context is given, cross-attention defaults to self-attention
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        for block in self.transformer_blocks:
            x = block(x, context=context)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w).contiguous() # need .contiguous() for fix the warning
        x = self.proj_out(x)
        return x + x_in

class Imagetotoken(nn.Module):
    """
    Image to token embedding via 1x1 conv
    """
    def __init__(self, in_channels, out_channels, dropout=0., add_pos=True):
        super().__init__()
        self.add_pos = add_pos
        in_channels = in_channels + 2 if self.add_pos else in_channels 
        print(f'Image to token: {in_channels} -> {out_channels}; Add position: {self.add_pos}')
        self.proj = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size=1,
                              stride=1,
                              padding=0)
        self.norm = Normalize(out_channels)
        # self.dropout = nn.Dropout(dropout)
        
    def get_grid(self, shape, device, geo):
        batchsize, size_x, size_y = shape[0], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(geo[0], geo[1], size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(geo[3], geo[2], size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)
    
    def forward(self, x, geo=[0,1,1,0]):
        if self.add_pos:
            grid = self.get_grid(x.shape, x.device, geo)
            grid = grid.permute(0,3,1,2)
            x = torch.cat((x, grid), dim=1)
        # x = self.norm(x)
        x = self.proj(x)
        x = self.norm(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        # x = self.dropout(x)
        return x

def vel_to_reflection(x, vmin, vmax):
    """
    Convert velocity to reflection coefficient
    """
    r = torch.zeros_like(x)
    x_denormalize = denormalize(unnormalize_to_zero_to_one(x), vmin, vmax)
    r[...,1:,:] = (x_denormalize[...,1:,:] -x_denormalize[...,0:-1,:]) / (x_denormalize[...,1:,:] + x_denormalize[...,0:-1,:])
    return r

# dummy replace
def convert_module_to_f16(x):
    pass

def convert_module_to_f32(x):
    pass

    
# example

if __name__ == '__main__':
    num_classes = 10

    model = Unet(
        dim = 64,
        dim_mults = (1, 2, 4, 8),
        num_classes = num_classes,
        cond_drop_prob = 0.5
    )

    diffusion = GaussianDiffusion(
        model,
        image_size = 128,
        timesteps = 1000
    ).cuda()

    training_images = torch.randn(8, 3, 128, 128).cuda() # images are normalized from 0 to 1
    image_classes = torch.randint(0, num_classes, (8,)).cuda()    # say 10 classes

    loss = diffusion(training_images, classes = image_classes)
    loss.backward()

    # do above for many steps

    sampled_images = diffusion.sample(
        classes = image_classes,
        cond_scale = 3.                # condition scaling, anything greater than 1 strengthens the classifier free guidance. reportedly 3-8 is good empirically
    )

    sampled_images.shape # (8, 3, 128, 128)

