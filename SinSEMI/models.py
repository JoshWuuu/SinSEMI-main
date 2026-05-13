"""
the DDPM model was originally based on
https://github.com/lucidrains/denoising-diffusion-pytorch
"""

import math

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from tqdm import tqdm

from SinSEMI.dataset import Dataset
from SinSEMI.functions import default, exists
from SinSEMI.lpips_pytorch import LPIPS


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = x.float()[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class SinDDMConvBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, mult=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        ) if exists(time_emb_dim) else None

        self.time_reshape = nn.Conv2d(time_emb_dim, dim, 1)
        self.ds_conv = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim_out * mult, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim_out * mult, dim_out, 3, padding=1),
        )
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        h = self.ds_conv(x)
        if exists(self.mlp):
            assert exists(time_emb), 'time emb must be passed in'
            condition = self.mlp(time_emb)
            condition = rearrange(condition, 'b c -> b c 1 1')
            condition = self.time_reshape(condition)
            h = h + condition
        h = self.net(h)
        return h + self.res_conv(x)


class SinDDMNet(nn.Module):
    def __init__(self, dim, out_dim=None, channels=1, with_time_emb=True, multiscale=True, device=None):
        super().__init__()
        self.device = device
        self.channels = channels
        self.multiscale = multiscale

        if with_time_emb:
            time_dim = 32
            if multiscale:
                self.SinEmbTime = SinusoidalPosEmb(time_dim)
                self.SinEmbScale = SinusoidalPosEmb(time_dim)
                self.time_mlp = nn.Sequential(
                    nn.Linear(time_dim * 2, time_dim * 4),
                    nn.GELU(),
                    nn.Linear(time_dim * 4, time_dim),
                )
            else:
                self.time_mlp = nn.Sequential(
                    SinusoidalPosEmb(time_dim),
                    nn.Linear(time_dim, time_dim * 4),
                    nn.GELU(),
                    nn.Linear(time_dim * 4, time_dim),
                )
        else:
            time_dim = None
            self.time_mlp = None

        half_dim = int(dim / 2)
        self.l1 = SinDDMConvBlock(channels, half_dim, time_emb_dim=time_dim)
        self.l2 = SinDDMConvBlock(half_dim, dim, time_emb_dim=time_dim)
        self.l3 = SinDDMConvBlock(dim, dim, time_emb_dim=time_dim)
        self.l4 = SinDDMConvBlock(dim, half_dim, time_emb_dim=time_dim)

        out_dim = default(out_dim, channels)
        self.final_conv = nn.Sequential(nn.Conv2d(half_dim, out_dim, 1))

    def forward(self, x, time, scale=None):
        if exists(self.multiscale):
            time = time.view(-1)
            scale_tensor = torch.ones(size=time.shape, device=self.device) * scale
            t = self.SinEmbTime(time)
            s = self.SinEmbScale(scale_tensor)
            cond_vec = self.time_mlp(torch.cat((t, s), dim=1))
        else:
            cond_vec = self.time_mlp(time) if exists(self.time_mlp) else None

        x = self.l1(x, cond_vec)
        x = self.l2(x, cond_vec)
        x = self.l3(x, cond_vec)
        x = self.l4(x, cond_vec)
        return self.final_conv(x)


def space_indices(num_steps, count):
    assert count <= num_steps
    frac_stride = 1 if count <= 1 else (num_steps - 1) / (count - 1)
    cur_idx = 0.0
    taken_steps = []
    for _ in range(count):
        taken_steps.append(round(cur_idx))
        cur_idx += frac_stride
    return taken_steps


class MultiScaleGaussianDiffusion(nn.Module):
    def __init__(
            self,
            denoise_fn,
            folder,
            *,
            n_scales,
            image_sizes,
            sigma=0.35,
            loss_type='l2',
            device=None,
    ):
        super().__init__()
        self.device = device
        self.n_scales = n_scales
        self.image_sizes = list(image_sizes)
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.sigma = sigma

        self.input_paths = []
        self.ds_list = []
        self.data_list = []
        # Uniform per-scale weighting; multinomial sampler covers all N scales (paper eq. 3).
        self.num_timesteps_trained = [100] * n_scales

        for i in range(n_scales):
            self.input_paths.append(folder + 'scale_' + str(i))
            blurry = i > 0
            self.ds_list.append(Dataset(self.input_paths[i], image_sizes[i], blurry))
            if blurry:
                data = self.ds_list[i][0]
                self.data_list.append((data[0].to(device), data[1].to(device)))
            else:
                cur_image = self.ds_list[i][0].to(device)
                self.data_list.append((cur_image, torch.randn_like(cur_image)))

        self.lpips = LPIPS(net_type="squeeze", version="0.1").to(device)

    @torch.no_grad()
    def sde_sampling(self, steps, x1, s, nfe=None, lpips_guidance=False):
        xt = x1.detach().to(self.device)
        xs = []

        if nfe is not None:
            steps_list = space_indices(steps, nfe + 1)
        else:
            steps_list = space_indices(steps, steps - 1)
        steps_list = steps_list[::-1]

        step_size = 1 / (len(steps_list) + 1)
        t = 1
        for _ in tqdm(range(len(steps_list) + 1)):
            step_tensor = torch.full((xt.shape[0],), t, device=self.device).float()
            with torch.no_grad():
                out = self.denoise_fn(xt, step_tensor, s)
            diffusion_coefficient = ((t * (1 - t)) ** 0.5) * self.sigma

            grad = 0
            if lpips_guidance:
                grad = self.fid_energy(xt, t, s)
                g_norm = grad.flatten(1).norm(dim=1).mean()
                o_norm = out.flatten(1).norm(dim=1).mean()
                grad = grad / (g_norm + 1e-8) * o_norm

            xt = xt - step_size * (out + grad) + torch.randn_like(xt) * np.sqrt(step_size) * diffusion_coefficient
            t = t - step_size
            xs.append(xt.detach().cpu())

        traj = torch.flip(torch.stack(xs, dim=1), dims=(1,))
        return traj

    def p_losses(self, x1, x0, t, s):
        # Conditional Flow Matching with Schrodinger-Bridge variance schedule (paper eqs. 1-3):
        #   x_t = (1-t) x0 + t x1 + sqrt(t(1-t)) * sigma * eps
        #   u_t = x1 - x0 + sigma * eps * (1-2t) / (2 sqrt(t(1-t)))
        var = t * (1 - t)
        eps_scaled = torch.randn_like(x0) * self.sigma
        xt = (1 - t) * x0 + t * x1 + eps_scaled * var.sqrt()
        dvar = (1 - 2 * t) / (2 * var.sqrt() + 1e-2)
        dvar = torch.where(dvar.abs() > 2, torch.full_like(dvar, 2.0), dvar)
        label = x1 - x0 + eps_scaled * dvar
        pred = self.denoise_fn(xt, t, s)
        if self.loss_type == 'l1':
            return F.l1_loss(pred, label)
        return F.mse_loss(pred, label)

    def forward(self, x, s, *args, **kwargs):
        x_orig, x_recon = x[0], x[1]
        if s == 0:
            x_recon = torch.randn_like(x_orig)
        b, c, h, w = x_orig.shape
        img_size = self.image_sizes[s]
        assert h == img_size[0] and w == img_size[1], f'height and width of image must be {img_size}'
        t = torch.rand((x_orig.shape[0],), device=x_orig.device).view(-1, 1, 1, 1)
        return self.p_losses(x_recon, x_orig, t, s)

    def fid_energy(self, y, t, s):
        # Perturbed reference c = p_t^s(c | x0, x1), then -grad LPIPS(c, y) is the
        # training-free guidance signal (paper eq. 5 / Algorithm 1).
        y.requires_grad_(True)
        x_orig, x_recon = self.data_list[s]
        var = t * (1 - t)
        x_t = (1 - t) * x_orig + t * x_recon + torch.randn_like(x_orig) * var ** 0.5 * self.sigma
        x_t = x_t.unsqueeze(0)

        with torch.enable_grad():
            x_t_expanded = x_t.expand(y.size(0), -1, -1, -1)
            energy = self.lpips(x_t_expanded, y).view(y.size(0))
            grad = autograd.grad(
                outputs=energy,
                inputs=y,
                grad_outputs=torch.ones_like(energy),
                create_graph=False,
                retain_graph=False,
                allow_unused=True,
            )[0]
        return grad.detach()
