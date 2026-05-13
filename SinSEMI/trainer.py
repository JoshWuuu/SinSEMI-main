"""
the DDPM trainer was originally based on
https://github.com/lucidrains/denoising-diffusion-pytorch
"""

import copy
import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils import data
from torchvision import utils

from SinSEMI.dataset import Dataset
from SinSEMI.functions import cycle
from SinSEMI.models import EMA


class MultiscaleTrainer:
    def __init__(
            self,
            ms_diffusion_model,
            folder,
            *,
            ema_decay=0.995,
            n_scales=None,
            scale_factor=1,
            image_sizes=None,
            train_batch_size=32,
            train_lr=2e-5,
            train_num_steps=100000,
            gradient_accumulate_every=2,
            step_start_ema=2000,
            update_ema_every=10,
            save_and_sample_every=25000,
            avg_window=100,
            sched_milestones=None,
            results_folder='./results',
            device=None,
    ):
        super().__init__()
        self.device = device
        self.sched_milestones = sched_milestones or [10000, 30000, 60000, 80000, 90000]
        self.image_sizes = image_sizes or []

        self.model = ms_diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every
        self.step_start_ema = step_start_ema
        self.save_and_sample_every = save_and_sample_every
        self.avg_window = avg_window

        self.batch_size = train_batch_size
        self.n_scales = n_scales
        self.scale_factor = scale_factor
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps

        self.input_paths = []
        self.ds_list = []
        self.dl_list = []
        self.data_list = []
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(parents=True, exist_ok=True)

        for i in range(n_scales):
            self.input_paths.append(folder + 'scale_' + str(i))
            blurry = i > 0
            ds = Dataset(self.input_paths[i], image_sizes[i], blurry)
            self.ds_list.append(ds)
            self.dl_list.append(
                cycle(data.DataLoader(ds, batch_size=train_batch_size, shuffle=True, pin_memory=True)))

            batch = next(self.dl_list[i])
            if blurry:
                self.data_list.append((batch[0].to(self.device), batch[1].to(self.device)))
            else:
                cur_image = batch.to(self.device)
                self.data_list.append((cur_image, torch.randn_like(cur_image)))

        self.opt = Adam(self.model.parameters(), lr=train_lr)
        self.scheduler = MultiStepLR(self.opt, milestones=self.sched_milestones, gamma=0.5)

        self.step = 0
        self.running_loss = []

        self.reset_parameters()

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def save(self, milestone):
        ckpt = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict(),
            'sched': self.scheduler.state_dict(),
            'running_loss': self.running_loss,
        }
        torch.save(ckpt, str(self.results_folder / f'model-{milestone}.pt'))
        plt.rcParams['figure.figsize'] = [16, 8]
        plt.plot(self.running_loss)
        plt.grid(True)
        plt.ylim((0, 2))
        plt.savefig(str(self.results_folder / 'running_loss'))
        plt.clf()

    def load(self, milestone):
        ckpt = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=self.device)
        self.step = ckpt['step']
        self.model.load_state_dict(ckpt['model'])
        self.ema_model.load_state_dict(ckpt['ema'])
        self.scheduler.load_state_dict(ckpt['sched'])
        self.running_loss = ckpt['running_loss']

    def train(self):
        loss_avg = 0
        s_weights = torch.tensor(self.model.num_timesteps_trained, device=self.device, dtype=torch.float)
        while self.step < self.train_num_steps:
            s = torch.multinomial(input=s_weights, num_samples=1)
            for _ in range(self.gradient_accumulate_every):
                data_s = self.data_list[s]
                loss = self.model(data_s, s)
                loss_avg += loss.item()
                (loss / self.gradient_accumulate_every).backward()

            clip_grad_norm_(self.model.parameters(), 1.0)
            if self.step % self.avg_window == 0:
                print(f'step:{self.step} loss:{loss_avg / self.avg_window}')
                self.running_loss.append(loss_avg / self.avg_window)
                loss_avg = 0

            self.opt.step()
            self.opt.zero_grad()

            if self.step % self.update_ema_every == 0:
                self.step_ema()
            self.scheduler.step()
            self.step += 1
            if self.step % self.save_and_sample_every == 0:
                milestone = self.step // self.save_and_sample_every
                self.save(milestone)

        print('training completed')

    @torch.no_grad()
    def sample_scales(self, x1, mean_std, batch_size=16, custom_scales=None,
                      custom_t_list=None, desc=None, lpips_guidance=False):
        if desc is None:
            desc = f'sample_{str(datetime.datetime.now()).replace(":", "_")}'

        if custom_scales is None:
            n_scales = self.n_scales
        else:
            n_scales = len(custom_scales)

        t_list = custom_t_list
        res_sub_folder = '_'.join(str(e) for e in t_list)
        x1_shape = x1.repeat(batch_size, 1, 1, 1)

        samples_from_scales = [torch.randn_like(x1_shape)]
        mean, std = mean_std
        for scale in range(n_scales):
            cur_x = samples_from_scales[-1]
            cur_x = F.interpolate(cur_x, size=self.image_sizes[scale], mode='bilinear')
            xs = self.ema_model.sde_sampling(
                t_list[scale], cur_x, scale, lpips_guidance=lpips_guidance)
            samples_from_scales.append(xs[:, 0, ...])

        final_img = (samples_from_scales[-1] * std) + mean
        final_results_folder = self.results_folder / f'final_samples_unbatched_{desc}'
        final_results_folder.mkdir(parents=True, exist_ok=True)
        for b in range(batch_size):
            utils.save_image(final_img[b], str(final_results_folder / res_sub_folder) + f'_out_b{b}.png')
