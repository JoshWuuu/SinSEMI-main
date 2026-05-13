import argparse
import os

import cv2
import torch

from SinSEMI.functions import create_img_scales
from SinSEMI.models import MultiScaleGaussianDiffusion, SinDDMNet
from SinSEMI.trainer import MultiscaleTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default='SinSEMI', help='training scope (subfolder of results).')
    parser.add_argument("--mode", default='train', choices=['train', 'sample'])
    # Dataset
    parser.add_argument("--dataset_folder", default='./data/training_data/Line_Pair/')
    parser.add_argument("--image_name", default='line_pair_bridge_defect.png')
    parser.add_argument("--results_folder", default='./results/')
    parser.add_argument("--lpips_guidance", action='store_true', help='use LPIPS guidance during sampling.')
    # Net
    parser.add_argument("--dim", default=160, type=int, help='widest channel dimension for conv blocks.')
    # Diffusion
    parser.add_argument("--scale_factor", default=1.4, type=float, help='downscaling step per scale.')
    parser.add_argument("--sigma", default=0.35, type=float,
                        help='Schrodinger-Bridge noise scale (paper: 0.35 for line pairs).')
    # Training
    parser.add_argument("--train_batch_size", default=32, type=int)
    parser.add_argument("--grad_accumulate", default=1, type=int)
    parser.add_argument("--train_num_steps", default=120001, type=int)
    parser.add_argument("--save_and_sample_every", default=10000, type=int)
    parser.add_argument("--avg_window", default=100, type=int)
    parser.add_argument("--train_lr", default=1e-4, type=float)
    parser.add_argument("--sched_k_milestones", nargs="+", default=[20, 40, 70, 80, 90, 110], type=int,
                        help='lr scheduler steps x 1000.')
    parser.add_argument("--load_milestone", default=0, type=int, help='load checkpoint milestone (0 to skip).')
    # Sampling
    parser.add_argument("--sample_batch_size", default=100, type=int)
    parser.add_argument("--sample_t_list", nargs="+", type=int, default=None,
                        help='list of timesteps per scale at sample time. Defaults to [300]*n_scales.')
    # Device
    parser.add_argument("--device_num", default=0, type=int)

    args = parser.parse_args()

    print(f'num devices: {torch.cuda.device_count()}')
    device = f"cuda:{args.device_num}"
    sched_milestones = [val * 1000 for val in args.sched_k_milestones]
    results_folder = os.path.join(args.results_folder, args.scope)

    sizes, _, scale_factor, n_scales = create_img_scales(
        args.dataset_folder, args.image_name,
        scale_factor=args.scale_factor,
        create=True,
        auto_scale=50000,
    )

    model = SinDDMNet(dim=args.dim, multiscale=True, device=device).to(device)

    ms_diffusion = MultiScaleGaussianDiffusion(
        folder=args.dataset_folder,
        denoise_fn=model,
        n_scales=n_scales,
        image_sizes=sizes,
        sigma=args.sigma,
        loss_type='l2',
        device=device,
    ).to(device)

    trainer = MultiscaleTrainer(
        ms_diffusion,
        folder=args.dataset_folder,
        n_scales=n_scales,
        scale_factor=scale_factor,
        image_sizes=sizes,
        train_batch_size=args.train_batch_size,
        train_lr=args.train_lr,
        train_num_steps=args.train_num_steps,
        gradient_accumulate_every=args.grad_accumulate,
        ema_decay=0.995,
        save_and_sample_every=args.save_and_sample_every,
        avg_window=args.avg_window,
        sched_milestones=sched_milestones,
        results_folder=results_folder,
        device=device,
    )

    if args.load_milestone > 0:
        trainer.load(milestone=args.load_milestone)

    if args.mode == 'train':
        trainer.train()
        print('train complete')
        print('result is saved in:', results_folder)
    elif args.mode == 'sample':
        max_scale = trainer.n_scales - 1
        orig_x_path = os.path.join(args.dataset_folder, f'scale_{max_scale}', args.image_name)
        orig_x = cv2.imread(orig_x_path)
        orig_x = cv2.cvtColor(orig_x, cv2.COLOR_BGR2GRAY) / 255.0
        mean, std = orig_x.mean(), orig_x.std()
        print(mean, std)

        x1 = trainer.data_list[0][1][1]
        t_list = args.sample_t_list if args.sample_t_list else [300] * n_scales
        trainer.sample_scales(
            x1=x1,
            mean_std=(mean, std),
            batch_size=args.sample_batch_size,
            custom_t_list=t_list,
            lpips_guidance=args.lpips_guidance,
        )


if __name__ == '__main__':
    main()
