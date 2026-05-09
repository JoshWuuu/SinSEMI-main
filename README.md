# SinSEMI

Reference implementation for **SinSEMI: A One-Shot Image Generation Model and Data-Efficient Evaluation Framework for Semiconductor Inspection Equipment** (Wu & Li, arXiv:2511.06740).

SinSEMI is a multi-scale, flow-based one-shot generative model. It is trained from a single semiconductor optical image and generates diverse, high-fidelity samples of the same structure. Training uses Schrödinger-Bridge Conditional Flow Matching (SB-CFM); sampling uses Euler–Maruyama on the learned SDE with optional LPIPS energy guidance.

## Requirements

```bash
python -m pip install -r requirements.txt
```

The pinned `requirements.txt` targets CUDA 11 + Python 3.8 + torch 2.1.0. For a CPU-only environment, install `torch==2.1.0` and `torchvision==0.16.0` from the PyTorch CPU index instead, plus the rest of the dependencies.

## Training

```bash
python main.py --mode train \
               --dataset_folder ./data/training_data/Line_Pair/ \
               --image_name line_pair_bridge_defect.png \
               --results_folder ./results/ \
               --scope my_run
```

Per-scale image pyramids and upsampled blurry targets are written into `--dataset_folder/scale_<i>/` and `scale_<i>_recon/` on the first run. Checkpoints are saved every `--save_and_sample_every` steps to `<results_folder>/<scope>/model-<milestone>.pt`.

Defaults reproduce the paper hyperparameters: `--scale_factor 1.4`, `--sigma 0.35`, `--train_batch_size 32`, `--train_num_steps 120001`, `--train_lr 1e-4`. `--sigma` is the SB noise scale; the paper used 0.35 for line-pair structures.

## Sampling

```bash
python main.py --mode sample \
               --dataset_folder ./data/training_data/Line_Pair/ \
               --image_name line_pair_bridge_defect.png \
               --results_folder ./results/ \
               --scope my_run \
               --load_milestone 12 \
               --sample_t_list 300 300 300
```

`--sample_t_list` gives the number of Euler–Maruyama steps per scale (paper default: 300 per scale). Add `--lpips_guidance` to enable the LPIPS energy guidance term during sampling (paper's `SinSEMI+Energy` variant).

## SIFID & LPIPS evaluation

SIFID and LPIPS scoring follow the standard implementations from [lpips-pytorch](https://github.com/S-aiueo32/lpips-pytorch):

```bash
# SIFID
python sifid_lpips/sifid_score.py --path2real <real_image_path> --path2fake <fake_folder>
# LPIPS
python sifid_lpips/lpips.py --path2real <real_image_path> --path2fake <fake_folder>
```

## Segmentation evaluation

```bash
python segmentation/segmentation_evaluation.py \
       --path2real-defect <real_with_defect_folder> \
       --path2real-nodefect <real_without_defect_folder> \
       --path2fake <fake_folder>
```

Pretrained segmentation models and example outputs: [Google Drive link](https://drive.google.com/file/d/1zJUb9eco9ul2eduSmYJ0JpWvlkLx39DW/view?usp=sharing).

## Data and pretrained models

- Training images: `./data/training_data/`
- Evaluation images (zip): `./data/evaluation_data/`
- Pretrained generators: [Google Drive link](https://drive.google.com/file/d/1sltmYL0K2NRw2-CXjw52gFDXPfQCNC3L/view?usp=sharing)

All images are PNG.

## Citation

```bibtex
@article{wu2025sinsemi,
  title  = {SinSEMI: A One-Shot Image Generation Model and Data-Efficient Evaluation Framework for Semiconductor Inspection Equipment},
  author = {Wu, ChunLiang and Li, Xiaochun},
  journal = {arXiv preprint arXiv:2511.06740},
  year   = {2025},
  url    = {https://arxiv.org/abs/2511.06740}
}
```

## Acknowledgments

The multi-scale denoiser architecture is adapted from [SinDDM](https://github.com/fallenshock/SinDDM); the SB-CFM training objective follows Tong et al., *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* (2023); the LPIPS energy-guidance scheme is inspired by Yu et al., *FreeDoM* (2023).
