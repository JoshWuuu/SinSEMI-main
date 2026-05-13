from pathlib import Path

from PIL import Image
from torch.utils import data
from torchvision import transforms


class Dataset(data.Dataset):
    def __init__(self, folder, image_size, blurry_img=False, exts=('jpg', 'jpeg', 'png')):
        super().__init__()
        self.folder = folder
        self.image_size = image_size
        self.blurry_img = blurry_img
        self.paths = [p for ext in exts for p in Path(folder).glob(f'**/*.{ext}')]
        if blurry_img:
            self.folder_recon = folder + '_recon/'
            self.paths_recon = [p for ext in exts for p in Path(self.folder_recon).glob(f'**/*.{ext}')]

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: (x - x.mean()) / (x.std() + 1e-8)),
        ])

    def __len__(self):
        return len(self.paths) * 128

    def __getitem__(self, index):
        img = Image.open(self.paths[0]).convert('L')
        if self.blurry_img:
            img_recon = Image.open(self.paths_recon[0]).convert('L')
            return self.transform(img), self.transform(img_recon)
        return self.transform(img)
