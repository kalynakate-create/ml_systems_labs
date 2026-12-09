import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_ROOT = "./data"
N_TRAIN = 6000
N_TEST = 1500
SEED = 42

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


def get_datasets():
    train_full = datasets.FashionMNIST(DATA_ROOT, train=True, download=True, transform=_TRANSFORM)
    test_full = datasets.FashionMNIST(DATA_ROOT, train=False, download=True, transform=_TRANSFORM)

    g = torch.Generator().manual_seed(SEED)
    train_idx = torch.randperm(len(train_full), generator=g)[:N_TRAIN]
    test_idx = torch.randperm(len(test_full), generator=g)[:N_TEST]

    return Subset(train_full, train_idx.tolist()), Subset(test_full, test_idx.tolist())


def get_dataloaders(batch_size=128, num_workers=2):
    train_ds, test_ds = get_datasets()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def get_calibration_images(n=500):
    _, test_ds = get_datasets()
    xs = torch.stack([test_ds[i][0] for i in range(min(n, len(test_ds)))])
    return xs
