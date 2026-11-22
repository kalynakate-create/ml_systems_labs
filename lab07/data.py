"""Fashion-MNIST loading, subsampled for tractable runtime in this
environment (CPU-only container, no GPU). Full Fashion-MNIST is 60k/10k
images; every lab here uses a fixed-seed subsample (default 6000 train /
1500 test) so that the many sweeps required (num_workers, batch size,
LR schedules, pruning sparsities, distillation) complete in minutes rather
than hours, while still being large enough for multi-batch, multi-epoch
dynamics to be meaningful. This is documented as a scope reduction in each
lab's report.md.
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_ROOT = "./data"
N_TRAIN = 6000
N_TEST = 1500
SEED = 42

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


def get_datasets(n_train=N_TRAIN, n_test=N_TEST, seed=SEED):
    full_train = datasets.FashionMNIST(DATA_ROOT, train=True, download=True, transform=_transform)
    full_test = datasets.FashionMNIST(DATA_ROOT, train=False, download=True, transform=_transform)

    g = torch.Generator().manual_seed(seed)
    train_idx = torch.randperm(len(full_train), generator=g)[:n_train]
    test_idx = torch.randperm(len(full_test), generator=g)[:n_test]

    return Subset(full_train, train_idx.tolist()), Subset(full_test, test_idx.tolist())


def get_dataloaders(batch_size=128, num_workers=0, n_train=N_TRAIN, n_test=N_TEST, seed=SEED):
    train_ds, test_ds = get_datasets(n_train, n_test, seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                              num_workers=0)
    return train_loader, test_loader


def get_calibration_images(n=500, seed=SEED):
    """500 random training images (no labels needed) for static quantization calibration."""
    train_ds, _ = get_datasets(seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    idx = torch.randperm(len(train_ds), generator=g)[:n]
    imgs = torch.stack([train_ds[i][0] for i in idx])
    return imgs


if __name__ == "__main__":
    tr, te = get_dataloaders()
    print(f"train batches: {len(tr)} ({len(tr.dataset)} images), "
          f"test batches: {len(te)} ({len(te.dataset)} images)")
    x, y = next(iter(tr))
    print("batch shape:", x.shape, "label shape:", y.shape)
