"""
Lab 11 — Task 1: Corruption robustness tests
Task 2: FGSM attack and adversarial training

Uses MNIST + simple CNN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

# ── Model ──

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Data ──

transform = transforms.ToTensor()
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

# ── Train baseline ──

def train_model(model, loader, epochs=3, adv_training=False, adv_eps=0.03):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if adv_training:
                # generate adversarial examples for half the batch
                half = images.size(0) // 2
                clean = images[:half]
                adv_src = images[half:]
                adv_labels = labels[half:]
                adv_src.requires_grad_(True)
                out = model(adv_src)
                loss_adv = F.cross_entropy(out, adv_labels)
                loss_adv.backward()
                adv_images = (adv_src + adv_eps * adv_src.grad.sign()).clamp(0, 1).detach()
                images = torch.cat([clean, adv_images])
            optimizer.zero_grad()
            output = model(images)
            loss = F.cross_entropy(output, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1}/{epochs}, loss: {total_loss/len(loader):.4f}")

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / total

print("Training baseline CNN...")
baseline = SimpleCNN().to(device)
train_model(baseline, train_loader, epochs=3)
print(f"Baseline test accuracy: {evaluate(baseline, test_loader):.4f}")

# ═══════════════════════════════════════
# TASK 1 — Corruption robustness
# ═══════════════════════════════════════

def corrupt_and_evaluate(model, test_set, corruption_fn, params, param_name):
    accs = []
    for p in params:
        images_all, labels_all = [], []
        for img, label in test_set:
            corrupted = corruption_fn(img, p)
            images_all.append(corrupted)
            labels_all.append(label)
        images_t = torch.stack(images_all).to(device)
        labels_t = torch.tensor(labels_all).to(device)
        model.eval()
        with torch.no_grad():
            pred = model(images_t).argmax(1)
            acc = (pred == labels_t).float().mean().item()
        accs.append(acc)
        print(f"  {param_name}={p}: accuracy={acc:.4f}")
    return accs

def add_gaussian_noise(img, sigma):
    if sigma == 0:
        return img
    return (img + sigma * torch.randn_like(img)).clamp(0, 1)

def add_blur(img, radius):
    if radius == 0:
        return img
    np_img = img.numpy()[0]
    blurred = gaussian_filter(np_img, sigma=radius)
    return torch.tensor(blurred).unsqueeze(0)

def adjust_brightness(img, factor):
    return (img * factor).clamp(0, 1)

print("\n=== TASK 1: Corruption Robustness ===")

noise_sigmas = [0, 0.05, 0.1, 0.2]
blur_radii = [0, 1, 2]
brightness_factors = [0.5, 0.75, 1.0, 1.25, 1.5]

print("\nGaussian noise:")
noise_accs = corrupt_and_evaluate(baseline, test_set, add_gaussian_noise, noise_sigmas, "sigma")

print("\nBlur:")
blur_accs = corrupt_and_evaluate(baseline, test_set, add_blur, blur_radii, "radius")

print("\nBrightness:")
bright_accs = corrupt_and_evaluate(baseline, test_set, adjust_brightness, brightness_factors, "factor")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(noise_sigmas, noise_accs, "o-")
axes[0].set_xlabel("Gaussian noise sigma")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Noise Robustness")
axes[0].set_ylim(0, 1)
axes[0].grid(True)

axes[1].plot(blur_radii, blur_accs, "s-")
axes[1].set_xlabel("Blur radius")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Blur Robustness")
axes[1].set_ylim(0, 1)
axes[1].grid(True)

axes[2].plot(brightness_factors, bright_accs, "^-")
axes[2].set_xlabel("Brightness factor")
axes[2].set_ylabel("Accuracy")
axes[2].set_title("Brightness Robustness")
axes[2].set_ylim(0, 1)
axes[2].grid(True)

plt.tight_layout()
plt.savefig("task1_corruption_robustness.png", dpi=150)
plt.close()
print("\nSaved: task1_corruption_robustness.png")

# ═══════════════════════════════════════
# TASK 2 — FGSM attack and defence
# ═══════════════════════════════════════

def fgsm_attack(model, images, labels, epsilon):
    images = images.clone().detach().requires_grad_(True).to(device)
    labels = labels.to(device)
    output = model(images)
    loss = F.cross_entropy(output, labels)
    model.zero_grad()
    loss.backward()
    x_adv = (images + epsilon * images.grad.sign()).clamp(0, 1)
    return x_adv.detach()

def evaluate_fgsm(model, loader, epsilon):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        adv = fgsm_attack(model, images, labels, epsilon)
        pred = model(adv).argmax(1)
        correct += (pred == labels.to(device)).sum().item()
        total += labels.size(0)
    return correct / total

print("\n=== TASK 2: FGSM Attack & Defence ===")

epsilons = [0, 0.01, 0.02, 0.05, 0.1]

print("\nBaseline model under FGSM:")
baseline_fgsm_accs = []
for eps in epsilons:
    acc = evaluate_fgsm(baseline, test_loader, eps)
    baseline_fgsm_accs.append(acc)
    print(f"  eps={eps}: accuracy={acc:.4f}")

print("\nTraining adversarially-trained model (eps=0.03, 50/50)...")
robust_model = SimpleCNN().to(device)
train_model(robust_model, train_loader, epochs=5, adv_training=True, adv_eps=0.03)

print("\nRobust model — clean accuracy:", evaluate(robust_model, test_loader))

print("\nRobust model under FGSM:")
robust_fgsm_accs = []
for eps in epsilons:
    acc = evaluate_fgsm(robust_model, test_loader, eps)
    robust_fgsm_accs.append(acc)
    print(f"  eps={eps}: accuracy={acc:.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epsilons, baseline_fgsm_accs, "o-", label="Baseline")
ax.plot(epsilons, robust_fgsm_accs, "s-", label="Adversarial training")
ax.set_xlabel("FGSM epsilon")
ax.set_ylabel("Accuracy")
ax.set_title("FGSM Attack: Baseline vs Adversarially Trained")
ax.legend()
ax.set_ylim(0, 1)
ax.grid(True)
plt.tight_layout()
plt.savefig("task2_fgsm_tradeoff.png", dpi=150)
plt.close()
print("\nSaved: task2_fgsm_tradeoff.png")

clean_base = baseline_fgsm_accs[0]
clean_robust = robust_fgsm_accs[0]
adv_base = baseline_fgsm_accs[3]  # eps=0.05
adv_robust = robust_fgsm_accs[3]
print(f"\nTrade-off summary:")
print(f"  Baseline  — clean: {clean_base:.4f}, robust (eps=0.05): {adv_base:.4f}")
print(f"  Adv-train — clean: {clean_robust:.4f}, robust (eps=0.05): {adv_robust:.4f}")
print(f"  Clean accuracy drop: {clean_base - clean_robust:+.4f}")
print(f"  Robust accuracy gain: {adv_robust - adv_base:+.4f}")
