import time

import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import EmissionsTracker

from data import get_dataloaders
from model import BaselineCNN

CKPT_PATH = "baseline.pt"


def run_training_epoch():
    train_loader, _ = get_dataloaders(batch_size=128, num_workers=2)
    model = BaselineCNN()
    opt = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for x, y in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()


def run_inference_pass(n=500):
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(n):
            model(x)


def main():
    print("Measuring ONE training epoch (6000 samples, batch=128) with CodeCarbon...")
    tracker = EmissionsTracker(
        project_name="lab9_training_epoch",
        output_dir=".",
        output_file="emissions_training.csv",
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    t0 = time.perf_counter()
    run_training_epoch()
    train_wall = time.perf_counter() - t0
    train_emissions_kg = tracker.stop()

    print(f"Training epoch wall time: {train_wall:.2f} s")
    print(f"Training epoch estimated CO2: {train_emissions_kg*1000:.4f} g CO2eq")

    print("\nMeasuring 500 single-sample inference calls with CodeCarbon...")
    tracker2 = EmissionsTracker(
        project_name="lab9_inference_pass",
        output_dir=".",
        output_file="emissions_inference.csv",
        log_level="error",
        save_to_file=True,
    )
    tracker2.start()
    t0 = time.perf_counter()
    run_inference_pass(500)
    infer_wall = time.perf_counter() - t0
    infer_emissions_kg = tracker2.stop()

    print(f"Inference pass (500 calls) wall time: {infer_wall:.2f} s")
    print(f"Inference pass estimated CO2: {infer_emissions_kg*1000:.4f} g CO2eq")

    note = (
        "These are ESTIMATES, not measurements, for several stated reasons: (1) this process runs "
        "inside a virtualized cloud container with no access to RAPL/NVML hardware power counters, "
        "so CodeCarbon falls back to a TDP-based model (nameplate thermal design power times CPU "
        "utilization) rather than reading actual drawn watts; (2) the container's vCPUs are "
        "time-shared with other tenants on the physical host, so the 'CPU utilization' CodeCarbon "
        "observes does not correspond to a dedicated machine's utilization; (3) the grid carbon "
        "intensity used to convert kWh to CO2eq is a regional/national average for wherever "
        "CodeCarbon believes this container is physically located (which may be wrong for a cloud "
        "VM, and does not reflect the real-time generation mix at the moment of the run); and (4) "
        "training here is a single epoch on a 6000-image subsample, not the full dataset or a full "
        "training run, so it under-estimates a real full-scale training job's footprint by roughly "
        "the ratio of epochs-and-dataset-size actually used in practice.")
    print(f"\n{note}")

    with open("energy_carbon_results.txt", "w") as f:
        f.write(f"train_epoch_wall_s={train_wall:.3f}\n")
        f.write(f"train_epoch_co2_g={train_emissions_kg*1000:.5f}\n")
        f.write(f"inference_500calls_wall_s={infer_wall:.3f}\n")
        f.write(f"inference_500calls_co2_g={infer_emissions_kg*1000:.5f}\n")
        f.write(f"\n{note}\n")


if __name__ == "__main__":
    main()
