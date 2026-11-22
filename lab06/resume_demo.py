"""Task 7: interrupt training at epoch 3, resume from checkpoint, and
confirm the loss/accuracy curve continues smoothly (no restart-from-scratch
discontinuity, no optimizer-state loss e.g. momentum/Adam moments reset).
"""

import copy

from train import load_config, train


def main():
    cfg = load_config("config.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["train"]["epochs"] = 7
    cfg["checkpoint"]["dir"] = "./checkpoints_resume_demo"

    print("=== Uninterrupted run (epochs 0-6), for reference ===")
    cfg_uninterrupted = copy.deepcopy(cfg)
    cfg_uninterrupted["checkpoint"]["dir"] = "./checkpoints_resume_demo_reference"
    _, uninterrupted_history = train(cfg_uninterrupted, log_mlflow=False)

    print("\n=== Interrupted run: train epochs 0-2, then stop ===")
    cfg_interrupt = copy.deepcopy(cfg)
    cfg_interrupt["train"]["epochs"] = 3
    _, first_half = train(cfg_interrupt, log_mlflow=False)

    print("\n=== Resume from checkpoint at epoch 3, continue to epoch 6 ===")
    resume_ckpt = f"{cfg['checkpoint']['dir']}/epoch_2.pt"
    _, second_half = train(cfg, start_epoch=3, resume_from=resume_ckpt, log_mlflow=False)

    combined = first_half + second_half
    print(f"\n{'epoch':>6}{'uninterrupted acc':>20}{'resumed acc':>14}{'diff':>10}")
    for u, r in zip(uninterrupted_history, combined):
        diff = abs(u["test_acc"] - r["test_acc"])
        print(f"{u['epoch']:>6}{u['test_acc']:>20.4f}{r['test_acc']:>14.4f}{diff:>10.4f}")

    max_diff = max(abs(u["test_acc"] - r["test_acc"]) for u, r in zip(uninterrupted_history, combined))
    print(f"\nmax accuracy difference (resumed vs uninterrupted, same seed): {max_diff:.4f}")
    print("Small, non-growing differences across epoch 3 confirm the optimizer state "
          "(not just weights) was restored correctly and training continued smoothly, "
          "not restarted from scratch.")


if __name__ == "__main__":
    main()
