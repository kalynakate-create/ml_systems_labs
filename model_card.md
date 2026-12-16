# Model Card — MNIST CNN Classifier

## Intended Use
Educational image classification model for the MNIST handwritten digit dataset (0–9).
Built as part of Lab 11 to study robustness, adversarial attacks, and fairness.
**Not intended for production deployment.**

## Training Data
- **Dataset:** MNIST (60,000 train / 10,000 test grayscale 28×28 images)
- **Source:** `torchvision.datasets.MNIST`
- **Preprocessing:** Normalized to [0, 1]

## Architecture
Simple CNN: Conv(1→32, 3) → Conv(32→64, 3) → MaxPool(2) → FC(9216→128) → FC(128→10)

## Metrics
| Metric | Value |
|--------|-------|
| Clean test accuracy | ~99% |
| Accuracy under Gaussian noise σ=0.2 | Degrades significantly |
| Accuracy under FGSM ε=0.1 | Drops sharply without adversarial training |
| Adversarially trained clean accuracy | Slightly lower (~1–2% drop) |
| Adversarially trained robust accuracy (ε=0.05) | Substantially improved |

## Limitations
- Trained only on MNIST — does not generalize to other digit styles, fonts, or real-world handwriting variations.
- Adversarial training with a single ε value does not guarantee robustness against all attack methods or magnitudes.
- No data augmentation beyond adversarial examples was applied.
- Model has not been tested on shifted distributions (e.g., different writing instruments, paper backgrounds).

## Ethical Considerations
- **Bias:** MNIST is relatively balanced across digits but may not represent all handwriting demographics equally. The dataset originates from US Census Bureau employees and high school students.
- **Fairness:** No sensitive demographic attributes are available in MNIST, so group-level fairness was evaluated separately on the Adult dataset (see `lab11_fairness.py`).
- **Misuse potential:** Low — digit classification has limited harm potential, but adversarial attack techniques demonstrated here could be applied to more sensitive systems.
- **Privacy:** MNIST images are anonymized; no personally identifiable information is present.

## Robustness Summary
The model degrades under noise, blur, and brightness corruption. FGSM adversarial training improves robustness at the cost of clean accuracy — a well-documented trade-off in the adversarial ML literature.
