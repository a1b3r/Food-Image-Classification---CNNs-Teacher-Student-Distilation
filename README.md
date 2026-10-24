# Food Image Classification with Knowledge Distillation

A compact CNN (**442K parameters**) for real-time classification of food images into 7 categories, trained by **teacher–student knowledge distillation** from a fine-tuned **ResNet-50** (23.5M parameters). The deployment constraint was a model with **fewer than 500,000 parameters** that runs fast enough for a production-line camera. With only 399 labeled images, distillation also let the student learn from 798 *unlabeled* images through the teacher's soft labels.

**Result:** validation accuracy rose from **0.35** for the baseline student trained from scratch to **0.68** for the distilled student, about 1/50 the size of the teacher. The model placed **2nd on the class leaderboard** in my master's program.

---

## How it works

```mermaid
flowchart LR
    L[399 labeled images] --> T[ResNet-50 teacher<br/>ImageNet-pretrained, fine-tuned]
    T -->|soft labels / logits| U[798 unlabeled images]
    L -->|cross-entropy| S[Student CNN<br/>442K params]
    U -->|KL divergence at temperature T| S
    S --> M[model.pt<br/>TorchScript, preprocessing built in]
```

1. **Teacher** ([`train_teacher.py`](train_teacher.py)): ResNet-50 pretrained on ImageNet, with a new 7-class head, fine-tuned on the labeled images. It then produces pre-softmax logits for every unlabeled image, which are cached to disk.
2. **Student** ([`train_baby.py`](train_baby.py)): a VGG-style CNN wrapped in a `Preprocess` module. The module resizes the 256×256 input to 128×128 and applies ImageNet normalization, so the saved model takes raw `[0, 1]` images.
3. **Distillation** ([`distill.py`](distill.py)): the student trains on both losses at once:

   `loss = α · T² · KL(softmax(z_teacher/T) ‖ softmax(z_student/T)) + (1 − α) · CE(z_student, y)`

   The KL term uses the unlabeled images and the cross-entropy term uses the labeled ones. The best-on-validation checkpoint is exported with TorchScript.

### Student architecture (442,567 parameters)

| Block | Layers |
|---|---|
| 1 | Conv 3→64 + BN + ReLU, Conv 64→64 + BN + ReLU, MaxPool |
| 2 | Conv 64→128 + BN + ReLU, MaxPool |
| 3 | Conv 128→256 + BN + ReLU, global average pool |
| Head | Dropout 0.3 → Linear 256→128 + ReLU → Dropout 0.3 → Linear 128→7 |

---

## Results

All runs use the same 80/20 split (seed 0) of the 399 labeled images: 320 train and 79 validation. The full log of 21 runs is in [`results/runs_log.csv`](results/runs_log.csv).

**How the student improved**

| Change | Val. accuracy |
|---|:-:|
| Starter CNN `[32, 64, 128]`, trained from scratch | 0.354 |
| Wider channels + StepLR → **cosine annealing** LR schedule | 0.468 |
| **Distillation** from EfficientNet-B0 teacher (small student, 64 px input) | 0.506 |
| ResNet-50 teacher + deeper student `[64, 64, 128, 256]` | 0.620 |
| Temperature / α sweep → **T = 2, α = 0.6** | 0.646 |
| **128 px input, weight decay 1e-4, 80 epochs** | **0.684** |

**Temperature sweep** (ResNet-50 teacher, α = 0.6):

| T | 1 | 2 | 3* | 4† | 6 | 8 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Val. accuracy | 0.633 | **0.646** | 0.620 | 0.620 | 0.582 | 0.582 |

<sub>* run with α = 0.5. † run with α = 0.7 and 50 epochs (the other runs used 70).</sub>

**What I learned**
- **Distillation matters more than capacity.** A deeper student did not help when trained from scratch (0.47 → 0.44–0.46), but with the teacher's soft labels it improved a lot (0.53 → 0.62).
- **Moderate temperature works best.** At T = 1 the soft labels are almost one-hot. At T ≥ 6 they become too flat and the teacher's signal is washed out. T = 2 keeps the inter-class similarity information while staying confident.
- **Teacher accuracy is not the whole story.** EfficientNet-B0 had slightly higher validation accuracy than ResNet-50 (0.81 vs. 0.80), yet the strongest distillation runs all came after the switch to ResNet-50. The student architecture changed at the same time, though.
- **The LR schedule matters on tiny datasets.** StepLR with γ = 0.1 collapsed the learning rate too early, and cosine annealing gave the largest supervised-only gain.

---

## Getting started

```bash
pip install -r requirements.txt
```

The images were provided by the course and are **not included**. Place them as:

```
data/
├── train/        # 399 labeled 256×256 JPEGs + labels.csv (filename,label)
└── unlabeled/    # 798 unlabeled JPEGs
```

Then run:

```bash
python train_teacher.py   # fine-tune ResNet-50, cache teacher_soft_labels.npy
python distill.py         # distill into the student -> model.pt
python train_baby.py      # optional: supervised-only baseline
```

Each run appends its configuration and validation accuracy to `results/runs_log.csv`. The exported `model.pt` is self-contained TorchScript:

```python
import torch
model = torch.jit.load("model.pt").eval()
logits = model(torch.rand(1, 3, 256, 256))  # (1, 7)
```

## Limitations

- **The validation set is small** (79 images), so one image changes accuracy by about 1.3 points, and several sweep differences come down to 2–3 images. The checkpoint is also chosen on this same set, so the reported accuracy is optimistic.
- **The result depends on the teacher run.** Re-running distillation with the original teacher's cached soft labels gives 0.671 (53/79 images, one image off; GPU kernels are not bit-exact). Re-training the teacher from scratch as well gave 0.633, so variation between teacher fine-tuning runs carries through to the student.
- **No data augmentation** was used for either the teacher or the student, which is the most obvious next improvement.

## Tech stack

Python · PyTorch · torchvision (ResNet-50, EfficientNet-B0) · TorchScript · NumPy · pandas

---

*Built for the Machine Learning II course in my master's program at the University of Chicago. The starter scripts were provided by the course and extended with my own architecture, training schedule and distillation experiments.*
