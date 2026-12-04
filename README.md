# Steering Diffusion Models Toward a Class: NA-RFM Replication and Class Similarity

DSC 180A, Fall 2026, Section D32 · Anand Baidya, Aathi Muthu, Brian Can · Mentors: Yusu Wang, Qingsong Wang

**Report:** [report.pdf](report.pdf)

This repository:

1. **Replicates** the CIFAR-10 class-steering experiment (Table 2) of *General and Efficient Steering of
   Unconditional Diffusion Models* (Wang, Belkin and Wang, ICML 2026;
   [arXiv 2602.11395](https://arxiv.org/abs/2602.11395)). The paper steers an unconditional diffusion model
   toward a class without gradients, with noise alignment (NA) and Recursive Feature Machine (RFM) directions.
2. **Explores** whether visual similarity between classes in the training data explains which classes are
   steered wrongly, and into which class (report Section 4).
3. **Studies** classifier-free guidance with NVIDIA's EDM models on CIFAR-10 and with a small model on MNIST
   (report Appendices C to E).

## Repository layout

```
├── narfm/
│   ├── narfm_cifar10_starter.ipynb   # replication: steering assets, images, accuracy, FID, time (Section 3)
│   └── similarity_analysis.py        # exploration: class similarity against steering errors (Section 4)
├── cfg_edm/
│   └── cifar10_edm_lab.ipynb         # CFG with EDM on CIFAR-10, and a small training run (Appendices C, E)
├── mnist/
│   ├── guidance_mnist.ipynb          # CFG on MNIST (Appendix D)
│   ├── part2_mnist.ipynb             # the course's MNIST denoiser lab
│   ├── mnist_guidance_lab.py         # helpers written by guidance_mnist.ipynb
│   └── *.pt, mnist_digits.npz        # small pretrained MNIST networks and data used by the notebooks
├── results/similarity/               # outputs of similarity_analysis.py: tables (CSV, LaTeX) and figures
├── requirements.txt
└── report.pdf
```

## Data and models

Nothing has to be downloaded by hand: the code fetches each item and checks it where a checksum is available.

| What | Source | Used by |
|---|---|---|
| CIFAR-10 (50,000 training and 10,000 test images) | Hugging Face [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10) | all CIFAR-10 parts |
| Unconditional CIFAR-10 diffusion model, `openai_cifar10.pt` | Google Drive via `gdown`; MD5 `2754c3e3c778ef6e0ab98e8aacaefaf9` | replication |
| The paper's code | [`isotrivial/na-rfm`](https://github.com/isotrivial/na-rfm) at `8e9619b`, with [Training-Free-Guidance](https://github.com/YWolfeee/Training-Free-Guidance) at `f8d17f3` | replication |
| Evaluator: ConvNeXt-Tiny fine-tuned on CIFAR-10 | Hugging Face `ahsanjavid/convnext-tiny-finetuned-cifar10` | replication, exploration |
| Inception-v3 features | TFG's FID code (replication), NVIDIA's detector (EDM notebook), `pytorch-fid` (exploration) | FID, class similarity |
| EDM networks and FID reference statistics | NVIDIA's EDM release ([NVlabs/edm](https://github.com/NVlabs/edm) at `008a4e5`); SHA-256 checked | CFG study |
| MNIST generator, evaluator and denoiser | included in `mnist/` (the notebooks also download them) | MNIST notebooks |

The replication saves its outputs to Google Drive, so that a Colab session can stop without losing work:

```
MyDrive/dsc180_narfm/
├── assets/cifar10_filters/     # class_k.pt, full_dataset.pt: Gaussian models for noise alignment
├── assets/cifar10_concepts/    # class_k.pt: RFM direction and held-out AUC of each class
├── results/<row>/              # images, evaluator predictions and metrics of each row:
│                               #   unguided, na_only_3, na_only_8, rfm_only, na_rfm
└── similarity/                 # outputs of similarity_analysis.py (copied to results/similarity here)
```

## Software and hardware

Python 3.10 or newer with the packages in [`requirements.txt`](requirements.txt). Everything was run on Google
Colab (Python 3.12), which already has most of them; the notebooks install the rest. On your own machine:

```
pip install -r requirements.txt
```

Or with conda, which also installs Python 3.12: `conda env create -f environment.yml`, then `conda activate dsc180a-diffusion`.

| Part | Hardware | Time |
|---|---|---|
| Replication | GPU; we used an NVIDIA A100 (Colab Pro) | 3 to 4 hours |
| Exploration | GPU for the Inception and evaluator steps; a T4 is enough | 10 to 15 minutes |
| CFG with EDM | GPU (on a laptop, `QUICK` mode shortens every step for testing only) | about 1 hour |
| MNIST | laptop CPU | a few minutes |

## Reproducing the results

### 1. Replication (report Section 3)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Anand-Baidya/180a-proj-diffusion-models/blob/main/narfm/narfm_cifar10_starter.ipynb)

1. Open `narfm/narfm_cifar10_starter.ipynb` in Colab and choose an A100 GPU runtime.
2. Run the cells in order. Section 5 mounts Google Drive and saves everything under `MyDrive/dsc180_narfm`.
   A rerun skips the rows that are already saved.

| Result | Notebook section |
|---|---|
| Gaussian denoisers of all ten classes | 5a |
| RFM directions and held-out AUCs of all ten classes (report Table 2) | 5a |
| Images: unguided, RFM only, NA-RFM (256 per class, seeds 0 to 255, 100 DDIM steps) | 5b |
| Images: noise alignment only, λ = 3 and 8 | 5b |
| Accuracy, FID and seconds per image (report Table 3) | 5c |
| Comparison with the paper's Table 2, image grids, what matches and what does not | 5d |

### 2. Exploration: class similarity and steering errors (report Section 4)

This step reads the images' saved predictions and the Gaussian models from step 1, so it generates no new
images. In a Colab session with a GPU:

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone -q https://github.com/Anand-Baidya/180a-proj-diffusion-models.git
!pip -q install pytorch-fid datasets
!python 180a-proj-diffusion-models/narfm/similarity_analysis.py \
    --root /content/drive/MyDrive/dsc180_narfm --inception --real-control
```

| Flag | Effect |
|---|---|
| `--root` | the Drive folder of step 1 (required) |
| `--inception` | also measures class similarity in Inception-v3 features (GPU) |
| `--real-control` | runs the evaluator on the 10,000 real test images, as a control (GPU) |
| `--out` | output folder; default `<root>/similarity` |
| `--recompute` | ignores distances and confusion matrices saved by an earlier run |

From the repository root, `./run.sh similarity <root>` runs the same command with both GPU flags.

Without the two GPU flags it runs on a CPU in about two minutes. The Mantel permutations use a fixed seed
(`--seed 0`), so the output is the same on every run. It writes:

| File | Report |
|---|---|
| `per_class_table.tex`, `per_class.csv` | Table 4: per-class accuracy, nearest class, most common wrong label |
| `confusion_matrices.pdf`, `confusion_*.csv` | Figure 1: confusion matrices of the steering rows and of the evaluator |
| `class_similarity.pdf`, `class_distances_*.csv` | Figure 2: Fréchet distance between every pair of classes |
| `distance_vs_confusion.pdf`, `pair_level.csv` | Figure 3: distance against confusion for the 45 pairs |
| `summary_table.tex`, `summary.csv` | Table 5: Spearman correlations, Mantel p-values, nearest-class hits |
| `report_numbers.tex` | every number quoted in Section 4, as LaTeX macros |
| `accuracy_vs_nearest*.pdf`, `distance_vs_confusion_pixel.pdf` | Appendix F |

The outputs of our run are in [`results/similarity/`](results/similarity).

### 3. CFG with EDM (report Appendices C and E)

Open `cfg_edm/cifar10_edm_lab.ipynb` on a GPU runtime and run the cells in order. It downloads EDM's code
and networks, checks them, and saves images and measurements under `outputs/`.

### 4. CFG on MNIST (report Appendix D)

Open `mnist/guidance_mnist.ipynb` from the `mnist/` folder and run the cells in order; a laptop CPU is enough.

## Results

256 images per class and 100 sampling steps for every row. FID is computed per class and averaged; the paper
uses 2,048 images per class, so the FID columns cannot be compared directly.

| Setting | Our accuracy (%) | Paper's accuracy (%) | Our FID | Paper's FID | Our seconds per image | Paper's seconds per batch of 16 |
|---|---|---|---|---|---|---|
| Unguided | 10.0 | not reported | 157.9 | not reported | 0.067 | not reported |
| Noise alignment only, λ = 3 | 61.8 | 62.0 | 91.0 | 99.0 | 0.067 | 5.8 |
| Noise alignment only, λ = 8 | 79.7 | 80.0 | 111.0 | 120.0 | 0.066 | 5.8 |
| RFM only | 96.2 | 94.8 | 93.1 | 40.3 | 0.131 | 6.8 |
| NA-RFM | 96.4 | 96.6 | 92.8 | 41.4 | 0.113 | 6.2 |

Under NA-RFM, truck (84.0%) and ship (89.8%) have by far the lowest accuracy, while the paper reports 97.4%
and 96.9% for them. Section 4 of the report and `results/similarity/` show into which classes these images
are steered and how that relates to class similarity in the training data.

## Acknowledgement of AI use

- I used Google Gemini to understand the important points of the EDM paper before I started reading it.
- We used Claude (Anthropic) to help write `narfm/similarity_analysis.py`, this README and drafts of the
  report. We ran the code and checked the results ourselves.
