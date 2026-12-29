# VLDG-Net

<div align="center">

<h2>Lightweight Vision-Language Hybrid Domain Generalization Network for Few-shot Cross-scene Hyperspectral Image Classification</h2>

Heng Wang, Zhe Shan, Hao Yang, Lei Zhou, Songtao Ye, and Cheng Yan

[Requirements](#requirements) · [Datasets](#datasets) · [Train](#train) · [Test](#test) · [Outputs](#outputs) · [Reproduce the experiments](#reproduce-the-experiments)

</div>

VLDG-Net classifies hyperspectral images across scenes using labeled source patches and class descriptions. The full model (`ABC`) combines three modules.

| ID | Module | Role |
|---|---|---|
| A | Class-Relation Adaptation Module (CRAM) | Uses visual class relations to combine coarse and fine text descriptions. |
| B | Masked Spectral Recovery Module (MSRM) | Recovers features from masked spectra using same-class core embeddings as references. |
| C | Outer-Ring Consistency Module (ORCM) | Encourages consistent predictions when the surrounding context changes. |

**First run** — Install the dependencies, prepare the four [Houston files](#datasets), then run the first [training command](#train) and the first [test command](#test). The source ZIP includes the frozen text embeddings needed for these examples. Supply the MAT files separately.

## Requirements

| Component | Tested configuration |
|---|---|
| Python | 3.10 |
| PyTorch | 2.7.1+cu128 |
| CUDA runtime | 12.8 |
| GPU | NVIDIA GeForce RTX 5090 |

### Quick start

Open a terminal in the directory containing `train.py` and `test.py`. Run all commands from this directory.

```bash
conda create -n vldgnet python=3.10 -y
conda activate vldgnet
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Check the model on synthetic input and inspect the command-line options. These checks work without datasets or pretrained weights.

```bash
python model.py
python train.py --help
python test.py --help
```

Training and testing use the first visible GPU when CUDA is available. To select a different GPU, add `--device cuda:1` to the relevant command.

## Datasets

Use the cross-scene splits with matched spectral bands and class IDs. The [Data-CSHSI repository](https://github.com/YuxiangZhang-BIT/Data-CSHSI) provides the Houston and Pavia data used by LDGnet. For HyRANK, use the 12-class Dioni and Loukia pair with the `_gt_out68.mat` masks.

Set `--data_path` to the **parent directory** of `Houston/`, `Pavia/` and `HyRANK/`. For example, `--data_path ./data --dataset Houston` loads the following four files under `./data/Houston/`. The three main experiments can be run independently.

```text
data/
├── Houston/
│   ├── Houston13.mat
│   ├── Houston13_7gt.mat
│   ├── Houston18.mat
│   └── Houston18_7gt.mat
├── Pavia/
│   ├── paviaU.mat
│   ├── paviaU_7gt.mat
│   ├── paviaC.mat
│   └── paviaC_7gt.mat
└── HyRANK/
    ├── Dioni.mat
    ├── Dioni_gt_out68.mat
    ├── Loukia.mat
    └── Loukia_gt_out68.mat
```

| `--dataset` | Source → target | Bands | Classes | Training centers | Validation centers |
|---|---|---:|---:|---:|---:|
| `Houston` | Houston 2013 → Houston 2018 | 48 | 7 | 35 | 140 |
| `Pavia` | Pavia University → Pavia Center | 102 | 7 | 35 | 140 |
| `HyRANK` | Dioni → Loukia | 176 | 12 | 60 | 240 |

### How the MAT files are loaded

[`dataset.py`](./dataset.py) defines the file names in `NAMES` and the label suffixes in `map_name()`. The loader checks `<data_path>/<dataset>/`, `<data_path>/raw/<dataset>/`, then `<data_path>/`. File names are case-sensitive.

| Reader | MAT key | Expected array |
|---|---|---|
| `read_cube()` | `ori_data` | Houston uses `D × H × W`. The reader transposes it to `H × W × D`. Pavia and HyRANK already use `H × W × D`. |
| `read_labels()` | `map` | `H × W` integer labels. Background is `0` and classes are numbered `1` through `K`. |

The `mat()` function uses `scipy.io.loadmat` for standard MAT files and `h5py` for HDF5 files. [`dataloader.py`](./dataloader.py) calls these readers through `load_data()` for training and validation and `load_test()` for testing. Keep both scenes available during testing to reconstruct the split and source references.

To check all four Houston files before training, run the following command.

```bash
python -c "from dataset import read_cube, read_labels; print([(read_cube('Houston', t, './data').shape, read_labels('Houston', t, './data').shape) for t in (False, True)])"
```

The source and target shapes should appear in this order.

```text
[((954, 210, 48), (954, 210)), ((954, 210, 48), (954, 210))]
```

### Preprocessing and text inputs

The loader samples labeled centers, reflect-pads each scene and extracts `19 × 19` patches. The `9 × 9` core and the 280 outer-ring positions use all bands. Each patch produces a `113 × D` measurement matrix. No preprocessing script is needed.

Class descriptions are stored in `dataset.py` under `_TEXT`. The default `--text_mode frozen` loads `checkpoints/text_tower.pt`. This file contains precomputed CLIP text embeddings. It is included in the source ZIP along with the code. The source ZIP excludes raw datasets, trained classification checkpoints and full CLIP models.

## Train

Each command trains one scene pair with seed 100. Choose the dataset you prepared. The commands use the same main-experiment settings as [`train.sh`](./train.sh).

```bash
# Houston 2013 -> Houston 2018
python train.py --data_path ./data --dataset Houston --source_name Houston13 --target_name Houston18 --bands 48 --experiment main --model all --source_per_class 5 --batch_size 35 --protocol target --target_per_class 20 --lr 0.001 --patch_size 19 --encoder RN50 --num_epoch 200 --val_interval 10 --seed 100 --checkpoints ./checkpoints/retrained

# Pavia University -> Pavia Center
python train.py --data_path ./data --dataset Pavia --source_name paviaU --target_name paviaC --bands 102 --experiment main --model all --source_per_class 5 --batch_size 35 --protocol target --target_per_class 20 --lr 0.001 --patch_size 19 --encoder RN50 --num_epoch 200 --val_interval 10 --seed 100 --checkpoints ./checkpoints/retrained

# Dioni -> Loukia
python train.py --data_path ./data --dataset HyRANK --source_name Dioni --target_name Loukia --bands 176 --experiment main --model all --source_per_class 5 --batch_size 60 --protocol target --target_per_class 20 --lr 0.001 --patch_size 19 --encoder RN50 --num_epoch 200 --val_interval 10 --seed 100 --checkpoints ./checkpoints/retrained
```

- **Model selection.** Five labeled source pixels per class are used for gradient updates. Every 10 epochs, the model is evaluated on 20 labeled target pixels per class. The earliest epoch with the highest validation AA is retained.
- **Full model and ablations.** `--model all` trains `Base`, `A`, `B`, `C`, `AB`, `AC`, `BC` and `ABC` on the same split. Each configuration has its own parameters and selected epoch. The paper reports `ABC` for the main comparison. For an isolated run, use `--model ABC` and a separate checkpoint directory. The batched and single-model computations can differ slightly.
- **Checkpoint location.** Training writes `<checkpoints>/<experiment>/<dataset>/<seed>.pt`. To rerun an existing seed, choose another `--checkpoints` directory or explicitly pass `--overwrite`.

## Test

### Test a newly trained model

Run the command that matches the training example above. The `--weights` argument points to one checkpoint. The file supplies the scene, seed, model configuration and selected epochs.

```bash
# Houston 2018
python test.py --data_path ./data --weights ./checkpoints/retrained/main/Houston/100.pt --results ./results_retrained --cls_maps ./cls_maps/retrained --save_arrays

# Pavia Center
python test.py --data_path ./data --weights ./checkpoints/retrained/main/Pavia/100.pt --results ./results_retrained --cls_maps ./cls_maps/retrained --save_arrays

# Loukia
python test.py --data_path ./data --weights ./checkpoints/retrained/main/HyRANK/100.pt --results ./results_retrained --cls_maps ./cls_maps/retrained --save_arrays
```

### Test an existing paper checkpoint

If the selected paper weights are available under `./checkpoints/main/`, use the following command to evaluate Houston without retraining. The source ZIP alone requires the [training step](#train) first.

```bash
python test.py --data_path ./data --dataset Houston --experiment main --seed 100 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --save_arrays
```

## Outputs

The following lines come from evaluating the full model with the selected paper checkpoints for seed 100. Each line represents one run. The main comparison averages ten seeds.

```text
Houston ABC seed=100 epoch=60 OA=66.988722 AA=78.203502 Kappa100=53.880866
Pavia ABC seed=100 epoch=20 OA=68.728243 AA=74.113320 Kappa100=62.843318
HyRANK ABC seed=100 epoch=130 OA=57.817195 AA=66.257250 Kappa100=50.734091
```

The single-seed Houston training and test examples produce the following files.

| Output | Path |
|---|---|
| Selected weights and configuration | `./checkpoints/retrained/main/Houston/100.pt` |
| OA, AA, κ × 100, class recalls and selected epochs | `./results_retrained/main/Houston/100/metrics.json` |
| Full-model classification map | `./cls_maps/retrained/main/Houston/100/ABC.png` |
| Full-model predictions, coordinates and analysis inputs with `--save_arrays` | `./results_retrained/main/Houston/100/ABC.npz` |

In `metrics.json`, select **`Condition = ABC`** and **`Scope = whole`** for the main result. `OA` is overall accuracy, `AA` is the arithmetic mean of per-class recalls, and `Kappa100` is Cohen’s κ multiplied by 100.

| Scope | Evaluated target pixels |
|---|---|
| `whole` | All labeled centers, including the target validation centers |
| `excluded` | All labeled centers except those used for validation |
| `spatial` | Centers whose patches do not overlap any validation patch, reported for `ABC` |

## Main hyperparameters

| Argument | Main setting |
|---|---|
| `--source_per_class` | 5 labeled source centers per class |
| `--protocol target --target_per_class 20` | 20 labeled target centers per class for validation |
| `--batch_size` | 35 for Houston and Pavia, 60 for HyRANK. Use `0` to compute `classes × shots` automatically. |
| `--bands` | 48, 102 or 176. Use `0` to infer the expected value from the dataset. |
| `--patch_size` | 19 |
| `--encoder` | RN50 text encoder |
| `--lr`, `--weight_decay` | AdamW with a cosine learning rate schedule, initial rate `0.001` and weight decay `1e-6` |
| `--num_epoch`, `--val_interval` | 200 epochs, validation every 10 epochs |
| `--width`, `--init_scale` | Embedding dimension 64, initial inverse temperature 8 |
| `--lambda_a`, `--lambda_b`, `--lambda_c` | 1.0 each |
| `--seed` | 100–109 for the main comparison |

## Reproduce the experiments

### Ten runs on one dataset

To reproduce the ten-run Houston comparison, train and test all ten seeds, then summarize the results. Start with an empty output directory. If seed 100 is already saved there, remove `100` from the **training** seed list and keep it in the **test** list.

```bash
python train.py --data_path ./data --dataset Houston --source_name Houston13 --target_name Houston18 --bands 48 --experiment main --model all --source_per_class 5 --batch_size 35 --protocol target --target_per_class 20 --lr 0.001 --patch_size 19 --encoder RN50 --num_epoch 200 --val_interval 10 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints/retrained
python test.py --data_path ./data --dataset Houston --experiment main --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints/retrained --results ./results_retrained --cls_maps ./cls_maps/retrained --save_arrays
python analysis.py --results ./results_retrained --output ./analysis_retrained
```

The multi-seed test reports means and sample standard deviations. The analysis command writes `runs.csv`, `summary.csv` and `classes.csv` to `./analysis_retrained/`. Section 01 in [`run.sh`](./run.sh) contains the corresponding Pavia and HyRANK commands.

### Experiment scripts

Each shell script lists complete Python commands. Copy individual lines for specific experiments. Running a whole script executes all of its sections, including the supplementary experiments.

| Script | Purpose | Checkpoint directory |
|---|---|---|
| [`train.sh`](./train.sh) | Train the main and supplementary configurations | Writes `./checkpoints/retrained/` |
| [`test.sh`](./test.sh) | Evaluate the full set of existing paper weights and generate results | Reads `./checkpoints/` |
| [`run.sh`](./run.sh) | Train, test the newly saved weights and summarize the results | Writes and reads `./checkpoints/retrained/` |

| Section | Experiment |
|---|---|
| 01 | Main comparison, eight module combinations, classification maps and prediction rules |
| 02–04 | Learning rate, patch size and CLIP text encoder |
| 05–06 | Number of source samples, initial inverse temperature and embedding dimension |
| 07–08 | Eight auxiliary-loss combinations with the ABC architecture fixed, and loss-weight sensitivity |
| 09–10 | Prompt variants, removal of text and visual prototype controls |
| 11 | Inner core, outer ring and alternative visual backbones |
| 12 | Reverse transfers and single-source or multi-source transfer to MUUFL |
| 13 | Source-only validation and hyperparameter selection |
| 14 | Independent runtime, parameter counts and FLOPs |
| 15 | Tables, representative maps, sensitivity plots and t-SNE |

Section 13 uses `--protocol source --search`. For each seed, it trains with five source centers per class and uses the remaining labeled source centers to choose an epoch and one of 12 configurations. It evaluates the selected model on the target scene afterward.

### Additional files for supplementary experiments

- **Text encoding.** To apply changes to the prompts in `dataset.py`, add `--text_mode encode --clip_dir ./checkpoints/clip` to the training command. Place the [OpenAI CLIP](https://github.com/openai/CLIP) vocabulary `bpe_simple_vocab_16e6.txt.gz` and the selected model file (`RN50.pt`, `ViT-B-16.pt`, `ViT-B-32.pt` or `ViT-L-14.pt`) in that directory. The visual prototype experiments also require `RN50.pt`.
- **Mamba control.** The alternative Mamba backbone requires a CUDA build of `mamba-ssm` compatible with PyTorch. The tested version was 2.3.1.
- **MUUFL transfer.** Add `./data/MUUFL/HSI_data.mat` with key `HSI_data` and `./data/MUUFL/All_Label.mat` with key `All_Label`. The loader aligns 64 bands to 48 and retains five shared classes.
- **Efficiency measurements.** Section 14 requires CUDA, `RN50.pt` and the CLIP vocabulary. It recomputes image and text features each epoch. Training includes validation and checkpoint writes. Testing includes patch extraction, feature computation, classification and prediction transfer. Disk reads, initialization, weight restoration and metric computation are outside the timed intervals. The separate FLOP count uses two operations per multiply–accumulate.

### Figures and baseline comparisons

After generating the required test outputs with `--save_arrays`, run the following command for the sensitivity plots, representative maps and t-SNE. The original projection environment is specified in [`requirements-analysis.txt`](./requirements-analysis.txt) for use in a separate environment.

```bash
python analysis.py --results ./results_retrained --output ./analysis_retrained --plots --tsne
```

The paired comparison table and radar plots require per-run scores from the ten comparison methods. Provide `baseline_runs.csv` with `Scene`, `Method`, `Seed`, `Scope`, `Pixels`, `Class_1` through `Class_K`, `OA`, `AA` and `Kappa100`. Use `whole` for the scope and unrounded values on the percentage scale.

```bash
python analysis.py --results ./results_retrained --output ./analysis_retrained --baseline-csv ./baseline_runs.csv
python radar.py --results ./results_retrained --baseline-csv ./baseline_runs.csv --output ./analysis_retrained/radar
```

## Project structure

```text
VLDGNet_Code/
├── dataset.py                 MAT readers, splits, class descriptions and patch measurements
├── dataloader.py              Training, validation and test inputs
├── model.py                   VLDG-Net, ablations and checkpoint restoration
├── language.py                CLIP prompts and frozen text embeddings
├── augment.py                 Spectral perturbations, masking and ring donor selection
├── train.py                   Training arguments, validation and checkpoint selection
├── test.py                    Checkpoint evaluation, metrics and classification maps
├── timing.py                  Online timing and FLOP counting
├── analysis.py                Statistics, representative runs, sensitivity plots and t-SNE
├── radar.py                   Cross-method radar plots
├── train.sh                   Training commands
├── test.sh                    Evaluation commands for existing paper checkpoints
├── run.sh                     Training, evaluation and analysis commands
├── requirements.txt           Training and evaluation dependencies
├── requirements-analysis.txt  Separate figure reproduction environment
├── checkpoints/
│   └── text_tower.pt          Frozen class text embeddings
└── cls_maps/                  Classification map output
```

### Load the full model in Python

After the Houston training example, the following code loads only the ABC model. `forward()` accepts a batch of `113 × D` measurements. This example uses synthetic measurements to check the output shapes.

```python
import torch
from model import restore_model

model = restore_model("checkpoints/retrained/main/Houston/100.pt", arm="ABC", device="cpu")
model.eval()
measurements = torch.rand(8, 113, 48) + 0.1
with torch.no_grad():
    logits, features = model(measurements, return_features=True)
print(logits.shape, features.shape)
```

The expected shapes are `torch.Size([8, 7])` for the class scores and `torch.Size([8, 64])` for the embeddings.
