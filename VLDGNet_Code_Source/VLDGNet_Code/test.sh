#!/usr/bin/env bash
set -euo pipefail
# Run from the project root. Each command runs independently on the first visible GPU by default.
# Use the supplied checkpoints. The --save_arrays option saves inputs for t-SNE and representative maps.

# 01  Main comparison, eight ablations, classification maps, prediction rules, t-SNE, spatial separation and paired differences
python test.py --data_path ./data --dataset Houston --experiment main --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --save_arrays
python test.py --data_path ./data --dataset Pavia --experiment main --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --save_arrays
python test.py --data_path ./data --dataset HyRANK --experiment main --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --save_arrays

# 02  Learning rate. Reuse the main experiment for 0.001.
python test.py --data_path ./data --dataset Houston --experiment lr_1e-05 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment lr_1e-05 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment lr_1e-05 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment lr_0.0001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment lr_0.0001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment lr_0.0001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment lr_0.01 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment lr_0.01 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment lr_0.01 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment lr_0.1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment lr_0.1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment lr_0.1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 03  Patch size. Reuse the main experiment for 19 x 19.
python test.py --data_path ./data --dataset Houston --experiment p6 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment p6 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment p6 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment p13 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment p13 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment p13 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment p25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment p25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment p25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment p31 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment p31 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment p31 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 04  CLIP text encoders. Reuse the main experiment for RN50.
python test.py --data_path ./data --dataset Houston --experiment vit16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment vit16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment vit16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment vit32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment vit32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment vit32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment vit14 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment vit14 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment vit14 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 05  N-shot classification. Reuse the main experiment for 5-shot results.
python test.py --data_path ./data --dataset Houston --experiment shot1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shot1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shot1 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment shot3 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shot3 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shot3 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment shot10 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shot10 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shot10 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment shot15 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shot15 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shot15 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment shot20 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shot20 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shot20 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 06  Initial inverse temperature and embedding dimension. Reuse the main experiment for 8 and 64, respectively.
python test.py --data_path ./data --dataset Houston --experiment scale2 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment scale2 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment scale2 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment scale4 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment scale4 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment scale4 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment scale16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment scale16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment scale16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment scale32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment scale32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment scale32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment dim16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment dim16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment dim16 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment dim32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment dim32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment dim32 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment dim128 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment dim128 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment dim128 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment dim256 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment dim256 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment dim256 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 07  Eight auxiliary loss combinations. Use ABC from the main experiment for loss111.
python test.py --data_path ./data --dataset Houston --experiment loss000 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss000 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss000 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss001 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss010 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss010 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss010 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss011 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss011 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss011 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss100 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss100 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss100 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss101 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss101 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss101 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment loss110 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment loss110 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment loss110 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 08  Loss weight sensitivity. Reuse the main experiment for 1.0.
python test.py --data_path ./data --dataset Houston --experiment wA_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wA_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wA_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wA_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wA_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wA_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wA_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wA_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wA_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wA_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wA_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wA_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wB_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wB_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wB_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wB_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wB_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wB_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wB_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wB_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wB_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wB_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wB_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wB_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wC_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wC_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wC_0.25 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wC_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wC_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wC_0.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wC_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wC_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wC_1.5 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment wC_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment wC_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment wC_2.0 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 09  Prompt variants and text controls
python test.py --data_path ./data --dataset Houston --experiment names --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment names --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment names --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment coarse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment coarse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment coarse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment fine --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment fine --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment fine --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment missing --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment missing --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment missing --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment shuffled --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment shuffled --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment shuffled --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment template --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment template --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment template --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment unrelated --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment unrelated --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment unrelated --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment zero_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment zero_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment zero_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment no_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment no_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment no_text --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 10  Replace text with visual prototypes. Requires the original RN50.pt checkpoint.
python test.py --data_path ./data --dataset Houston --experiment visual --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment visual --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment visual --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment brightness --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment brightness --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment brightness --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 11  Inner core, outer ring and visual backbone comparisons. Run each configuration three times.
python test.py --data_path ./data --dataset Houston --experiment inner --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment inner --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment inner --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment ring --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment ring --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment ring --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment cnn --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment cnn --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment cnn --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment mobile --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment mobile --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment mobile --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Houston --experiment mamba --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment mamba --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment mamba --seed 100 101 102 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 12  Reverse transfer and MUUFL transfer from one or two source scenes
python test.py --data_path ./data --dataset Houston --experiment reverse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment reverse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment reverse --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset MUUFL --experiment h13 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset MUUFL --experiment h18 --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset MUUFL --experiment joint --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 13  Reviewer response only. Use all remaining labeled source samples to select the best epoch and choose among 12 configurations.
python test.py --data_path ./data --dataset Houston --experiment source --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset Pavia --experiment source --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps
python test.py --data_path ./data --dataset HyRANK --experiment source --seed 100 101 102 103 104 105 106 107 108 109 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps

# 14  Independent timing for ABC alone. Recompute image and text features at every epoch.
python test.py --data_path ./data --dataset Houston --experiment timing --seed 100 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --flops
python test.py --data_path ./data --dataset Pavia --experiment timing --seed 100 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --flops
python test.py --data_path ./data --dataset HyRANK --experiment timing --seed 100 --checkpoints ./checkpoints --results ./results --cls_maps ./cls_maps --flops

# 15  Summarize scores and all eight ablations, generate maps and curves, and plot representative t-SNE embeddings. See README for the optional baseline CSV.
python analysis.py --results ./results --output ./analysis --plots --tsne
# Optional commands for Table 8, paired confidence intervals and radar plots. Supply per-run baseline scores first.
# python analysis.py --results ./results --output ./analysis --baseline-csv ./baseline_runs.csv
# python radar.py --results ./results --baseline-csv ./baseline_runs.csv --output ./analysis/radar
