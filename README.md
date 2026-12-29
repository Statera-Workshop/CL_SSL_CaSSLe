# CL_SSL_CaSSLe

**PAI-SG Phase 11 `CaSSLe` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| CaSSLe | `representation.feature_embedding` | self_supervised (continual) | from_scratch, S budget | pass | 0.736 | 5 / 5 |

## Method

Barlow Twins on a task stream; a predictor distils the frozen previous encoder. Reference: the same stream without distillation; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Fini et al., Self-supervised models are continual learners, CVPR 2022

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: kNN-20 accuracy over all 36 classes.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_cassle` | 0.736 | 0.698 | 0.708 | 68.719 -> 21.588 | pass |
| 778 | `cl_cassle_s778` | 0.734 | 0.656 | 0.666 | 68.262 -> 21.462 | pass |
| 779 | `cl_cassle_s779` | 0.732 | 0.666 | 0.676 | 67.302 -> 20.565 | pass |
| 780 | `cl_cassle_s780` | 0.741 | 0.643 | 0.653 | 68.242 -> 20.817 | pass |
| 781 | `cl_cassle_s781` | 0.753 | 0.666 | 0.676 | 72.249 -> 22.745 | pass |

All 5 finished seeds: mean 0.739, range 0.732 - 0.753 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| scenario | SSL kNN20 |
| ref_sequential | 0.6978 |
| epochs | 15 |
| train_min | 3.3 |
| peak_vram_gb | 1.08 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model cassle --name cl_cassle
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
