# ZoomNeXt: Jittor Implementation

## Jittor Migration Note

This project is an implementation of ZoomNeXt migrated from PyTorch to the Jittor deep learning framework. The migration focuses on leveraging Jittor's unique features, such as the Just-In-Time (JIT) compiler and dynamic memory allocation, while ensuring strict functional equivalence with the original PyTorch version. Key migration efforts include adapting the multi-scale interpolation logic to maintain loss alignment, utilizing `stop_grad()` to cleanly detach the dynamic Uncertainty Awareness Loss (UAL) weight $\lambda$ from the computation graph, and seamlessly unifying the image and video feature pipelines through conditional temporal routing.

Original project link:

[ZoomNeXt: A Unified Collaborative Pyramid Network for Camouflaged Object Detection](https://github.com/lartpang/ZoomNeXt) (TPAMI 2024)

## Comparison

### Result

The following shows the qualitative prediction results and the difference heatmap between the PyTorch baseline and our Jittor implementation. The extremely low Mean Diff (0.004) confirms the strict forward and backward mathematical alignment. 

*(Note: The visual results are based on a 1-epoch early-training validation on a mini-subset to verify the gradient consistency).*

#### PyTorch vs. Jittor (Diff Heatmap)

![Qualitative Alignment](./assets/qualitative_comparison.png)

### Process

The training curves (Total Loss and Learning Rate) demonstrate the perfect convergence alignment between Jittor and PyTorch. Quantitative metrics (S-measure, F-measure, MAE) on the COD10K dataset also exhibit parallel performance trends under identical experimental configurations.

#### Training Logs (Loss, LR, Memory, Time)

![Training Process](./assets/training_curves.png)

#### Quantitative Alignment (COD10K)

![Quantitative Alignment](./assets/quantitative_metrics.png)

## Environments

```text
python 3.8+
cuda 11.x
jittor
```

## Install

```text
conda create -n ZoomNeXt_Jittor python=3.8
conda activate ZoomNeXt_Jittor

# Install Jittor first
python -m pip install jittor

# Then install other dependencies
pip install -r requirements.txt
```

## Dataset

We use the joint dataset of COD10K and CAMO to train the static camouflaged object detection network.

You can prepare the dataset according to the following structure:

```text
/hy-tmp/TrainDataset/
    ├── Imgs/ (Combined COD10K + CAMO images, .jpg)
    └── GT/   (Combined COD10K + CAMO masks, .png)
```
The test datasets (COD10K, NC4K, CHAMELEON, CAMO) should be placed in your test directory.

## Train

You can start training by running the script below. Ensure your dataset path is correctly configured inside `train_jittor.py`. TensorBoard logs will be automatically generated in `./outputs/tb_logs/jittor_run`.

```text
python train_jittor.py
```

(Note: At the beginning of the very first epoch, Jittor will perform high-intensity JIT compilation for multi-scale dynamic shapes, which might log algorithm cache is full. Please wait patiently for a few minutes).

## Inference

To evaluate the model and calculate metrics (S-measure, F-measure, MAE) on the test datasets:

```text
python eval.py
```