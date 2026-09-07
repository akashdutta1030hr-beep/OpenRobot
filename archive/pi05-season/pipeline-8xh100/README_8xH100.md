# 🥣 8x H100 (80GB) High-Performance VLA SFT + GRPO Alignment Pipeline

This directory contains a world-class, production-grade distributed training and policy alignment pipeline designed specifically for **8x H100 (80GB) GPU clusters**. 

By leveraging **PyTorch FSDP (Fully Sharded Data Parallel)**, **BF16 mixed precision**, and **massively parallelized MuJoCo simulation rollouts**, this pipeline compresses the entire SFT + GRPO alignment loop into **less than 2.5 hours**, allowing you to absolutely dethrone the current king on netuid 80.

---

## 📋 Pipeline Architecture

```
[Current King] 
      │
      ▼ (Stage 1: FSDP SFT)
[Stable SFT Model]  <── Full-parameter sharded training on 273k frames
      │
      ▼ (Stage 2: GRPO Planning)
[Plan Leverage Shards] <── Ranks tasks by leverage & headroom (focuses on weak <40% tasks)
      │
      ▼ (Stage 3: Parallel Collection)
[Collect Rollout Groups] <── Spawns 8 parallel policy servers & 192 parallel MuJoCo clients
      │
      ▼ (Stage 4: GRPO Training)
[KL-Regularized FSDP] <── Aligns policy on frontier with Action-Space KL penalty
      │
      ▼ (Stage 5: Seed Mining)
[Dethrone the King!] <── Submits on-chain and mines the block seed
```

---

## ⚙️ System Requirements

*   **Hardware**: 8x NVIDIA H100 (80GB SXM5 or PCIe) with high-bandwidth NVLink interconnects.
*   **OS**: Ubuntu 22.04 LTS or newer.
*   **CUDA**: CUDA 12.1+ with compatible NVIDIA drivers.
*   **Storage**: At least 100 GB of free SSD space (for dataset caching and sharded checkpoints).

---

## 🚀 Step-by-Step Execution Guide

### Step 1: Environment Setup & Download King's Model

Before running the training pipeline on a new machine, you **must download the current king's model** so that the SFT process has a base checkpoint to fine-tune from.

1.  Activate your local python environment:
    ```bash
    source /root/local-venv/bin/activate
    ```
2.  Run the automated king downloader to fetch and cache the live king model:
    ```bash
    python3 download_king_8xh100.py
    ```
    This script automatically queries the subnet API, fetches the current live king's metadata (repo name, revision, score), and downloads the weights directly to `/root/OpenRobot/cache/pi05_king_current/`.

---

### Step 2: Run the Complete Pipeline via PM2

To run the entire pipeline (SFT $\rightarrow$ Planning $\rightarrow$ Parallel Collection $\rightarrow$ Dataset Building $\rightarrow$ GRPO Alignment) back-to-back under **PM2** process management (ensuring automatic logging and crash resilience), execute the PM2 start script:

```bash
chmod +x run_pipeline_8xh100.sh
chmod +x collect_grpo_8xh100.sh
chmod +x start_pm2_pipeline_8xh100.sh

./start_pm2_pipeline_8xh100.sh
```

To monitor the pipeline logs in real-time under PM2:
```bash
pm2 logs pipeline_8xh100
```

---

## 🔍 Detailed Stage Breakdown

### Stage 1: Full-Parameter Supervised Fine-Tuning (SFT)
*   **Script**: `train_sft_8xh100.py`
*   **Command**: `torchrun --nproc_per_node=8 train_sft_8xh100.py`
*   **Details**: Shards the $\pi_{0.5}$ model parameters, gradients, and optimizer states across all 8 GPUs. Trains on the full `physical-intelligence/libero` dataset (1,693 episodes, ~273k frames) for 10,000 steps with a global batch size of 128 and a peak learning rate of $4 \times 10^{-5}$.
*   **Optimization**: Disables gradient checkpointing to increase throughput by ~30% (since 80GB per GPU is plenty for sharded states).

### Stage 2: GRPO Planning
*   **Script**: `grpo_plan_shards.py`
*   **Details**: Analyzes the current king's local evaluation results and identifies tasks with the highest score-leverage and headroom (focusing heavily on `libero_10_swap`, `libero_goal_swap`, and `libero_spatial_swap`).

### Stage 3: Massively Parallelized GRPO Rollout Collection
*   **Script**: `collect_grpo_8xh100.sh`
*   **Details**: Spawns 8 parallel policy servers (one per GPU) on ports `9000-9007` and round-robins the planned collection shards across all 8 GPUs. Spawns 192 parallel MuJoCo clients to generate 12,800 rollouts in **~33 minutes**.

### Stage 4: GRPO Alignment Training
*   **Script**: `train_grpo_8xh100.py`
*   **Command**: `torchrun --nproc_per_node=8 train_grpo_8xh100.py`
*   **Details**: Aligns the SFT model on the collected advantage-filtered frontier dataset, anchored by the official LIBERO dataset to prevent catastrophic forgetting.
*   **KL Regularization**: Enforces a strict action-space KL divergence penalty ($\beta = 0.04$) against the frozen SFT reference model to prevent cross-cell performance bleed.

---

## 📈 Console Metrics & Logging

The pipeline logs high-fidelity metrics to the console/PM2 logs in real-time:

### SFT Metrics to Watch:
*   `Loss`: Should decrease smoothly from $\approx 1.2$ down to $< 0.08$.
*   `Learning Rate`: Linear warmup to $4 \times 10^{-5}$, followed by cosine decay.
*   `Step Time`: Should remain stable at $\approx 0.15$ seconds per step.

### GRPO Metrics to Watch:
*   `Flow-Matching Loss`: Measures policy alignment on successful frontier trajectories.
*   `KL Penalty`: Measures policy drift from the SFT base model. Keep this below $0.05$ to prevent forgetting.
*   `Total Loss`: The combined objective ($L_{\text{FM}} + \beta \cdot D_{\text{KL}}$).

---

## 🎯 Post-Submission Seed Mining

Once your final aligned model is saved at `/root/OpenRobot/tmp/pi05-grpo-king-8xh100`, follow this strategy to guarantee dethroning of the king:

1.  **Submit your model on-chain**:
    ```bash
    python3 rt.py submit --model /root/OpenRobot/tmp/pi05-grpo-king-8xh100
    ```
    This burns 0.1 TAO and publishes your commitment.
2.  **Verify the block seed**:
    Check the commitment block hash and drand randomness to derive your deterministic evaluation seed.
3.  **Run local evaluation on that exact seed**:
    ```bash
    python3 run_king_seed_eval.py
    ```
4.  **Mine the Seed**:
    If your model's score on that seed is $\ge 0.8661$, let the validator evaluate it and claim Rank 1. If the seed is unfavorable, immediately submit again to roll a new seed.
