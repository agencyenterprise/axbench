#!/bin/bash

# Load environment variables from .env
export $(cat .env | xargs)

# Activate virtual environment
source /tmp/venv/bin/activate

# Get GPU count
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Found $gpu_count GPU(s)"

# Set directories - using existing concept10 data
CONFIG="axbench/demo/sweep/prompt_only.yaml"
DUMP_DIR="axbench/concept10/prod_2b_l20_v1"

echo "====================================="
echo "Running PromptSteering Benchmark"
echo "Config: $CONFIG"
echo "Data dir: $DUMP_DIR"
echo "====================================="

# Step 1: Skip training (PromptSteering doesn't need it)
echo ""
echo "Step 1: Skipping training (PromptSteering is a zero-shot baseline)"

# Step 2: Run latent inference (concept detection)
echo ""
echo "Step 2: Running latent inference (concept detection)..."
torchrun --nproc_per_node=$gpu_count axbench/scripts/inference.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode latent

# Step 3: Run steering inference
echo ""
echo "Step 3: Running steering inference..."
torchrun --nproc_per_node=$gpu_count axbench/scripts/inference.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode steering

# Step 4: Evaluate latent (concept detection)
echo ""
echo "Step 4: Evaluating concept detection..."
python axbench/scripts/evaluate.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode latent

# Step 5: Evaluate steering
echo ""
echo "Step 5: Evaluating steering..."
python axbench/scripts/evaluate.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode steering

echo ""
echo "====================================="
echo "Benchmark complete!"
echo "Results saved in: $DUMP_DIR"
echo "====================================="

