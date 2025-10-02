#!/bin/bash

# Load environment variables from .env
export $(cat .env | xargs)

# Activate virtual environment
source /tmp/venv/bin/activate

# Get GPU count
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Found $gpu_count GPU(s)"

# Set directories
CONFIG="axbench/demo/sweep/diffmean_test.yaml"
DUMP_DIR="axbench/concept10_diffmean/prod_2b_l20_v1"

# Copy the pre-generated data
mkdir -p $DUMP_DIR/generate
mkdir -p $DUMP_DIR/inference
cp -r axbench/concept10/prod_2b_l20_v1/generate/* $DUMP_DIR/generate/
cp -r axbench/concept10/prod_2b_l20_v1/inference/latent_eval_data.parquet $DUMP_DIR/inference/

echo "====================================="
echo "Testing DiffMean Baseline - Layer 20"
echo "Config: $CONFIG"
echo "Data dir: $DUMP_DIR"
echo "====================================="

# Step 1: Train DiffMean (compute mean difference)
echo ""
echo "Step 1: Training DiffMean..."
torchrun --nproc_per_node=$gpu_count axbench/scripts/train.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR

# Step 2: Run steering inference
echo ""
echo "Step 2: Running steering inference..."
torchrun --nproc_per_node=$gpu_count axbench/scripts/inference.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode steering

# Step 3: Evaluate steering
echo ""
echo "Step 3: Evaluating steering..."
python axbench/scripts/evaluate.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR \
  --mode steering

echo ""
echo "====================================="
echo "DiffMean benchmark complete!"
echo "Results saved in: $DUMP_DIR"
echo "====================================="

