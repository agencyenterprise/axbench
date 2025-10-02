#!/bin/bash

# Load environment variables from .env
export $(cat .env | xargs)

# Activate virtual environment
source /tmp/venv/bin/activate

# Get GPU count
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Found $gpu_count GPU(s)"

# Set directories - using concept10 LAYER 10 data
CONFIG="axbench/demo/sweep/reverse_selfie_l10_nobias.yaml"
DUMP_DIR="axbench/concept10_reverseselfie_l10/prod_2b_l10_v1"

# Copy the pre-generated data
mkdir -p $DUMP_DIR/generate
mkdir -p $DUMP_DIR/inference
cp -r axbench/concept10/prod_2b_l10_v1/generate/* $DUMP_DIR/generate/
cp -r axbench/concept10/prod_2b_l10_v1/inference/latent_eval_data.parquet $DUMP_DIR/inference/

echo "====================================="
echo "Testing Reverse SelfIE - Layer 10 (No Bias)"
echo "Config: $CONFIG"
echo "Data dir: $DUMP_DIR"
echo "====================================="

# Step 1: Train (optimize vectors for concepts)
echo ""
echo "Step 1: Training Reverse SelfIE (optimizing vectors)..."
torchrun --nproc_per_node=$gpu_count axbench/scripts/train.py \
  --config $CONFIG \
  --dump_dir $DUMP_DIR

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
echo "Reverse SelfIE Layer 10 test complete!"
echo "Results saved in: $DUMP_DIR"
echo "====================================="

