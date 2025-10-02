#!/usr/bin/env python3
"""Create a random 20-concept subset from concept500 for faster testing"""

import json
import random
import pandas as pd
import shutil
from pathlib import Path

# Set seed for reproducibility
random.seed(42)

# Source and destination
src_dir = Path("axbench/concept500/prod_2b_l20_v1")
dst_dir = Path("axbench/concept20_subset/prod_2b_l20_v1")

# Create directories
(dst_dir / "generate").mkdir(parents=True, exist_ok=True)
(dst_dir / "inference").mkdir(parents=True, exist_ok=True)

# Load full metadata
with open(src_dir / "generate" / "metadata.jsonl", 'r') as f:
    all_metadata = [json.loads(line) for line in f]

print(f"Total concepts in concept500: {len(all_metadata)}")

# Randomly sample 20 concept IDs
sampled_ids = sorted(random.sample(range(len(all_metadata)), 20))
print(f"\nRandomly sampled 20 concept IDs: {sampled_ids}")

# Create filtered metadata
filtered_metadata = [all_metadata[i] for i in sampled_ids]

# Remap concept IDs to 0-19
for new_id, metadata in enumerate(filtered_metadata):
    metadata['concept_id'] = new_id

# Save filtered metadata
with open(dst_dir / "generate" / "metadata.jsonl", 'w') as f:
    for item in filtered_metadata:
        f.write(json.dumps(item) + '\n')

print(f"\n✓ Saved metadata with {len(filtered_metadata)} concepts")

# Filter training data
train_df = pd.read_parquet(src_dir / "generate" / "train_data.parquet")
print(f"\nOriginal training data: {len(train_df)} rows")

# Filter to only sampled concept IDs and remap
filtered_train = train_df[train_df['concept_id'].isin(sampled_ids)].copy()
# Remap concept IDs
id_mapping = {old_id: new_id for new_id, old_id in enumerate(sampled_ids)}
filtered_train['concept_id'] = filtered_train['concept_id'].map(id_mapping)

filtered_train.to_parquet(dst_dir / "generate" / "train_data.parquet", index=False)
print(f"✓ Saved training data: {len(filtered_train)} rows")

# Copy generate_state (optional)
try:
    shutil.copy(src_dir / "generate" / "generate_state.pkl", dst_dir / "generate" / "generate_state.pkl")
except:
    pass

# Filter inference eval data
inference_df = pd.read_parquet(src_dir / "inference" / "latent_eval_data.parquet")
print(f"\nOriginal inference data: {len(inference_df)} rows")

filtered_inference = inference_df[inference_df['concept_id'].isin(sampled_ids)].copy()
filtered_inference['concept_id'] = filtered_inference['concept_id'].map(id_mapping)

filtered_inference.to_parquet(dst_dir / "inference" / "latent_eval_data.parquet", index=False)
print(f"✓ Saved inference data: {len(filtered_inference)} rows")

print(f"\n{'='*80}")
print(f"✓ Created concept20_subset with 20 random concepts from concept500!")
print(f"{'='*80}")
print(f"\nSample concepts:")
for i in range(min(5, len(filtered_metadata))):
    print(f"   {i}: {filtered_metadata[i]['concept'][:60]}...")

print(f"\nUse this directory: axbench/concept20_subset/prod_2b_l20_v1")


