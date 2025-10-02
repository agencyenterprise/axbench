# PromptSteering Benchmark Setup

## Environment Setup ✓

- **Virtual Environment**: `/tmp/venv` (activated)
- **Python Version**: 3.12.3
- **GPU Count**: 1
- **Dependencies**: All installed (torch, transformers, openai, stanza, etc.)
- **API Keys**: Loaded from `.env` (OPENAI_API_KEY, NP_API_KEY, HF_TOKEN)

## Available Data

Pre-generated data is available in:
- **Training data**: `axbench/concept10/prod_2b_l20_v1/generate/`
  - `train_data.parquet` (333KB)
  - `metadata.jsonl` (2.7KB)
  
- **Inference data**: `axbench/concept10/prod_2b_l20_v1/inference/`
  - `latent_eval_data.parquet` (242KB)

## Running the Benchmark

### Quick Start (Recommended)

```bash
cd /workspace/axbench
./run_prompt_benchmark.sh
```

This script will:
1. Load environment variables from `.env`
2. Activate the virtual environment
3. Skip training (PromptSteering is zero-shot)
4. Run latent inference (concept detection)
5. Run steering inference
6. Evaluate concept detection performance
7. Evaluate steering performance

### Manual Step-by-Step

If you prefer to run steps individually:

```bash
# Activate environment
source /tmp/venv/bin/activate
export $(cat .env | xargs)

# Run latent inference (concept detection)
torchrun --nproc_per_node=1 axbench/scripts/inference.py \
  --config axbench/demo/sweep/prompt_only.yaml \
  --dump_dir axbench/concept10/prod_2b_l20_v1 \
  --mode latent

# Run steering inference
torchrun --nproc_per_node=1 axbench/scripts/inference.py \
  --config axbench/demo/sweep/prompt_only.yaml \
  --dump_dir axbench/concept10/prod_2b_l20_v1 \
  --mode steering

# Evaluate concept detection
python axbench/scripts/evaluate.py \
  --config axbench/demo/sweep/prompt_only.yaml \
  --dump_dir axbench/concept10/prod_2b_l20_v1 \
  --mode latent

# Evaluate steering
python axbench/scripts/evaluate.py \
  --config axbench/demo/sweep/prompt_only.yaml \
  --dump_dir axbench/concept10/prod_2b_l20_v1 \
  --mode steering
```

## Configuration

The PromptSteering-specific config is in `axbench/demo/sweep/prompt_only.yaml`:
- **Model**: google/gemma-2-2b-it
- **Layer**: 20
- **Concepts**: 10 (from concept10 dataset)
- **LM Judge**: gpt-4o-mini

## What is PromptSteering?

PromptSteering is a zero-shot baseline method that:
- **Concept Detection**: Uses an LLM (via prompting) to judge if a concept is present in text
- **Model Steering**: Uses explicit text prompts to guide model generation toward concepts
- **No Training Required**: Pure prompting approach, no parameters to train

## Results Location

Results will be saved in:
- `axbench/concept10/prod_2b_l20_v1/inference/`

## Next Steps

After running the benchmark, you can:
1. Check the evaluation metrics printed to console
2. Compare PromptSteering with other methods (LsReFT, LinearProbe, GemmaScopeSAE)
3. Run on larger datasets (concept500, concept16k)
4. Customize the config for different models or hyperparameters

## Troubleshooting

If you encounter issues:
- Make sure `.env` file contains valid API keys
- Check GPU availability with `nvidia-smi`
- Ensure all dependencies are installed: `pip list | grep -E "torch|transformers|openai"`
- Check disk space for model downloads

