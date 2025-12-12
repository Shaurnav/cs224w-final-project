# Graph Neural Networks for Code Understanding: OGBG-Code2

This repository contains our CS224W course project implementations for function name prediction on the OGBG-Code2 dataset. We explore and compare two Graph Neural Network architectures for learning from Abstract Syntax Tree (AST) representations of code.

## Overview

The OGBG-Code2 task involves predicting function names from their AST graph representations. Given the AST of a Python function, the model must predict a sequence of sub-tokens that make up the function name.

We implement and compare three approaches:

1. **Vanilla Graph Transformer**: A standard Graph Transformer using PyTorch Geometric's `TransformerConv` with multi-label classification (BCEWithLogitsLoss).

2. **AST-SAT (AST-aware Structure-Aware Transformer)**: An enhanced architecture specifically designed for AST graphs, featuring:
   - AST-specific positional encodings (depth, child position, subtree size)
   - Directional message passing (parent→child and child→parent)
   - Multi-scale subgraph extraction
   - Node type-aware attention
   - Sequence prediction following the digraph-transformer approach

3. **LLM Baseline**: Direct prompting of large language models (GPT-4, Claude) with graph structure descriptions to establish a zero-shot baseline.

## Project Structure

```
cs224w-production-draft/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
│
├── ast_sat/                           # AST-SAT model implementation
│   ├── ast_sat.py                     # Model architecture
│   ├── ast_utils.py                   # AST feature computation utilities
│   ├── utils.py                       # Training/eval utilities
│   ├── train.py                       # Training script
│   └── eval.py                        # Evaluation script
│
├── vanilla_graph_transformer/         # Vanilla Graph Transformer implementation
│   ├── graph_transformer.py           # Model architecture
│   ├── train.py                       # Training script
│   └── eval.py                        # Evaluation script
│
└── llm_method/                        # LLM baseline evaluation
    └── eval.py                        # GPT-4 and Claude evaluation script
```

## Setup

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU training)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
# Create and activate environment with uv
uv venv --python 3.10
source .venv/bin/activate

# Install PyTorch with CUDA support
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install PyTorch Geometric
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
uv pip install torch_geometric

# Install remaining dependencies
uv pip install -r requirements.txt

# Verify installation
python -c "import torch, torch_geometric, ogb; print('OK', torch.__version__)"
```

For CPU-only installation:
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.5.0+cpu.html
uv pip install torch_geometric
```

## Usage

### AST-SAT Model

#### Training

```bash
cd ast_sat

python train.py \
  --hidden-dim 256 \
  --num-layers 6 \
  --num-heads 4 \
  --batch-size 32 \
  --lr 1e-4 \
  --epochs 30 \
  --use-ast-features \
  --use-directional \
  --use-multiscale \
  --k-values 1 2 3 \
  --wandb-project-name ast-sat \
  --wandb-run-name experiment-1 \
  --steps-to-save-checkpoint 5000
```

Key arguments:
- `--use-ast-features`: Enable AST positional encodings
- `--use-directional`: Enable bidirectional message passing
- `--use-multiscale`: Enable multi-scale subgraph extraction
- `--k-values`: K-hop neighborhood sizes for multi-scale extraction
- `--max-nodes`: Filter graphs with more nodes (default: 1023)
- `--num-vocab`: Vocabulary size (default: 5000)

#### Evaluation

```bash
python eval.py \
  --hidden-dim 256 \
  --num-layers 6 \
  --num-heads 4 \
  --use-ast-features \
  --use-directional \
  --use-multiscale \
  --k-values 1 2 3 \
  --path-to-weights checkpoints/experiment-1/ast_sat_final.pt \
  --output-dir eval_outputs \
  --num-predictions-outputted 20
```

### Vanilla Graph Transformer

#### Training

```bash
cd vanilla_graph_transformer

python train.py \
  --hidden-dim 512 \
  --num-layers 4 \
  --num-heads 4 \
  --batch-size 64 \
  --lr 0.001 \
  --epochs 20 \
  --vocab-json path/to/vocab.json \
  --vocab-reverse-json path/to/vocab_reverse.json \
  --wandb-project-name cs224w \
  --wandb-run-name graph-transformer-v1
```

Key arguments:
- `--use-path-attention`: Enable DAG path-based attention
- `--path-direction`: Attention direction (`ancestors` or `descendants`)
- `--global-pool`: Pooling strategy (`mean`, `add`, `max`)

#### Evaluation

```bash
python eval.py \
  --hidden-dim 512 \
  --num-layers 4 \
  --num-heads 4 \
  --vocab-json path/to/vocab.json \
  --vocab-reverse-json path/to/vocab_reverse.json \
  --ckpt checkpoints/model_final.pt \
  --inference-strategy sample \
  --topk 5
```

### LLM Baseline

#### Evaluation

```bash
cd llm_method

# Set API keys
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"

python eval.py \
  --num-samples 100 \
  --gpt-model gpt-4 \
  --claude-model claude-3-5-sonnet-20241022 \
  --temperature 0.7 \
  --output-file llm_eval_results.json
```

Key arguments:
- `--num-samples`: Number of test samples to evaluate
- `--gpt-model`: OpenAI model name
- `--claude-model`: Anthropic model name
- `--temperature`: Sampling temperature for generation

## Model Architectures

### AST-SAT

The AST-SAT model is designed specifically for AST graphs:

1. **AST Positional Encodings**: Learned embeddings for:
   - Tree depth (distance from root)
   - Child position (order among siblings)
   - Subtree size (number of descendants)

2. **Directional GNN Layers**: Separate message passing for parent→child (top-down context) and child→parent (bottom-up semantics).

3. **Multi-Scale Extraction**: Combines local (k=1) and broader (k=2,3) structural information with learned scale attention.

4. **Sequence Prediction**: Following the digraph-transformer approach, predicts up to 5 tokens with separate heads per position.

### Vanilla Graph Transformer

A standard Graph Transformer with:
- Node encoding (linear projection or embeddings)
- Stacked `TransformerConv` layers with residual connections
- Global pooling (mean/add/max)
- Multi-label classification head

## Metrics

We evaluate using:
- **F1 Score**: Following OGB's evaluation protocol
- **Exact Match Accuracy**: Percentage of exactly correct predictions

## References

- [OGB Leaderboard - OGBG-Code2](https://ogb.stanford.edu/docs/graphprop/#ogbg-code2)
- [Structure-Aware Transformer for Graph Representation Learning](https://arxiv.org/abs/2202.03036) (Chen et al., ICML 2022)
- [Transformers Meet Directed Graphs](https://arxiv.org/abs/2302.00049) (Geisler et al., ICML 2023)

