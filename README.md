# SandwichFormer

A custom transformer architecture for linguistic acceptability classification on the CoLA dataset.

## Architecture

**Sandwich Structure** - Three-layer block design:
1. **Top Layers**: Attention-only blocks
2. **Middle Layers**: Combined attention + feedforward blocks  
3. **Bottom Layers**: Feedforward-only blocks

This unique architecture alternates between attention and feedforward processing for efficient linguistic feature extraction.

## Features

- Binary classification for linguistic acceptability (GLUE CoLA dataset)
- Custom WordLevel tokenizer (vocab size: 3,724 tokens)
- Positional encoding with sinusoidal embeddings
- Multi-head self-attention mechanism
- GELU activation functions
- Xavier initialization
- Weights & Biases experiment tracking

## Usage

### Training
```bash
python LongformerCoLA/src/trainmodel.py \
  --num_layers 4 \
  --d_model 768 \
  --num_heads 12 \
  --batch_size 4 \
  --epochs 12 \
  --lr 0.001 \
  --seq_len 512
```

### Inference
```bash
python LongformerCoLA/src/inference.py \
  --num_layers 3 \
  --d_model 768 \
  --num_heads 12
```

## Model Configuration

| Parameter | Default |
|-----------|---------|
| Layers | 4 |
| Model Dimension | 768 |
| Attention Heads | 12 |
| Intermediate Size | 3072 |
| Dropout | 0.1 |
| Max Sequence Length | 512 |

## Project Structure

```
LongformerCoLA/
├── src/
│   ├── trainmodel.py    # Training script
│   ├── inference.py     # Inference script
│   └── utils/
│       ├── model.py     # Sandwich architecture
│       ├── dataset.py   # CoLA dataset loader
│       ├── train.py     # Training loop
│       └── config.py    # Configuration utilities
└── wandb/               # Experiment logs
```

## Dataset

Uses the **CoLA** (Corpus of Linguistic Acceptability) task from the GLUE benchmark - binary classification determining if English sentences are grammatically acceptable.

