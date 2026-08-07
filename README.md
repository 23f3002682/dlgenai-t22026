---
title: Smart MCQ Solver AI
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.19.0
app_file: app.py
pinned: false
license: mit
---

# Smart MCQ Solver AI

An AI system capable of solving complex multiple choice questions and ranking the top-3 most likely correct answers using deep learning and transformer models.

## Deployed Model Architectures:
1. **Model 1: TF-IDF + MLP** — Multi-Layer Perceptron built from scratch in PyTorch.
2. **Model 2: Pretrained CrossEncoder** — `cross-encoder/ms-marco-MiniLM-L-6-v2` (Zero-Shot Semantic Ranking).
3. **Model 3: DeBERTa-v3 + LoRA** — Fine-Tuned Transformer (Highest Accuracy).

## Features:
- Interactive Gradio interface for prompt and 5-option inputs.
- Ranked Top-3 Predictions (🥇 Rank 1, 🥈 Rank 2, 🥉 Rank 3) with percentage confidence scores.
- Complete probability distribution breakdown table.
