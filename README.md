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

# Smart MCQ Solver 

An MCQ ranking system developed
The system predicts the **Top-3 most likely answers** for a multiple-choice question using machine learning and deep learning models.

## Project Overview

The project experiments with three different approaches:

1. **TF-IDF + MLP** — A neural network trained from scratch using TF-IDF features.
2. **Pretrained MiniLM Cross-Encoder** — A frozen semantic ranking baseline.
3. **DeBERTa-v3 + LoRA** — A fine-tuned transformer model adapted specifically for the MCQ task.

The three models were then combined using a weighted ensemble, with grid search used to find better ensemble weights.

## Model Performance

| Model | Validation MAP@3 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| TF-IDF + MLP | **0.9379** | 0.9375 | 0.9376 |
| MiniLM Cross-Encoder | 0.4821 | 0.3050 | 0.3057 |
| DeBERTa-v3 + LoRA | **0.9550** | 0.9350 | 0.9323 |
| Initial Ensemble | 0.9738 | — | — |
| Grid-Search Ensemble | **0.9817** | — | — |

### Key Results

- **DeBERTa + LoRA** is the strongest individual model by validation MAP@3 with a score of **0.9550**.
- **TF-IDF + MLP** is a strong baseline with a validation MAP@3 of **0.9379**.
- **MiniLM** performed considerably lower as a frozen pretrained semantic baseline, with a MAP@3 of **0.4821**.
- The **grid-search ensemble** achieved the best validation MAP@3 of **0.9817**.

## Hugging Face Deployment

The project is deployed using Hugging Face Spaces with a Gradio interface.

### Deployed Model

The current Hugging Face deployment uses only the **TF-IDF + MLP model**.

The deployed application loads the trained TF-IDF vectorizer and MLP model and uses them to rank the five answer options.

The application accepts:

- A question
- Five answer options (A-E)

and returns:

- Rank 1 prediction
- Rank 2 prediction
- Rank 3 prediction
- Prediction percentages
- Probability distribution across all five options

### Deployment Link

https://huggingface.co/spaces/SahdevSingh045/smart-mcq-solver-dlgenai-t22026
