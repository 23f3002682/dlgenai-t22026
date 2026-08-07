import gradio as gr
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
import os
from transformers import AutoTokenizer, AutoModelForMultipleChoice
from peft import PeftModel
from sentence_transformers import CrossEncoder

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load Model 3: DeBERTa-v3 with LoRA Adapters
DEBERTA_BASE = "microsoft/deberta-v3-base"
LORA_PATH = "deberta_lora_model"

if os.path.exists(LORA_PATH):
    tokenizer_deberta = AutoTokenizer.from_pretrained(LORA_PATH)
    base_model = AutoModelForMultipleChoice.from_pretrained(DEBERTA_BASE)
    model_deberta = PeftModel.from_pretrained(base_model, LORA_PATH).to(DEVICE)
else:
    tokenizer_deberta = AutoTokenizer.from_pretrained(DEBERTA_BASE)
    model_deberta = AutoModelForMultipleChoice.from_pretrained(DEBERTA_BASE).to(DEVICE)

model_deberta.eval()

# Load Model 2: Pretrained CrossEncoder Transformer (Matches Kaggle notebook)
sbert_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# Load Model 1: TF-IDF + MLP
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=2762):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x).squeeze()

MLP_WEIGHTS = "mlp_model.pth"
TFIDF_PATH = "tfidf_vectorizer.joblib"

if os.path.exists(TFIDF_PATH):
    tfidf_vectorizer = joblib.load(TFIDF_PATH)
    vocab_size = len(tfidf_vectorizer.vocabulary_)
else:
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf_vectorizer = TfidfVectorizer(max_features=2762, stop_words='english')
    vocab_size = 2762

mlp_model = SimpleMLP(input_dim=vocab_size).to(DEVICE)

if os.path.exists(MLP_WEIGHTS):
    mlp_model.load_state_dict(torch.load(MLP_WEIGHTS, map_location=DEVICE))

mlp_model.eval()

# Inference functions
def predict_deberta(prompt, options):
    choices = [str(options[opt]) for opt in ['A', 'B', 'C', 'D', 'E']]
    encoding = tokenizer_deberta(
        [prompt] * 5,
        choices,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].unsqueeze(0).to(DEVICE)
    attention_mask = encoding['attention_mask'].unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model_deberta(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.cpu().numpy()[0]
        
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / exp_logits.sum()

def predict_sbert(prompt, options):
    pairs = [[prompt, str(options[opt])] for opt in ['A', 'B', 'C', 'D', 'E']]
    scores = sbert_model.predict(pairs)
    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / exp_scores.sum()

def predict_mlp(prompt, options):
    texts = [f"{prompt} {options[opt]}" for opt in ['A', 'B', 'C', 'D', 'E']]
    feats = tfidf_vectorizer.transform(texts).toarray()
    feats_t = torch.FloatTensor(feats).to(DEVICE)
    
    with torch.no_grad():
        scores = torch.sigmoid(mlp_model(feats_t)).cpu().numpy()
        
    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / exp_scores.sum()

def solve_mcq(model_choice, prompt, opt_a, opt_b, opt_c, opt_d, opt_e):
    if not prompt.strip():
        return "⚠️ Please enter a valid question prompt.", ""
    
    options = {'A': opt_a, 'B': opt_b, 'C': opt_c, 'D': opt_d, 'E': opt_e}
    
    if "DeBERTa" in model_choice:
        probs = predict_deberta(prompt, options)
    elif "CrossEncoder" in model_choice or "Sentence-Transformer" in model_choice:
        probs = predict_sbert(prompt, options)
    else:
        probs = predict_mlp(prompt, options)
        
    top3_indices = np.argsort(probs)[::-1][:3]
    option_labels = ['A', 'B', 'C', 'D', 'E']
    rank_icons = ["🥇 Rank 1", "🥈 Rank 2", "🥉 Rank 3"]
    
    result_markdown = "### 🎯 Predicted Top-3 Answers:\n\n"
    for rank, idx in zip(rank_icons, top3_indices):
        label = option_labels[idx]
        text = options[label]
        conf = probs[idx] * 100
        result_markdown += f"**{rank}: Option {label}** ({conf:.1f}% Confidence)\n> *\"{text}\"*\n\n"
        
    breakdown_df = pd.DataFrame({
        "Option": [f"Option {opt}" for opt in option_labels],
        "Option Text": [options[opt] for opt in option_labels],
        "Probability Score": [f"{p*100:.2f}%" for p in probs]
    })
    
    return result_markdown, breakdown_df

# Gradio Interface
with gr.Blocks(title="Smart MCQ Solver AI") as demo:
    gr.Markdown("# 🧠 Smart MCQ Solver AI\n### Predict and rank top-3 answers for complex Multiple Choice Questions.")
    
    with gr.Row():
        with gr.Column(scale=2):
            model_choice = gr.Dropdown(
                choices=[
                    "Model 3: DeBERTa-v3 (Fine-Tuned LoRA Checkpoint)", 
                    "Model 2: Pretrained CrossEncoder (ms-marco-MiniLM-L-6-v2)",
                    "Model 1: TF-IDF + MLP (Trained Scratch Model Checkpoint)"
                ],
                value="Model 3: DeBERTa-v3 (Fine-Tuned LoRA Checkpoint)",
                label="🤖 Select AI Model Architecture"
            )
            
            prompt_input = gr.Textbox(lines=3, placeholder="Enter question prompt here...", label="❓ Question Prompt")
            opt_a = gr.Textbox(label="Option A", placeholder="First option...")
            opt_b = gr.Textbox(label="Option B", placeholder="Second option...")
            opt_c = gr.Textbox(label="Option C", placeholder="Third option...")
            opt_d = gr.Textbox(label="Option D", placeholder="Fourth option...")
            opt_e = gr.Textbox(label="Option E", placeholder="Fifth option...")
            solve_btn = gr.Button("🚀 Solve MCQ", variant="primary")
            
        with gr.Column(scale=2):
            result_output = gr.Markdown(label="Top-3 Predictions")
            breakdown_output = gr.Dataframe(label="Probability Breakdown")
            
    gr.Examples(
        examples=[[
            "Model 3: DeBERTa-v3 (Fine-Tuned LoRA Checkpoint)",
            "What is the fundamental mechanism behind nuclear fusion in stars?",
            "Gravitational collapse of heavy metals in the core",
            "Combining light atomic nuclei under high heat to form heavier elements and release energy",
            "Fission of uranium atoms resulting in chain reactions",
            "Chemical oxidation of hydrogen gas producing heat",
            "Electromagnetic repulsion between protons"
        ]],
        inputs=[model_choice, prompt_input, opt_a, opt_b, opt_c, opt_d, opt_e]
    )
    
    solve_btn.click(
        fn=solve_mcq,
        inputs=[model_choice, prompt_input, opt_a, opt_b, opt_c, opt_d, opt_e],
        outputs=[result_output, breakdown_output]
    )

if __name__ == "__main__":
    demo.launch()
