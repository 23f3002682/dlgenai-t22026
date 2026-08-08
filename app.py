import os
import gradio as gr
import spaces
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

TFIDF_PATH = "tfidf_vectorizer.joblib"
MLP_WEIGHTS = "mlp_model.pth"

tfidf_vectorizer = None
mlp_model = None

class SimpleMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

def load_model():

    global tfidf_vectorizer
    global mlp_model
    if mlp_model is not None:
        return
    if not os.path.isfile(TFIDF_PATH):
        raise FileNotFoundError(
            f"Missing file: {TFIDF_PATH}"
        )
    if not os.path.isfile(MLP_WEIGHTS):
        raise FileNotFoundError(
            f"Missing file: {MLP_WEIGHTS}"
        )
    tfidf_vectorizer = joblib.load(TFIDF_PATH)
    input_dim = len(tfidf_vectorizer.vocabulary_)
    mlp_model = SimpleMLP(input_dim)
    state_dict = torch.load(MLP_WEIGHTS,map_location="cpu")
    mlp_model.load_state_dict(state_dict)
    mlp_model.eval()

@spaces.GPU
def predict(prompt, options):
    load_model()
    texts = [
        f"{prompt} {options['A']}",
        f"{prompt} {options['B']}",
        f"{prompt} {options['C']}",
        f"{prompt} {options['D']}",
        f"{prompt} {options['E']}"
    ]
    features = tfidf_vectorizer.transform(texts).toarray()
    features = torch.tensor(features,dtype=torch.float32)
    with torch.no_grad():
        scores = mlp_model(features).numpy()

    scores = np.asarray(scores,dtype=np.float64)
    scores = np.exp(scores - np.max(scores))
    probabilities = (scores / scores.sum())
    return probabilities

def solve_mcq(prompt,opt_a,opt_b,opt_c,opt_d,opt_e):
    if not prompt or not prompt.strip():
        return (
            "⚠️ Please enter a question.",
            pd.DataFrame()
        )
    options = {"A": opt_a,"B": opt_b,"C": opt_c,"D": opt_d,"E": opt_e}
    for label, text in options.items():
        if not text or not str(text).strip():
            return (
                f"⚠️ Please enter Option {label}.",
                pd.DataFrame()
            )
    probabilities = predict(prompt,options)
    labels = ["A","B","C","D","E"]
    top3 = np.argsort(probabilities)[::-1][:3]
    medals = [
        "🥇 Rank 1",
        "🥈 Rank 2",
        "🥉 Rank 3"
    ]
    result = "### 🎯 Predicted Top-3 Answers\n\n"
    for medal, index in zip(medals,top3):
        label = labels[index]
        result += (
            f"**{medal}: Option {label}** "
            f"({probabilities[index] * 100:.2f}%)\n"
            f"> {options[label]}\n\n"
        )
    dataframe = pd.DataFrame({
        "Option": labels,
        "Text": [
            options[label]
            for label in labels
        ],
        "Probability": [
            f"{probability * 100:.2f}%"
            for probability in probabilities
        ]
    })
    return result, dataframe

with gr.Blocks(
    title="Smart MCQ Solver"
) as demo:
    gr.Markdown(
        "# 🧠 Smart MCQ Solver\n"
        "### Predict Top-3 MCQ Answers"
    )
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(lines=3,label="Question")
            opt_a = gr.Textbox(label="Option A")
            opt_b = gr.Textbox(label="Option B")
            opt_c = gr.Textbox(label="Option C")
            opt_d = gr.Textbox(label="Option D")
            opt_e = gr.Textbox(label="Option E")
            solve_btn = gr.Button("🚀 Solve",variant="primary")
        with gr.Column():
            result_output = gr.Markdown()
            breakdown_output = gr.Dataframe(
                headers=[
                    "Option",
                    "Text",
                    "Probability"
                ],
                datatype=[
                    "str",
                    "str",
                    "str"
                ],
                label="Prediction Probabilities"
            )
    solve_btn.click(
        fn=solve_mcq,
        inputs=[
            prompt_input,
            opt_a,
            opt_b,
            opt_c,
            opt_d,
            opt_e
        ],
        outputs=[
            result_output,
            breakdown_output
        ]
    )

if __name__ == "__main__":
    demo.launch()
