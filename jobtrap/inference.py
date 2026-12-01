
from pathlib import Path
import json
import torch
import streamlit as st

from .model import BiLSTMClassifier
from .text import encode

BASE = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE / "artifacts" / "bilstm_jobtrap.pt"
VOCAB_PATH = BASE / "artifacts" / "vocabulary.json"
CONFIG_PATH = BASE / "artifacts" / "model_config.json"


@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    model = BiLSTMClassifier(
        len(vocab),
        cfg["embedding_dim"],
        cfg["hidden_dim"],
        cfg["dropout"]
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, vocab, cfg, device


def predict_text(text):

    model, vocab, cfg, device = load_model()

    x = torch.tensor(
        [encode(text, vocab, cfg["max_len"])],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        probability = torch.sigmoid(model(x)).item()

    return {
        "label": int(probability >= 0.5),
        "fraud_probability": probability
    }
