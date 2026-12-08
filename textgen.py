"""Shared helpers: model definition + temperature sampling."""
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

SEQ_LEN = 100


def build_model(vocab_size, embed_dim=64, units=256):
    return models.Sequential([
        layers.Input(shape=(None,), dtype="int32"),
        layers.Embedding(vocab_size, embed_dim),
        layers.LSTM(units, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(units, return_sequences=True),
        layers.Dropout(0.2),
        layers.Dense(vocab_size),  # raw logits
    ])


def load_artifacts(model_path="model.keras", vocab_path="vocab.json"):
    model = tf.keras.models.load_model(model_path)
    with open(vocab_path) as f:
        chars = json.load(f)
    return model, chars


def generate_stream(model, chars, seed, max_length=300, temperature=0.8, top_k=0):
    """Yields one character at a time (used for the live typing effect)."""
    c2i = {c: i for i, c in enumerate(chars)}
    ids = [c2i[c] for c in seed if c in c2i] or [0]
    for _ in range(max_length):
        x = np.array([ids[-SEQ_LEN:]], dtype="int32")
        logits = model(x, training=False)[0, -1].numpy().astype("float64")
        logits /= max(temperature, 1e-3)
        if top_k > 0:
            cutoff = np.sort(logits)[-top_k]
            logits[logits < cutoff] = -np.inf
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        nxt = int(np.random.choice(len(probs), p=probs))
        ids.append(nxt)
        yield chars[nxt]


def generate(model, chars, seed, max_length=300, temperature=0.8, top_k=0):
    return seed + "".join(generate_stream(model, chars, seed, max_length, temperature, top_k))
