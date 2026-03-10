import numpy as np
import pandas as pd

# Preparação
vocab = {"o": 0, "banco": 1, "bloqueou": 2, "cartao": 3}
df_vocab = pd.DataFrame(list(vocab.items()), columns=["palavra", "id"])
frase = ["o", "banco", "bloqueou", "cartao"]
ids = [vocab[p] for p in frase]

vocab_size = len(vocab)
d_model = 64
batch_size = 1
seq_len = len(ids)

embeddings = np.random.randn(vocab_size, d_model)
X = np.array([[embeddings[i] for i in ids]])

# O Motor Matemático


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def self_attention(X_in):
    W_Q = np.random.randn(d_model, d_model)
    W_K = np.random.randn(d_model, d_model)
    W_V = np.random.randn(d_model, d_model)

    Q = X_in @ W_Q
    K = X_in @ W_K
    V = X_in @ W_V

    scores = (Q @ K.transpose(0, 2, 1)) / np.sqrt(d_model)
    return softmax(scores) @ V


def layer_norm(X_in, eps=1e-6):
    mean = np.mean(X_in, axis=-1, keepdims=True)
    var = np.var(X_in, axis=-1, keepdims=True)
    return (X_in - mean) / np.sqrt(var + eps)


def ffn(X_in, d_ff=256):
    W1 = np.random.randn(d_model, d_ff)
    b1 = np.random.randn(d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.random.randn(d_model)

    linear1 = X_in @ W1 + b1
    relu = np.maximum(0, linear1)
    return relu @ W2 + b2


# Empilhando
for i in range(6):
    X_att = self_attention(X)
    X_norm1 = layer_norm(X + X_att)
    X_ffn = ffn(X_norm1)
    X = layer_norm(X_norm1 + X_ffn)

print("Formato final Z (Encoder):", X.shape)
