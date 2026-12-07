
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ==========================================
# INPUT TEXT
# ==========================================

text = "Dr Bheekya sir is our gen ai faculty"

tokens = text.split()

print("\nINPUT TEXT:", text)
print("\nTOKENS:", tokens)


# ==========================================
# LAYER 1: TOKENIZATION
# ==========================================

token_ids = [101, 205, 310, 115, 120, 401, 402, 510]

print("\n========== LAYER 1: TOKENIZATION ==========")

for token, token_id in zip(tokens, token_ids):
    print(f"{token:10} -> {token_id}")


# ==========================================
# LAYER 2: TOKEN EMBEDDINGS
# ==========================================

E = np.array([
    [0.2, 0.1],
    [0.8, 0.4],
    [0.3, 0.2],
    [0.1, 0.5],
    [0.2, 0.3],
    [0.7, 0.6],
    [0.6, 0.8],
    [0.4, 0.7]
])

print("\n========== LAYER 2: EMBEDDINGS ==========")
print(E)


# ==========================================
# LAYER 3: POSITIONAL EMBEDDINGS
# ==========================================

P = np.array([
    [0.0, 0.0],
    [0.1, 0.0],
    [0.2, 0.0],
    [0.3, 0.0],
    [0.4, 0.0],
    [0.5, 0.0],
    [0.6, 0.0],
    [0.7, 0.0]
])

X = E + P

print("\n========== LAYER 3: POSITIONAL EMBEDDINGS ==========")
print(X)


# ==========================================
# LAYER 4: SELF ATTENTION
# ==========================================

print("\n========== LAYER 4: SELF ATTENTION ==========")

# Identity weight matrices

WQ = np.eye(2)
WK = np.eye(2)
WV = np.eye(2)

# Calculate Q, K, V

Q = X @ WQ
K = X @ WK
V = X @ WV

print("\nQuery (Q):")
print(Q)

print("\nKey (K):")
print(K)

print("\nValue (V):")
print(V)

# Calculate attention scores

dk = 2

scores = (Q @ K.T) / np.sqrt(dk)

print("\nAttention Scores:")
print(scores)


# Softmax function

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


attention_weights = softmax(scores)

print("\nAttention Weights:")
print(attention_weights)

# Calculate attention output

attention_output = attention_weights @ V

print("\nAttention Output:")
print(attention_output)


# ==========================================
# LAYER 5: RESIDUAL CONNECTION
# ==========================================

print("\n========== LAYER 5: RESIDUAL CONNECTION ==========")

residual_1 = X + attention_output

print(residual_1)


# ==========================================
# LAYER 6: FEED FORWARD NETWORK
# ==========================================

print("\n========== LAYER 6: FEED FORWARD NETWORK ==========")

W1 = np.eye(2)

W2 = np.array([
    [0.5, 0.0],
    [0.0, 0.5]
])

b1 = np.zeros(2)
b2 = np.zeros(2)

# First linear transformation

hidden = residual_1 @ W1 + b1

print("\nAfter First Linear Transformation:")
print(hidden)

# ReLU activation

relu_output = np.maximum(0, hidden)

print("\nAfter ReLU:")
print(relu_output)

# Second linear transformation

ffn_output = relu_output @ W2 + b2

print("\nFFN Output:")
print(ffn_output)

# Second residual connection

residual_2 = residual_1 + ffn_output

print("\nSecond Residual Output:")
print(residual_2)


# ==========================================
# LAYER 7: LAYER NORMALIZATION
# ==========================================

print("\n========== LAYER 7: NORMALIZATION ==========")

epsilon = 1e-5

gamma = np.ones(2)
beta = np.zeros(2)

# Calculate mean and variance row-wise

mean = np.mean(residual_2, axis=1, keepdims=True)

variance = np.var(residual_2, axis=1, keepdims=True)

# Layer normalization

normalized = (
    (residual_2 - mean) /
    np.sqrt(variance + epsilon)
)

normalized = normalized * gamma + beta

print("\nMean:")
print(mean)

print("\nVariance:")
print(variance)

print("\nFinal Normalized Output:")
print(normalized)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== TRANSFORMER SUMMARY ==========")

print("\nInput Tokens:")
print(tokens)

print("\nFinal Output Matrix:")
print(normalized)

print("\nAll 7 Transformer stages executed successfully!")
