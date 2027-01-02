import matplotlib.pyplot as plt
import seaborn as sns

import torch
from transformers import AutoTokenizer, AutoModel


# Input sentence
text = "The student is learning artificial intelligence"


# Load BERT
bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

bert_model = AutoModel.from_pretrained(
    "bert-base-uncased",
    output_attentions=True,
    attn_implementation="eager"
)


# Load GPT-2
gpt_tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

gpt_model = AutoModel.from_pretrained(
    "openai-community/gpt2",
    output_attentions=True,
    attn_implementation="eager"
)


# Set models to evaluation mode
bert_model.eval()
gpt_model.eval()


print("BERT and GPT-2 models loaded successfully!")


# STEP 3: Tokenization and Attention Extraction

text = "The student is learning artificial intelligence"


# Tokenize input for BERT
bert_inputs = bert_tokenizer(
    text,
    return_tensors="pt"
)

# Tokenize input for GPT-2
gpt_inputs = gpt_tokenizer(
    text,
    return_tensors="pt"
)


# Extract BERT attention weights
with torch.no_grad():

    bert_outputs = bert_model(
        **bert_inputs,
        output_attentions=True
    )


# Extract GPT-2 attention weights
with torch.no_grad():

    gpt_outputs = gpt_model(
        **gpt_inputs,
        output_attentions=True
    )


# Retrieve attention tensors
bert_attentions = bert_outputs.attentions
gpt_attentions = gpt_outputs.attentions


# Display tokens
print("\nBERT TOKENS:")
print(bert_tokenizer.convert_ids_to_tokens(
    bert_inputs["input_ids"][0]
))

print("\nGPT-2 TOKENS:")
print(gpt_tokenizer.convert_ids_to_tokens(
    gpt_inputs["input_ids"][0]
))


# Display attention information
print("\nATTENTION INFORMATION")

print("\nBERT:")
print("Number of layers:", len(bert_attentions))
print("Attention shape:", bert_attentions[0].shape)

print("\nGPT-2:")
print("Number of layers:", len(gpt_attentions))
print("Attention shape:", gpt_attentions[0].shape)


# STEP 4: Visualise BERT Attention

# Select first layer and first attention head
bert_attention = bert_attentions[0][0, 0].numpy()

bert_tokens = bert_tokenizer.convert_ids_to_tokens(
    bert_inputs["input_ids"][0]
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    bert_attention,
    xticklabels=bert_tokens,
    yticklabels=bert_tokens,
    cmap="viridis",
    annot=True,
    fmt=".2f"
)

plt.title("BERT Attention Heatmap - Layer 1, Head 1")
plt.xlabel("Key Tokens (Attended To)")
plt.ylabel("Query Tokens (Attending)")
plt.tight_layout()

plt.savefig("bert_attention.png", dpi=300)
plt.show()

# STEP 5: Visualise GPT-2 Attention

gpt_attention = gpt_attentions[0][0, 0].numpy()

gpt_tokens = gpt_tokenizer.convert_ids_to_tokens(
    gpt_inputs["input_ids"][0]
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    gpt_attention,
    xticklabels=gpt_tokens,
    yticklabels=gpt_tokens,
    cmap="viridis",
    annot=True,
    fmt=".2f"
)

plt.title("GPT-2 Attention Heatmap - Layer 1, Head 1")
plt.xlabel("Key Tokens (Attended To)")
plt.ylabel("Query Tokens (Attending)")
plt.tight_layout()

plt.savefig("gpt2_attention.png", dpi=300)
plt.show()

# STEP 6: Compare BERT and GPT-2 Attention

print("\n========== ATTENTION COMPARISON ==========")

# Check BERT attention
bert_matrix = bert_attentions[0][0, 0]

print("\nBERT Attention:")
print(bert_matrix)

# Check GPT-2 attention
gpt_matrix = gpt_attentions[0][0, 0]

print("\nGPT-2 Attention:")
print(gpt_matrix)

# Check future-token attention in GPT-2
future_attention = torch.triu(gpt_matrix, diagonal=1)

print("\nGPT-2 Future Token Attention:")
print(future_attention)

if torch.allclose(
    future_attention,
    torch.zeros_like(future_attention)
):
    print("\nGPT-2 causal masking verified!")
else:
    print("\nUnexpected future-token attention detected!")
    