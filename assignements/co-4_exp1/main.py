from pathlib import Path
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM


# STEP 1: Load the generative model

MODEL_NAME = "openai-community/gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.eval()


# STEP 2: Set project directory

PROMPT_DIR = Path(__file__).resolve().parent


# STEP 3: Read prompt files

def load_prompt(prompt_type, version):

    file_path = PROMPT_DIR / prompt_type / f"v{version}.txt"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    return file_path.read_text(encoding="utf-8")


# STEP 4: Apply generative model

def generate_response(system_prompt, user_prompt):

    combined_prompt = f"""
System: {system_prompt}

User: {user_prompt}

Assistant:
"""

    inputs = tokenizer(combined_prompt, return_tensors="pt")

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response


# STEP 5: Loop through prompt versions

user_prompt = load_prompt("user", 3)

for version in range(1, 4):

    print("\n" + "=" * 60)

    print(f"EXPERIMENT: SYSTEM PROMPT VERSION {version}")

    system_prompt = load_prompt("system", version)

    response = generate_response(
        system_prompt,
        user_prompt
    )

    print("\nSYSTEM PROMPT:")
    print(system_prompt)

    print("\nGENERATED RESPONSE:")
    print(response)

    print("=" * 60)