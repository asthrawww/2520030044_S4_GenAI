"""
Week 11: GPT-2 Sampling Parameter Experiment

Runs a sampling sweep over five prompts using different values of:
- Temperature
- Top-k
- Top-p

The generated responses and generation times are saved to:
sampling_sweep_results.csv

Install dependencies:
    pip install -r requirements.txt

Run:
    python week11.py

Note: The first run downloads GPT-2 from Hugging Face, so an internet
connection is required. CPU execution is supported but may take some time.
"""

import random
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# --------------------------------------------------
# 1. Reproducibility and device setup
# --------------------------------------------------
SEED = 42
MODEL_NAME = "gpt2"
MAX_NEW_TOKENS = 80
OUTPUT_FILE = Path("sampling_sweep_results.csv")

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. Golden set
# --------------------------------------------------
GOLDEN_SET = {
    "G1": {
        "prompt": "Explain artificial intelligence in simple terms.",
        "expected": (
            "A correct definition of AI in simple language, with an example."
        ),
    },
    "G2": {
        "prompt": (
            "What is the difference between supervised "
            "and unsupervised learning?"
        ),
        "expected": (
            "Correctly explain and distinguish both learning approaches."
        ),
    },
    "G3": {
        "prompt": "Explain three applications of natural language processing.",
        "expected": "Describe three relevant NLP applications.",
    },
    "G4": {
        "prompt": (
            "Describe the steps involved in training "
            "a machine learning model."
        ),
        "expected": (
            "Explain data preparation, model selection, training, "
            "evaluation and improvement in a logical order."
        ),
    },
    "G5": {
        "prompt": (
            "Summarise the following paragraph:\n"
            "Machine learning enables computers to learn patterns "
            "from data. It is used in healthcare, finance, "
            "transportation and education. Its effectiveness depends "
            "on data quality, model selection and evaluation."
        ),
        "expected": (
            "A short summary retaining machine learning, its applications "
            "and the importance of data quality, model selection and evaluation."
        ),
    },
}


# --------------------------------------------------
# 3. Sampling parameter values
# --------------------------------------------------
TEMPERATURES = [0.2, 0.5, 0.7, 1.0, 1.2]
TOP_K_VALUES = [5, 20, 50]
TOP_P_VALUES = [0.50, 0.80, 0.95]


# --------------------------------------------------
# 4. Load tokenizer and GPT-2 model
# --------------------------------------------------
def load_model():
    print(f"Loading {MODEL_NAME}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # GPT-2 does not define a separate padding token.
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print(f"Device: {DEVICE}")
    return tokenizer, model


# --------------------------------------------------
# 5. Text generation function
# --------------------------------------------------
def generate_response(tokenizer, model, prompt, temperature, top_k, top_p):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(DEVICE)

    # Reset the seed so the experiment is reproducible.
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    generation_time = time.perf_counter() - start_time

    # Decode only the newly generated tokens, not the original prompt.
    generated_tokens = output[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return response.strip(), round(generation_time, 4)


# --------------------------------------------------
# 6. Run the complete sampling sweep
# --------------------------------------------------
def run_experiment(tokenizer, model):
    results = []

    total_runs = (
        len(GOLDEN_SET)
        * len(TEMPERATURES)
        * len(TOP_K_VALUES)
        * len(TOP_P_VALUES)
    )

    run_number = 0
    print("\nStarting sampling sweep...")
    print(f"Total generations: {total_runs}\n")

    for prompt_id, item in GOLDEN_SET.items():
        prompt = item["prompt"]
        expected = item["expected"]

        for temperature in TEMPERATURES:
            for top_k in TOP_K_VALUES:
                for top_p in TOP_P_VALUES:
                    run_number += 1

                    response, generation_time = generate_response(
                        tokenizer,
                        model,
                        prompt,
                        temperature,
                        top_k,
                        top_p,
                    )

                    results.append(
                        {
                            "Prompt_ID": prompt_id,
                            "Prompt": prompt,
                            "Expected_Characteristics": expected,
                            "Temperature": temperature,
                            "Top_K": top_k,
                            "Top_P": top_p,
                            "Generated_Response": response,
                            "Generation_Time_Seconds": generation_time,
                            # Fill these fields after reviewing each response.
                            "Failure_Type": "",
                            "Severity": "",
                            "Quality_Score_1_to_5": "",
                            "Reviewer_Comments": "",
                        }
                    )

                    print(
                        f"Run {run_number}/{total_runs} | "
                        f"{prompt_id} | T={temperature} | "
                        f"Top-k={top_k} | Top-p={top_p} | "
                        f"{generation_time:.4f}s"
                    )

    return results


# --------------------------------------------------
# 7. Save experimental results
# --------------------------------------------------
def save_results(results):
    dataframe = pd.DataFrame(results)
    dataframe.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSampling sweep completed.")
    print(f"Total responses generated: {len(dataframe)}")
    print(f"Results saved to: {OUTPUT_FILE.resolve()}")
    print("\nSample results:")

    columns_to_display = [
        "Prompt_ID",
        "Temperature",
        "Top_K",
        "Top_P",
        "Generation_Time_Seconds",
    ]
    print(dataframe[columns_to_display].head(10).to_string(index=False))


# --------------------------------------------------
# 8. Main
# --------------------------------------------------
def main():
    print("Week 11 - GPT-2 Sampling Parameter Experiment")
    print("---------------------------------------------")

    tokenizer, model = load_model()
    results = run_experiment(tokenizer, model)
    save_results(results)


if __name__ == "__main__":
    main()
