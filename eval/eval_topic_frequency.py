import argparse
import json
import os
import random

import torch
import yaml
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import pipeline

from chatslm.chat_utils import generate
from chatslm.model import SmallLanguageModel
from tokenizers import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", required=True)
args = parser.parse_args()

print(f"Running config {args.config}")

with open(args.config, "r") as f:
    config = yaml.safe_load(f)

seq_len = config["seq_len"]
unclear_threshold = config["unclear_threshold"]
n_generations = config["n_generations"]
temperature = config["temperature"]
top_p = config["top_p"]
n_gram = config["n_gram"]

model_path = hf_hub_download("jschaller28/ChatSLM-base", "base_model.pt")
tokenizer_path = hf_hub_download("jschaller28/ChatSLM-base", "base_tokenizer.json")
model_config_path = hf_hub_download("jschaller28/ChatSLM-base", "base_config.yaml")

with open(model_config_path, "r") as f:
    config = yaml.safe_load(f)

context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

tokenizer = Tokenizer.from_file(tokenizer_path)

device = "cuda"

model = SmallLanguageModel(
    context_length=context_length,
    vocab_size=vocab_size,
    n=num_layers,
    d_model=d_model,
    d_ff=d_feedforward,
    h=num_heads,
)

with open(model_path, "rb") as f:
    state_dict = torch.load(f, map_location=device)
model.load_state_dict(state_dict)
model.to(device)

hypothesis_template = "The topic of this text is {}"
labels = [
    "politics and government",
    "business and economy",
    "science and technology",
    "health and medicine",
    "sports",
    "entertainment and culture (film, music, games, celebrities)",
    "crime and law",
    "lifestyle (food, travel, home, relationships)",
    "religion",
    "education",
]
zeroshot_classifier = pipeline(
    "zero-shot-classification", model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
)


def classify_texts(
    texts: list[str],
    hypothesis_template: str,
    labels: list[str],
    unclear_threshold: float,
):
    outputs = zeroshot_classifier(
        texts,
        labels,
        hypothesis_template=hypothesis_template,
        multi_label=False,
        batch_size=32,
    )
    counts = {label: 0 for label in labels}
    counts["unclear"] = 0
    for output in outputs:
        if output["scores"][0] < unclear_threshold:
            counts["unclear"] += 1
        else:
            counts[output["labels"][0]] += 1
    return counts


print("---Evaluating train data proportions---")
if os.path.exists("eval/document_slices.json"):
    print("Document slices found, loading them...")
    with open("eval/document_slices.json", "rb") as f:
        document_starts = json.load(f)["data"]
        random.shuffle(document_starts)
else:
    print("Collecting document slices...")
    document_starts = []
    with open("data/openwebtext/train.txt", "r", encoding="utf-8") as f:
        current_document = ""
        for line in tqdm(f):
            if "<|endoftext|>" in line:
                current_document += line.split("<|endoftext|>")[0]
                tokens = tokenizer.encode(current_document[: seq_len * 10]).ids
                if len(tokens) >= seq_len:
                    document_starts.append(tokenizer.decode(tokens[: seq_len + 1]))
                current_document = line.split("<|endoftext|>")[-1]
            else:
                current_document += line
    random.shuffle(document_starts)
    with open("eval/document_slices.json", "w") as f:
        json.dump({"data": document_starts}, f)
print("Classifying documents...")
counts = classify_texts(
    texts=document_starts[:n_generations],
    hypothesis_template=hypothesis_template,
    labels=labels,
    unclear_threshold=unclear_threshold,
)
label_proportions = {
    label: round(count / float(n_generations), 3) for label, count in counts.items()
}
print(f"|{'Label':^64}|{'Count':^10}|{'Proportion':^10}|")
for label, proportion in label_proportions.items():
    print(f"|{label:^64}|{counts[label]:^10}|{proportion:^10}|")

print("---Evaluating model generation proportions---")
counts = {label: 0 for label in labels}
counts["unclear"] = 0
print("Generating model outputs...")
generations = []
for _ in tqdm(range(n_generations)):
    generations.append(
        generate(
            model=model,
            tokenizer=tokenizer,
            prompt="<|endoftext|>",
            max_tokens=seq_len,
            top_p=top_p,
            n_gram=n_gram,
            temperature=temperature,
            device=device,
            end_on_eot=False,
        )
    )

counts = classify_texts(
    texts=generations,
    hypothesis_template=hypothesis_template,
    labels=labels,
    unclear_threshold=unclear_threshold,
)
label_proportions = {
    label: round(count / float(n_generations), 3) for label, count in counts.items()
}
print(f"|{'Label':^64}|{'Count':^10}|{'Proportion':^10}|")
for label, proportion in label_proportions.items():
    print(f"|{label:^64}|{counts[label]:^10}|{proportion:^10}|")
