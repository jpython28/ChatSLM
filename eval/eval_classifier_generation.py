import torch
import yaml
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import pipeline

from chatslm.chat_utils import generate
from chatslm.model import SmallLanguageModel
from tokenizers import Tokenizer

n = 100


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
"""
0: politics and government
1: business and economy
2: science and technology
3: health and medicine
4: sports
5: entertainment and culture (film, music, games, celebrities)
6: crime and law
7: lifestyle (food, travel, home, relationships)
8: religion
9: education
10: unclear
"""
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

print("Generating model outputs...")
generations = []
for _ in tqdm(range(n)):
    generations.append(
        generate(
            model=model,
            tokenizer=tokenizer,
            prompt="<|endoftext|>",
            max_tokens=256,
            top_p=0.85,
            n_gram=5,
            temperature=0.5,
            device=device,
            end_on_eot=False,
        )
    )
outputs = zeroshot_classifier(
    generations,
    labels,
    hypothesis_template=hypothesis_template,
    multi_label=False,
    batch_size=32,
)

model_classifications = [
    output["labels"][0] if output["scores"][0] > 0.7 else "unclear"
    for output in outputs
]
print(model_classifications)
user_classifications = []
for i in range(n):
    print("\n" * 20)
    print(generations[i])
    user_classification = max(min(int(input(f"{i + 1}/{n}>")), 10), 0)
    if user_classification == 10:
        user_classifications.append("unclear")
    else:
        user_classifications.append(labels[user_classification])
counts = {i: {k: 0 for k in labels + ["unclear"]} for i in labels}
counts["unclear"] = {k: 0 for k in labels + ["unclear"]}
for model_classification, user_classification in zip(
    model_classifications, user_classifications
):
    counts[model_classification][user_classification] += 1
for model_label, d in counts.items():
    for user_label, count in d.items():
        print(f"Model: {model_label}, User: {user_label}: {count}")
