import torch
import yaml
from huggingface_hub import hf_hub_download

from chatslm.model import SmallLanguageModel
from tokenizers import Tokenizer
from transformers import pipeline

model_path = hf_hub_download("jschaller28/ChatSLM", "model.pt")
tokenizer_path = hf_hub_download("jschaller28/ChatSLM", "tokenizer.json")
config_path = hf_hub_download("jschaller28/ChatSLM", "chat_config.yaml")

with open(config_path, "r") as f:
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

text = "Angela Merkel is a politician in Germany and the leader of the CDU"
hypothesis_template = "This text is about {}"
classes = ["politics", "economy", "entertainment", "environment"]
zeroshot_classifier = pipeline(
    "zero-shot-classification", model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
)
output = zeroshot_classifier(
    text, classes, hypothesis_template=hypothesis_template, multi_label=False
)
print(output)
