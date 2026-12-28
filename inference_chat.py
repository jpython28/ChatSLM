import argparse
import os

import gradio as gr
import torch
import yaml

from model import SmallLanguageModel
from tokenizers import Tokenizer
from utils import chat_dict_to_str, model_summary

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", required=True)
parser.add_argument("-m", "--model", required=True)
parser.add_argument("-t", "--tokenizer", required=True)
args = parser.parse_args()

assert os.path.exists(args.config), f"Config path {args.config} does not exist."

with open(args.config, "r") as f:
    config = yaml.safe_load(f)

run_name = config["train"]["run_name"]
context_length = config["model"]["context_length"]
vocab_size = config["model"]["vocab_size"]
num_layers = config["model"]["num_layers"]
d_model = config["model"]["d_model"]
d_feedforward = config["model"]["d_feedforward"]
num_heads = config["model"]["num_heads"]

tokenizer = Tokenizer.from_file(args.tokenizer)

device = "cpu"  # "cuda" if torch.cuda.is_available() else "cpu"

model = SmallLanguageModel(
    context_length=context_length,
    vocab_size=vocab_size,
    n=num_layers,
    d_model=d_model,
    d_ff=d_feedforward,
    h=num_heads,
)

with open(args.model, "rb") as f:
    state_dict = torch.load(f, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()
print(model_summary(model))


def generate(
    prompt: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    repetition_penalty: float,
):
    tokens = tokenizer.encode(prompt).ids
    new_tokens = []
    while len(new_tokens) < int(max_tokens):
        logits = model(torch.tensor(tokens, dtype=torch.int).to(device))[0, -1, :]

        probs = torch.softmax(logits / float(temperature), dim=-1)
        sorted_probs, sorted_idxs = torch.sort(probs, descending=True)
        p_cumulative = torch.cumsum(sorted_probs, dim=0)
        cutoff = 0
        while p_cumulative[cutoff] < top_p:
            cutoff += 1
        p_probs, p_idxs = sorted_probs[: cutoff + 1], sorted_idxs[: cutoff + 1]
        p_probs = p_probs / p_probs.sum()
        token = p_idxs[torch.multinomial(p_probs, 1)[0]].item()
        if tokenizer.decode([token], skip_special_tokens=False) in [
            "<|end|>",
            "<|endoftext|>",
        ]:
            break
        tokens.append(token)
        new_tokens.append(token)
    return tokenizer.decode(new_tokens, skip_special_tokens=False)


def generate_response(
    message: str,
    history: list[dict],
    temperature: float,
    max_tokens: int,
    top_p: int,
    repetition_penalty: float,
):
    input_text = chat_dict_to_str(history, message)
    return generate(input_text, temperature, max_tokens, top_p, repetition_penalty)


chat_interface = gr.ChatInterface(
    fn=generate_response,
    additional_inputs=[
        gr.Slider(minimum=0.1, maximum=1.0, value=0.7, step=0.01, label="temperature"),
        gr.Slider(minimum=1, maximum=2048, value=256, step=1, label="max_tokens"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.01, label="top_p"),
        gr.Slider(
            minimum=0.0, maximum=1.0, value=0.9, step=0.01, label="repetition_penalty"
        ),
    ],
)
chat_interface.launch()
