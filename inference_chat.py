import argparse
import os

import gradio as gr
import torch
import yaml

from chat_utils import generate_response
from model import SmallLanguageModel
from tokenizers import Tokenizer
from utils import model_summary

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


def gr_generate_response(
    *args,
):
    return generate_response(model, tokenizer, *args)


chat_interface = gr.ChatInterface(
    fn=gr_generate_response,
    additional_inputs=[
        gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.01, label="temperature"),
        gr.Slider(minimum=1, maximum=2048, value=150, step=1, label="max_tokens"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.85, step=0.01, label="top_p"),
        gr.Slider(minimum=0, maximum=10, value=5, step=1, label="n_gram"),
    ],
)
chat_interface.launch()
