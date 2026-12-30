import gradio as gr
import spaces
import torch
import yaml
from huggingface_hub import hf_hub_download

from chatslm.chat_utils import generate_response
from chatslm.model import SmallLanguageModel
from tokenizers import Tokenizer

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
model.to("cuda")

model(torch.randint(0, 10, (1, 16), dtype=torch.long).to("cuda"))


@spaces.GPU(duration=20)
def gr_generate_response(
    *args,
):
    return generate_response(model, tokenizer, *args, device="cuda")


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
