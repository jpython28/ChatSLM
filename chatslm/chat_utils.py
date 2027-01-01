import torch

from tokenizers import Tokenizer


def list_find(l: list, sub_l: list):
    matches = []
    for i in range(len(l) - (len(sub_l) - 1)):
        if l[i : i + len(sub_l)] == sub_l:
            matches.append(i)
    return matches


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    n_gram: int,
    device="cpu",
    end_on_eot=True,
):
    tokens = tokenizer.encode(prompt).ids
    new_tokens = []
    prev_device = model.b_1.device
    model.to(device)

    while len(new_tokens) < int(max_tokens):
        with torch.amp.autocast(
            device_type=device,
            dtype=torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16,
            enabled=device == "cuda",
        ):
            logits = model(torch.tensor(tokens, dtype=torch.int).to(device))[0, -1, :]

        if len(new_tokens) > n_gram - 2 and n_gram > 0:
            n_gram_idxs = list_find(new_tokens[:-1], new_tokens[-(n_gram - 1) :])
            for n_gram_idx in n_gram_idxs:
                logits[new_tokens[n_gram_idx + n_gram - 1]] = -float("inf")

        probs = torch.softmax(logits / float(temperature), dim=-1)
        sorted_probs, sorted_idxs = torch.sort(probs, descending=True)
        p_cumulative = torch.cumsum(sorted_probs, dim=-1)

        # Vectorized top-p filtering
        remove = (p_cumulative - sorted_probs) >= top_p
        p_probs = sorted_probs.masked_fill(remove, 0.0)
        p_probs = p_probs / p_probs.sum()

        token = sorted_idxs[torch.multinomial(p_probs, 1)[0]].item()

        if end_on_eot and tokenizer.decode([token], skip_special_tokens=False) in [
            "<|end|>",
            "<|endoftext|>",
        ]:
            break

        tokens.append(token)
        new_tokens.append(token)

    model.to(prev_device)
    return tokenizer.decode(new_tokens, skip_special_tokens=False)


def generate_response(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    message: str,
    history: list[dict],
    temperature: float,
    max_tokens: int,
    top_p: int,
    n_gram: int,
    device="cpu",
):
    input_text = chat_dict_to_str(history, message)
    with torch.inference_mode():
        return generate(
            model,
            tokenizer,
            input_text,
            temperature,
            max_tokens,
            top_p,
            n_gram,
            device,
        ).strip()


def format_chat(chat: list[dict]):
    output = ""
    for message in chat:
        output += f"{message['role']}: {message['content'][0]['text']}\n"
    return output


def chat_dict_to_str(
    chat_dict: list[dict],
    new_message: str,
    user_token="<|user|>",
    assistant_token="<|assistant|>",
    end_token="<|end|>",
):
    chat_text = ""
    for message in chat_dict:
        if message["role"] == "user":
            chat_text += user_token + message["content"][0]["text"] + end_token
        elif message["role"] == "assistant":
            chat_text += assistant_token + message["content"][0]["text"] + end_token
        else:
            raise ValueError
    chat_text += user_token + new_message + end_token + "<|assistant|>"
    return chat_text
