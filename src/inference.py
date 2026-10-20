import torch
from reasoning_from_scratch.qwen3 import KVCache
from reasoning_from_scratch.ch03 import render_prompt
from reasoning_from_scratch.ch04 import (
    generate_text_stream_concat_flex,
    generate_text_top_p_stream_cache,
    top_p_filter,
)
if __package__:
    # Used by: python -m src.inference
    from .model import get_model_and_tokenizer
    from .utils import raw_prompt
else:
    # Used by: python src/inference.py (including VS Code's Run button)
    from model import get_model_and_tokenizer
    from utils import raw_prompt


@torch.no_grad()
def sample_response(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens = 512,
    temperature=0.8,
    top_p=0.9,
):
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]

    generated = []
    for _ in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature

        probas = torch.softmax(logits, dim=-1)
        probas = top_p_filter(probas, top_p)
        next_token = torch.multinomial(probas.cpu(), num_samples=1).to(device)

        token_id = next_token.item()
        generated.append(token_id)

        if (
            tokenizer.eos_token_id is not None
            and token_id == tokenizer.eos_token_id
        ):
            break
        logits = model(next_token, cache=cache)[:, -1]

    full_token_ids = torch.cat([input_ids, torch.tensor(generated, device=device, dtype=input_ids.dtype), ])
    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)

def sequence_logprob_draft(model, token_ids, prompt_len):
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)

    start = prompt_len -1 
    end = token_ids.shape[0] - 1

    t_idx = torch.arange(start, end, device=token_ids.device)
    next_tokens = token_ids[start + 1 : end + 1]
    # select the corresponding log probabilities for the next tokens.
    # pairs indices element by element
    next_token_logps = logprobs[t_idx, next_tokens]

    return torch.sum(next_token_logps)

def main() -> None:
    prompt = render_prompt(raw_prompt)
    model, tokenizer = get_model_and_tokenizer("base", device="cuda")

    torch.manual_seed(1)
    token_ids, prompt_len, answer_text = sample_response(
            model,
            tokenizer,
            prompt,
            device="cuda",
            max_new_tokens=512,
            temperature=0.9,
            top_p=0.9,
        )
    # response = generate_text_stream_concat_flex(
    #     model,
    #     tokenizer,
    #     prompt,
    #     device="cuda",
    #     max_new_tokens=2048,
    #     verbose=True,
    #     generate_func=generate_text_top_p_stream_cache,
    #     temperature=0.9,
    #     top_p=0.9,
    # )

    print(answer_text)


if __name__ == "__main__":
    main()
