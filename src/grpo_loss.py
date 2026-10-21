import torch
from reasoning_from_scratch.ch03 import render_prompt
from pprint import pprint

if __package__:
    # Used by: python -m src.grpo_loss
    from .dataset import load_math_train
    from .inference import sample_response, sequence_logprob_draft
    from .model import get_model_and_tokenizer
    from .rewards import reward_rlvr
else:
    # Used by: python src/grpo_loss.py
    from dataset import load_math_train
    from inference import sample_response, sequence_logprob_draft
    from model import get_model_and_tokenizer
    from rewards import reward_rlvr

def compute_grpo_loss(
    model,
    tokenizer,
    example,
    device,
    num_rollouts=2,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.9,
):
    assert num_rollouts >= 2
    roll_logps, roll_rewards, samples = [], [], []
    prompt = render_prompt(example["problem"])

    was_training = model.training
    model.eval()

    for _ in range(num_rollouts):

        token_ids, prompt_len, text = sample_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        reward = reward_rlvr(text, example["answer"])

        logp = sequence_logprob_draft(model, token_ids, prompt_len)

        roll_logps.append(logp)
        roll_rewards.append(reward)
        samples.append(
            {
                "text": text,
                "reward": reward,
                "gen_len": token_ids.numel() - prompt_len,
            }
        )

    if was_training:
        model.train()

    rewards = torch.tensor(roll_rewards, device=device)

    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    logps = torch.stack(roll_logps)

    pg_loss = -(advantages.detach() * logps).mean()
    loss = pg_loss  # In the next chapter we add a KL term here

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "rewards": roll_rewards,
        "advantages": advantages.detach().cpu().tolist(),
        "samples": samples,
        "loss_tensor": loss,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    math_train = load_math_train()
    model, tokenizer = get_model_and_tokenizer("base", device=device)
    torch.manual_seed(123)

    stats = compute_grpo_loss(
        model=model,
        tokenizer=tokenizer,
        example=math_train[4],
        device=device,
        num_rollouts=2,
        max_new_tokens=256,
        temperature=0.8,
        top_p=0.9,
    )
    pprint(stats)


if __name__ == "__main__":
    main()
