import torch
from reasoning_from_scratch.ch03 import (
    extract_final_candidate,
    grade_answer,
    render_prompt,
)

if __package__:
    from .utils import rollouts, raw_prompt
    from .inference import sequence_logprob_draft
    from .model import get_model_and_tokenizer
else:
    from utils import rollouts, raw_prompt
    from inference import sequence_logprob_draft
    from model import get_model_and_tokenizer


def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(
        answer_text, fallback=None
    )
    if not extracted:
        return 0.0
    correct = grade_answer(extracted, ground_truth)
    return float(correct)


if __name__ == "__main__":
    rollout_rewards = []
    for answer in rollouts:
        reward = reward_rlvr(answer_text=answer, ground_truth="83")
        print(f"Answer: {answer!r}")
        print(f"Reward: {reward}\n")
        rollout_rewards.append(reward)

    rewards = torch.tensor(rollout_rewards, device="cuda")
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    print(f"Rewards: {rewards}")
    print(f"Advantages: {advantages}")


    rollout_logps = []
    model, tokenizer = get_model_and_tokenizer("base", device="cuda")
    prompt = render_prompt(raw_prompt)
    for text in rollouts:
        token_ids = tokenizer.encode(prompt + " " + text)
        logprob = sequence_logprob_draft(
            model=model,
            token_ids=torch.tensor(token_ids, device="cuda"),
            prompt_len=len(tokenizer.encode(prompt)),
        )

        print(f"Answer:  {text}")
        print(f"Logprob: {logprob.item():.4f}\n")

        rollout_logps.append(logprob)


    logps = torch.stack(rollout_logps)

    # The way we calculate the policy gradient loss
    # is by multiplying each rollouts sequence log probability by its advantage, 
    # and then taking the mean across rollouts and applying a negative sign.

    # we use .detach() on the advantages because they are treated as
    # fixed learning signals, preventing gradients from flowing back
    # throught the advantage computation.

    # %% [markdown]
    # policy gradient loss used in GRPO:
    # $$
    # \begin{aligned}
    # L_{PG} = -\frac{1}{N} \sum_{i=1}^{N} A_i \sum_{t=1}^{T_i} \log p_w \left( y_t^{(i)} \mid y_{<t}^{(i)}, x^{(i)} \right)
    # \end{aligned}
    # $$
    # $$
    # N denotes the number of rollouts.
    # 𝑦𝑡(𝑖), …, 𝑦𝑇ᵢ(𝑖) are the tokens of the i-th generated response of length 𝑇𝑖.
    # 𝑦<𝑡(𝑖) represents all previously generated tokens in that response.
    # 𝑥(𝑖) is the corresponding input prompt.
    # 𝐴𝑖 is the advantage of the full rollout.
    # $$

    # %%
    pg_loss = -(advantages.detach() * logps).mean()
    print(logps)
    print(pg_loss)