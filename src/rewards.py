import torch
from utils import rollouts, raw_prompt
from inference import sequence_logprob_draft
from reasoning_from_scratch.ch03 import (
    extract_final_candidate,
    grade_answer,
    render_prompt,
)

if __package__:
    # Used by: python -m src.inference
    from .model import get_model_and_tokenizer
else:
    # Used by: python src/inference.py (including VS Code's Run button)
    from model import get_model_and_tokenizer


def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(
        answer_text, fallback=None
    )
    if not extracted:
        return 0.0
    correct = grade_answer(extracted, ground_truth)
    return float(correct)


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
