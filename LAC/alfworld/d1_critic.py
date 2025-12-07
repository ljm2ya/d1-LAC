import torch
import torch.nn.functional as F
from accelerate.utils import set_seed

def get_d1_critic_score(model, tokenizer, trajectory, mask_id=126336, cfg_scale=0.0, p_mask_prompt=0.15):
    """
    This function will take a d1 model, a tokenizer, and a trajectory,
    and return a single score representing the denoised reconstruction likelihood.
    """
    if not trajectory:
        return torch.tensor(0.0)

    # Tokenize the trajectory
    input_ids = tokenizer(trajectory, return_tensors="pt", padding=True, add_special_tokens=False).input_ids.to(model.device)
    seq_len = input_ids.shape[1]
    
    # For a single trajectory, there's no "prompt" vs "completion", so we treat the whole thing as a completion.
    prompt_length = 0
    logits_to_keep = seq_len
    prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=model.device)

    # Get a single mask seed
    mask_seed = torch.randint(0, 2**12, (1,)).item()

    # forward_process logic
    set_seed(mask_seed)
    t_p = torch.ones(1, device=input_ids.device) * p_mask_prompt
    random_matrix = torch.rand((1, seq_len), device=input_ids.device)
    is_mask = random_matrix < t_p.unsqueeze(1)
    perturbed_seq = torch.where(is_mask, mask_id, input_ids)

    # get_logits logic
    if cfg_scale > 0.0:
        un_batch = perturbed_seq.clone()
        # No prompt to mask for unconditional generation
        logits = model(torch.cat([perturbed_seq, un_batch])).logits
        logits, un_logits = torch.chunk(logits, 2, dim=0)
        logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
    else:
        logits = model(perturbed_seq).logits

    # Calculate cross-entropy loss
    completion_logits = logits[:, -logits_to_keep:, :]
    completion_targets = input_ids[:, -logits_to_keep:]
    flat_logits = completion_logits.reshape(-1, completion_logits.size(-1))
    flat_targets = completion_targets.reshape(-1)
    loss = F.cross_entropy(flat_logits, flat_targets, reduction="none")

    # Convert to log probabilities
    log_probs = -loss.view(1, logits_to_keep)
    
    # For a single score, we can take the mean of the log probabilities.
    score = log_probs.mean()

    return score