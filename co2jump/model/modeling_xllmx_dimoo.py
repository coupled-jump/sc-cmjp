import functools
import logging
import math
from typing import List, Dict, Tuple, Optional
import torch.nn.functional as F
import torch
from torch import nn
# from transformers import AutoTokenizer, AutoConfig
from .modeling_llada import LLaDAModelLM
from .configuration_llada import LLaDAConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

__all__ = ["LLaDAForMultiModalGeneration"]


def create_attention_mask(original_lengths, max_tokens, device):
    batch_size = len(original_lengths)
    attention_mask = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    for i, length in enumerate(original_lengths):
        attention_mask[i, :length] = 1
    return attention_mask


class LLaDAForMultiModalGeneration(LLaDAModelLM):
    config_class = LLaDAConfig
    base_model_prefix = "model"
    
    IMAGE_START_TOKEN = 126349
    IMAGE_END_TOKEN = 126350
    ANSWER_START_TOKEN = 126354
    ANSWER_END_TOKEN = 126355
    BREAKLINE_TOKEN = 126084
    MASK_TOKEN = 126336
    PAD_TOKEN = 126339
    USER_END_TOKEN = 126335 
    THINKING_START_TOKEN = 126352
    IMAGE_VOCAB_START = 126356  # First VQ code token; text tokens in [0, 126355], image in [126356, 134547]
    
    def __init__(self, config: LLaDAConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._debug_step = 0
        self.cross_modal_lambda = 0.1  # Weight for cross-modal consistency loss
        # EMA-normalized gradient balance: slow-moving denominators prevent the
        # destabilizing feedback loop of per-step L/L.detach().
        self._ema_text_loss = None  # initialized on first forward
        self._ema_image_loss = None
        self._ema_global_loss = None
        self._ema_decay = 0.99



    def forward(
        self, 
        input_ids=None, 
        labels=None, 
        infer=False, 
        use_cache=False, 
        return_dict=False,
        compute_separate_losses=True,
        t=None,
        text_coeff=1.0,
        image_coeff=1.0,
        use_grad_balance=True,
        use_infonce=True,
    ):
        if infer:
            input_ids = input_ids.tolist()
        
        max_tokens = max([len(_) for _ in input_ids])
        original_lengths = [len(example) for example in input_ids]
        input_ids = [example + [0] * (max_tokens - len(example)) for example in input_ids]
        input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
        
        attention_mask = create_attention_mask(original_lengths, max_tokens, self.device)
        attention_bias = (attention_mask[:, :, None] & attention_mask[:, None, :]).bool().unsqueeze(1)
        
        output = LLaDAModelLM.forward(
            self, 
            input_ids=input_ids, 
            attention_bias=attention_bias, 
            use_cache=use_cache,
            output_hidden_states=True,
        )
        
        if infer:
            return output
        
        if labels is None:
            if return_dict:
                return {'logits': output.logits}
            else:
                return output.logits
        
        labels = [label + [-100] * (max_tokens - len(label)) for label in labels]
        labels = torch.tensor(labels, dtype=torch.int64, device=self.device)
        
        logits = output.logits
        batch_size = logits.shape[0]

        valid_labels = labels[labels != -100]
        if valid_labels.numel() > 0:
            max_label = valid_labels.max().item()
            min_label = valid_labels.min().item()
            n_classes = logits.shape[-1]
            if max_label >= n_classes or min_label < 0:
                bad = valid_labels[(valid_labels >= n_classes) | (valid_labels < 0)]
                print(f"ERROR: labels out of range! n_classes={n_classes}, "
                    f"min={min_label}, max={max_label}, bad values={bad.unique().tolist()}")

        unscaled_loss = F.cross_entropy(
            logits.contiguous().view(-1, logits.shape[-1]),
            labels.contiguous().view(-1),
            ignore_index=-100,
            reduction='none'
        ).view(batch_size, -1)

        valid_mask = (labels != -100)

        # Promote shared timestep t to a tensor up-front so the global CE
        # below can reuse the same 1/t ELBO weighting as the per-modality
        # losses (without t_weight, global_ce_loss would not track the
        # noise schedule and would dominate at small mask ratios).
        if t is not None:
            if not isinstance(t, torch.Tensor):
                t = torch.tensor(list(t), dtype=torch.float32, device=self.device)
            else:
                t = t.to(device=self.device, dtype=torch.float32)

        # Per-sample global CE: average over valid tokens within the sample,
        # scale by 1/t, then mean across the batch. Matches the per-sample
        # 1/t weighting applied to text_loss / image_loss below.
        per_sample_global = []
        for b in range(batch_size):
            mask_b = valid_mask[b]
            if mask_b.any():
                loss_b = unscaled_loss[b][mask_b].mean()
                t_weight_b = (1.0 / t[b].clamp(min=0.01)) if t is not None else 1.0
                per_sample_global.append(loss_b * t_weight_b)
        if per_sample_global:
            global_ce_loss = torch.stack(per_sample_global).mean()
        else:
            global_ce_loss = torch.tensor(0.0, device=self.device)
        
        if compute_separate_losses:
            self._debug_step += 1
            debug_this_step = (self._debug_step <= 3)

            hidden_states_last = output.hidden_states[-1]  # [B, seq_len, D]
            # `t` was already promoted to a tensor above (so global_ce_loss
            # could use it) — no need to re-do it here.

            text_losses_per_sample = []
            image_losses_per_sample = []
            text_losses_per_sample_base = []
            image_losses_per_sample_base = []
            text_pools = []
            image_pools = []
            
            for b in range(batch_size):
                seq = input_ids[b]
                
                # Build text/image region masks for this sample
                text_region = torch.zeros(max_tokens, dtype=torch.bool, device=self.device)
                image_region = torch.zeros(max_tokens, dtype=torch.bool, device=self.device)
                
                # Find the start of the generation region
                thinking_pos = (seq == self.THINKING_START_TOKEN).nonzero(as_tuple=True)[-1]
                answer_pos = (seq == self.ANSWER_START_TOKEN).nonzero(as_tuple=True)[-1]
                user_end_pos = (seq == self.USER_END_TOKEN).nonzero(as_tuple=True)[-1]

                if debug_this_step and b == 0:
                    print(f"  [sample {b}] seq_len={original_lengths[b]}, max_tokens={max_tokens}")
                    print(f"  [sample {b}] thinking_pos={thinking_pos.tolist()}, answer_pos={answer_pos.tolist()}")
                    print(f"  [sample {b}] valid_mask count={valid_mask[b].sum().item()}")
                    # Show a short window of tokens around expected delimiters
                    seq_list = seq[:original_lengths[b]].tolist()
                    label_list = labels[b, :original_lengths[b]].tolist()
                    print(f"  [sample {b}] first 20 tokens: {seq_list[:20]}")
                    print(f"  [sample {b}] last 20 tokens: {seq_list[-20:]}")
                    print(f"  [sample {b}] first 20 labels: {label_list[:20]}")
                    print(f"  [sample {b}] last 20 labels: {label_list[-20:]}")
                
                if len(answer_pos) == 0 and len(thinking_pos) == 0:
                    if debug_this_step:
                        print(f"  [sample {b}] SKIP: no <answer> or <thinking> found")
                    # continue

                # if len(answer_pos) == 0 and len(thinking_pos) == 0:
                #     # Fallback: classify by label token ID range
                #     valid_b = valid_mask[b]
                #     if valid_b.any():
                #         lab = labels[b]
                #         text_region = valid_b & (lab >= 0) & (lab < self.IMAGE_VOCAB_START)
                #         image_region = valid_b & (lab >= self.IMAGE_VOCAB_START)
                #         if debug_this_step:
                #             print(f"  [sample {b}] FALLBACK: text={text_region.sum().item()}, image={image_region.sum().item()}")
                #     else:
                #         if debug_this_step:
                #             print(f"  [sample {b}] SKIP: no valid labels")
                #         continue
                
                # Region starts at <thinking> if present, else <answer>
                has_text_region = len(thinking_pos) > 0 or len(answer_pos) > 0

                if len(thinking_pos) > 0:
                    region_start = thinking_pos[-1].item()
                elif len(answer_pos) > 0:
                    region_start = answer_pos[-1].item()
                else:
                    region_start = (seq == self.IMAGE_START_TOKEN).nonzero(as_tuple=True)[-1][-1].item() - 1 # if no <thinking> or <answer>, start from end of user input (expecting text-only generation)
                
                # Find <IMAGE> anywhere after region_start (not bounded by </answer>)
                # Layout variants:
                #   Unified:  [<thinking>] text... [<answer>] text... padding... [<IMAGE>] image [</IMAGE>]
                #   T2I/I2I:  [<answer>] [<IMAGE>] image [</IMAGE>] [</answer>]
                #   Text-only: [<answer>] text... padding...
                img_starts = (seq == self.IMAGE_START_TOKEN).nonzero(as_tuple=True)[-1] # all <IMAGE> positions
                img_starts_after = img_starts[img_starts > region_start] # only consider those after region_start
                
                if len(img_starts_after) > 0:
                    is_pos = img_starts_after[-1].item()
                    img_ends = (seq == self.IMAGE_END_TOKEN).nonzero(as_tuple=True)[-1]
                    img_ends_after = img_ends[img_ends > is_pos]
                    ie_pos = img_ends_after[-1].item() if len(img_ends_after) > 0 else original_lengths[b]
                    
                    # Text: from region_start+1 up to <IMAGE>
                    # (standalone delimiters like <answer> have label=-100, excluded by valid_mask)
                    if has_text_region:
                        text_region[region_start+1:is_pos] = True
                    
                    # Image: from <IMAGE>+1 to </IMAGE>, excluding breaklines
                    image_region[is_pos+1:ie_pos] = (seq[is_pos+1:ie_pos] != self.BREAKLINE_TOKEN)
                    
                    if debug_this_step and b == 0:
                        print(f"  [sample {b}] HAS IMAGE: region_start={region_start}, is_pos={is_pos}, ie_pos={ie_pos}")
                        print(f"  [sample {b}] text_region count={text_region.sum().item()}, image_region count={image_region.sum().item()}")
                else:
                    # Text only (no image in answer region)
                    text_region[region_start+1:original_lengths[b]] = True
                    if debug_this_step and b == 0:
                        print(f"  [sample {b}] TEXT ONLY: region_start={region_start}, region_end={original_lengths[b]}")
                        print(f"  [sample {b}] text_region count={text_region.sum().item()}")
                
                # Intersect with valid labels (only masked positions contribute to loss)
                text_valid = text_region & valid_mask[b]
                image_valid = image_region & valid_mask[b]
                
                if debug_this_step and b == 0:
                    print(f"  [sample {b}] text_valid count={text_valid.sum().item()}, image_valid count={image_valid.sum().item()}")
                
                # Per-sample 1/t weighting (ELBO correction)
                t_weight = (1.0 / t[b].clamp(min=0.01)) if t is not None else 1.0
                
                if text_valid.any():
                    # Modality-constrained CE: only text vocab [0, 126355]
                    text_logits_b = logits[b, text_valid, :self.IMAGE_VOCAB_START]
                    text_labels_b = labels[b, text_valid]
                    sample_text_loss_base = F.cross_entropy(text_logits_b, text_labels_b)
                    sample_text_loss = sample_text_loss_base * t_weight
                    text_losses_per_sample.append(sample_text_loss)
                    text_losses_per_sample_base.append(sample_text_loss_base)
                
                if image_valid.any():
                    # Modality-constrained CE: only image vocab [126356, 134547] → remap to [0, 8191]
                    image_logits_b = logits[b, image_valid, self.IMAGE_VOCAB_START:]
                    image_labels_b = labels[b, image_valid] - self.IMAGE_VOCAB_START
                    sample_image_loss_base = F.cross_entropy(image_logits_b, image_labels_b)
                    sample_image_loss = sample_image_loss_base * t_weight
                    image_losses_per_sample.append(sample_image_loss)
                    image_losses_per_sample_base.append(sample_image_loss_base)
                
                # Pool hidden states for cross-modal consistency (only joint samples)
                if text_valid.any() and image_valid.any():
                    text_pools.append(hidden_states_last[b, text_valid].mean(dim=0))
                    image_pools.append(hidden_states_last[b, image_valid].mean(dim=0))
            
            # Aggregate per-modality losses
            has_text = len(text_losses_per_sample) > 0
            has_image = len(image_losses_per_sample) > 0
            
            text_loss = torch.stack(text_losses_per_sample).mean() if has_text else torch.tensor(0.0, device=self.device)
            image_loss = torch.stack(image_losses_per_sample).mean() if has_image else torch.tensor(0.0, device=self.device)
            text_loss_base = torch.stack(text_losses_per_sample_base).mean() if has_text else torch.tensor(0.0, device=self.device)
            image_loss_base = torch.stack(image_losses_per_sample_base).mean() if has_image else torch.tensor(0.0, device=self.device)
            
            # === Modality-Balanced Gradient Weighting (EMA-normalized) ===
            # Problem with per-step L/L.detach(): as image_loss rises, the
            # denominator grows, REDUCING gradient signal → loss rises further
            # (destabilizing feedback loop). Text enjoys the opposite virtuous
            # cycle. Fix: normalize by slow-moving EMA so the denominator doesn't
            # chase step-by-step noise. The EMA updates at 0.99 decay, so the
            # normalization target lags ~100 steps behind — enough to be stable.
            if has_text and has_image:
                if use_grad_balance:

                    # tl = text_loss.detach().item()
                    # il = image_loss.detach().item()
                    # ce = global_ce_loss.detach().item()
                    # if self._ema_text_loss is None:
                    #     self._ema_text_loss = tl
                    #     self._ema_image_loss = il
                    #     self._ema_global_loss = ce
                    # else:
                    #     self._ema_text_loss = self._ema_decay * self._ema_text_loss + (1 - self._ema_decay) * tl
                    #     self._ema_image_loss = self._ema_decay * self._ema_image_loss + (1 - self._ema_decay) * il
                    #     self._ema_global_loss = self._ema_decay * self._ema_global_loss + (1 - self._ema_decay) * ce

                    # weighted_loss = (text_loss / max(self._ema_text_loss, 1e-4) +
                    #                 image_loss / max(self._ema_image_loss, 1e-4) +
                    #                 0.3 * global_ce_loss / max(self._ema_global_loss, 1e-4))

                    # try 3 losses: normalized loss + interleave loss
                    # weighted_loss = text_loss + image_loss + global_ce_loss

                    # weighted_loss = 0.5 * text_loss / text_loss.detach().clamp(min=1e-4) + 0.5 * image_loss / image_loss.detach().clamp(min=1e-4) + global_ce_loss / global_ce_loss.detach().clamp(min=1e-4)
                    # weighted_loss = text_loss + image_loss + global_ce_loss
                    weighted_loss = text_loss / text_loss.detach().clamp(min=1e-4) + image_loss / image_loss.detach().clamp(min=1e-4) + 0.5 * global_ce_loss / global_ce_loss.detach().clamp(min=1e-4)

                else:
                    weighted_loss = global_ce_loss
            elif has_text:
                weighted_loss = text_loss
            elif has_image:
                weighted_loss = image_loss
            else:
                weighted_loss = global_ce_loss
            
            # === Cross-Modal Consistency Regularization (InfoNCE) ===
            # Raw hidden states, image side detached so only text aligns to image.
            # Computed in float32 to avoid bf16 precision issues under autocast.
            if use_infonce and len(text_pools) > 1:
                with torch.cuda.amp.autocast(enabled=False):
                    text_stack = F.normalize(torch.stack(text_pools).float(), dim=-1)
                    image_stack = F.normalize(torch.stack(image_pools).detach().float(), dim=-1) # let's detach here to prevent any chance of backprop through image features, even via the normalization
                    tau = 0.07
                    sim = (text_stack @ image_stack.T / tau).clamp(-100, 100)
                    targets = torch.arange(len(text_pools), device=self.device)
                    cross_modal_loss = (F.cross_entropy(sim, targets) +
                                        F.cross_entropy(sim.T, targets)) * 0.5
            elif use_infonce and len(text_pools) == 1:
                with torch.cuda.amp.autocast(enabled=False):
                    text_stack = F.normalize(torch.stack(text_pools).float(), dim=-1)
                    image_stack = F.normalize(torch.stack(image_pools).detach().float(), dim=-1)
                    cross_modal_loss = (1.0 - (text_stack * image_stack).sum(dim=-1)).mean()
            else:
                cross_modal_loss = torch.tensor(0.0, device=self.device)

            if not use_grad_balance and not use_infonce:
                combined_loss = global_ce_loss
            elif use_grad_balance and not use_infonce:
                combined_loss = weighted_loss
            else:            
                combined_loss = weighted_loss + self.cross_modal_lambda * cross_modal_loss
            
            # In baseline mode (no grad_balance, no infonce), use interleave_loss
            # for backprop. The separate losses above are still computed for logging.
            
            if debug_this_step:
                print(f"\n{'='*80}")
                print(f"DEBUG Step {self._debug_step}")
                print(f"text_loss={text_loss.item():.4f}, image_loss={image_loss.item():.4f}")
                print(f"text_loss_base={text_loss_base.item():.4f}, image_loss_base={image_loss_base.item():.4f}")
                print(f"cross_modal_loss={cross_modal_loss.item():.4f}")
                print(f"weighted_loss={weighted_loss.item():.4f}, combined_loss={combined_loss.item():.4f}")
                print(f"interleave_loss(ref)={global_ce_loss.item():.4f}")
                if t is not None:
                    print(f"t (mask_ratios): {t.tolist()}")
                print(f"{'='*80}\n")
            
            if return_dict:
                return {
                    'logits': logits,
                    'total_loss': combined_loss,
                    'interleave_loss': unscaled_loss[valid_mask].mean(),  # for logging/debugging only; not used for backprop
                    'text_loss': text_loss,
                    'image_loss': image_loss,
                    'text_loss_base': text_loss_base,
                    'image_loss_base': image_loss_base,
                    'cross_modal_loss': cross_modal_loss,
                    'labels': labels,
                }
            else:
                return combined_loss, {
                    'total_loss': combined_loss,
                    'text_loss': text_loss,
                    'image_loss': image_loss,
                    'text_loss_base': text_loss_base,
                    'image_loss_base': image_loss_base,
                    'cross_modal_loss': cross_modal_loss,
                    'interleave_loss': unscaled_loss[valid_mask].mean(),  # for logging/debugging only; not used for backprop
                }
        else:
            if return_dict:
                return {'logits': logits, 'total_loss': global_ce_loss, 'labels': labels}
            else:
                return global_ce_loss
    
    def get_fsdp_wrap_module_list(self) -> List:
        modules = [*list(self.model.transformer.blocks), self.model.transformer.ff_out]
        return modules


    def get_checkpointing_wrap_module_list(self) -> List:
        return list(self.model.transformer.blocks)