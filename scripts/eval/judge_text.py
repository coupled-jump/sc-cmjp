#!/usr/bin/env python
"""Text quality of the generated reasoning/understanding (the paper's "Text Generation" columns).

Generative perplexity under GPT-2 Large and unigram entropy, following MDLM / ReMDM:

    python scripts/eval/judge_text.py --result_dir outputs/eval/edit \
        --benchmark data/ImgEdit/Benchmark/singleturn/singleturn.json

Writes <result_dir>/text_metrics.json.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import transformers


@torch.no_grad()
def generative_perplexity(texts, model_name, max_length=1024, batch_size=8, device="cuda"):
    """exp(mean NLL) under an AR LM; tokens after the first EOS are ignored."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name).eval().to(device)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    total_nll, total_tokens = 0.0, 0
    for i in range(0, len(texts), batch_size):
        ids, attn = enc["input_ids"][i:i + batch_size].to(device), enc["attention_mask"][i:i + batch_size].to(device)
        for s in range(0, ids.shape[1], max_length):
            x, m = ids[:, s:s + max_length], attn[:, s:s + max_length]
            logits = model(x, attention_mask=m).logits
            nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:], reduction="none")
            valid = m[:, 1:].bool()
            if tok.eos_token_id is not None:
                is_eos = x[:, 1:] == tok.eos_token_id
                valid &= ((is_eos.cumsum(-1) == 1) & is_eos) | ~is_eos
            total_nll += (nll * valid.float()).sum().item()
            total_tokens += valid.sum().item()
    return float(np.exp(total_nll / total_tokens)) if total_tokens else float("inf")


def unigram_entropy(texts, tokenizer_name, max_length=1024):
    tok = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
    out = []
    for t in texts:
        ids = tok.encode(t, truncation=True, max_length=max_length)
        if not ids:
            out.append(0.0)
            continue
        counts = torch.unique(torch.tensor(ids), return_counts=True)[1]
        out.append(torch.special.entr(counts.float() / counts.sum()).sum().item())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result_dir", required=True, help="folder with <key>.txt files from generate.py")
    p.add_argument("--benchmark", required=True, help="benchmark json/jsonl (defines the keys)")
    p.add_argument("--model", default="gpt2-large")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    if args.benchmark.endswith(".jsonl"):
        with open(args.benchmark, encoding="utf-8-sig") as f:
            keys = [os.path.splitext(os.path.basename(json.loads(l)["image_path"]))[0].replace("_input", "") for l in f if l.strip()]
    else:
        keys = list(json.load(open(args.benchmark)))
    texts = []
    for k in keys:
        path = os.path.join(args.result_dir, f"{k}.txt")
        if os.path.exists(path):
            t = open(path, encoding="utf-8").read().strip()
            if t:
                texts.append(t)
    print(f"{len(texts)}/{len(keys)} generated texts found")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ppl = generative_perplexity(texts, args.model, args.max_length, args.batch_size, device)
    ent = unigram_entropy(texts, args.model, args.max_length)
    res = {"gen_ppl": ppl, "entropy": float(np.mean(ent)), "entropy_std": float(np.std(ent)),
           "num_samples": len(texts), "model": args.model}
    json.dump(res, open(os.path.join(args.result_dir, "text_metrics.json"), "w"), indent=2)
    print(f"Gen. PPL ({args.model}): {ppl:.4f}   Entropy: {res['entropy']:.4f}")


if __name__ == "__main__":
    main()
