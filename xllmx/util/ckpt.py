import json
import logging
import os
import shutil
from typing import Dict, Optional
import re
import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

logger = logging.getLogger(__name__)


def split_ckpt_str_into_epoch_iter(ckpt_str: str):
    """Parse checkpoint folder names: ``epoch{E}``, ``epoch{E}-iter{I}`` or ``iter{I}``."""
    epoch, iteration = None, None
    for part in ckpt_str.split("-"):
        if part.startswith("epoch"):
            epoch = int(part[len("epoch"):])
        elif part.startswith("iter"):
            iteration = int(part[len("iter"):])
    return epoch, iteration


def remove_early_ckpts(out_dir, max_keep=2):
    """Keep only the ``max_keep`` most recent ``epoch*`` / ``iter*`` checkpoint folders."""
    if max_keep <= 0:
        return

    def ckpt_sort_key(name):
        epoch, iteration = split_ckpt_str_into_epoch_iter(name)
        return (epoch if epoch is not None else -1, iteration if iteration is not None else float("inf"))

    existing = [d for d in os.listdir(out_dir) if re.fullmatch(r"(epoch\d+(-iter\d+)?|iter\d+)", d)]
    existing = sorted(existing, key=lambda d: os.path.getmtime(os.path.join(out_dir, d)), reverse=True)
    for dir_to_remove in existing[max_keep:]:
        dir_to_remove = os.path.join(out_dir, dir_to_remove)
        shutil.rmtree(dir_to_remove, ignore_errors=True)
        logger.info(f"Deleted {dir_to_remove}")


def save(
    output_dir,
    is_main_process,
    model: FSDP,
    optimizer: Optional[torch.optim.Optimizer] = None,
    tokenizer=None,
    args=None,
    epoch=None,
    iteration=None,
    additional_rank_common: Optional[Dict] = None,
    additional_rank_specific: Optional[Dict] = None,
    max_keep=2,
):
    save_name = f"epoch{epoch}"
    if iteration is not None:
        save_name = f"iter{iteration}"
    save_dir = os.path.join(output_dir, save_name)
    os.makedirs(save_dir, exist_ok=True)

    # save model
    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
    ):
        # run saving in separate functions to save memory
        def _save_model():
            save_dtype = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "tf32": torch.float,
            }[
                args.precision
            ]  # todo make saving precision optional
            if getattr(args, "only_save_trainable", False):
                model_trainable_params = model.get_trainable_params()
                model_trainable_params = [
                    ".".join([_ for _ in key.split(".") if not _.startswith("_")])
                    for key in model_trainable_params.keys()
                ]
                consolidated_model_state_dict = {
                    key: val.to(save_dtype) for key, val in model.state_dict().items() if key in model_trainable_params
                }
            else:
                consolidated_model_state_dict = {key: val.to(save_dtype) for key, val in model.state_dict().items()}

            if is_main_process:
                model.save_pretrained(save_dir, state_dict=consolidated_model_state_dict)

        _save_model()
        logger.info("model saved")

    if not is_main_process:
        dist.barrier()
        return

    # =========The followings are for main process only=========
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        # Make every checkpoint self-contained (loadable by `CO2JumpPipeline.from_pretrained`).
        tokenizer.save_pretrained(save_dir)
        logger.info("tokenizer saved")
    else:
        logger.info("tokenizer is None, skip saving")

    if args is not None:
        with open(os.path.join(save_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        logger.info("args saved")
    else:
        logger.info("args is None, skip saving")

    if additional_rank_common is not None:
        torch.save(additional_rank_common, os.path.join(save_dir, "additional_rank_common.pth"))
        logger.info(f"additional_resources {list(additional_rank_common.keys())} saved")

    remove_early_ckpts(output_dir, max_keep=max_keep)

    dist.barrier()
    return
