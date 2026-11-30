"""CPU smoke tests for the CO₂Jump sampler, sequence layouts and grounding parser.

    pytest -q tests
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from co2jump import TASKS, CO2JumpConfig, co2jump_sample, draw_boxes, parse_scene_graph
from co2jump.sampler import MASK_TOKEN_ID, SCHEDULES, _unmask_schedule, percentile_rank
from co2jump.tasks import BOA_TOKEN_ID, BOT_TOKEN_ID, EOA_TOKEN_ID, EOT_TOKEN_ID, build_joint_sequence
from co2jump.image_utils import BOI_TOKEN_ID, EOI_TOKEN_ID

TEXT_V, CODEBOOK = 64, 32  # tiny vocabularies for the toy model


class ToyMDM(torch.nn.Module):
    """Stand-in for LLaDAForMultiModalGeneration: random but deterministic logits + hidden states."""

    def __init__(self, d=16):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(997, d)
        self.pos = torch.nn.Embedding(4096, d)
        self.head = torch.nn.Linear(d, TEXT_V + CODEBOOK)

    def forward(self, ids, infer=True, use_cache=False):
        h = self.emb(ids % 997) + self.pos(torch.arange(ids.shape[1]))[None]
        return SimpleNamespace(logits=self.head(torch.tanh(h)) * 3.0, hidden_states=(h,))


def small_task(name, thinking=12, answer=10):
    return dataclasses.replace(TASKS[name], thinking_len=thinking, answer_len=answer)


def run(config, task="edit", seed=0, callback=None):
    spec = small_task(task)
    ids, layout = build_joint_sequence([1, 2, 3, 4, 5], spec, num_image_tokens=16, grid_h=4, grid_w=4)
    ids = torch.tensor(ids)[None]
    uncond = torch.tensor([7, 7, 7])[None]
    out = co2jump_sample(ToyMDM(), ids, layout, config, uncond_text_ids=uncond, uncond_image_ids=uncond,
                         generator=torch.Generator().manual_seed(seed), step_callback=callback,
                         text_vocab_size=TEXT_V, codebook_size=CODEBOOK, progress=False)
    return out, layout


@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_unmask_schedule_reveals_everything(schedule):
    for total, steps in [(1, 4), (37, 8), (1024, 128)]:
        quota = _unmask_schedule(total, steps, SCHEDULES[schedule])
        assert len(quota) == steps and sum(quota) == total and min(quota) >= 0


def test_percentile_rank_is_monotone_in_unit_interval():
    x = torch.tensor([[0.3, 0.1, 0.9, 0.5]])
    r = percentile_rank(x)
    assert torch.all((r >= 0) & (r <= 1))
    assert torch.equal(torch.argsort(r), torch.argsort(x))


@pytest.mark.parametrize("task", list(TASKS))
def test_joint_layout_special_tokens(task):
    spec = small_task(task)
    ids, L = build_joint_sequence([9, 9, 9], spec, num_image_tokens=16, grid_h=4, grid_w=4)
    assert ids[L.thinking_start - 1] == BOT_TOKEN_ID and ids[L.thinking_end] == EOT_TOKEN_ID
    assert ids[L.text_start - 1] == BOA_TOKEN_ID and ids[L.text_end] == EOA_TOKEN_ID
    assert ids[L.image_start - 1] == BOI_TOKEN_ID and ids[-1] == EOI_TOKEN_ID
    assert ids.count(MASK_TOKEN_ID) == spec.thinking_len + spec.answer_len + 16


@pytest.mark.parametrize("coupling,self_correction,sampling", [
    (True, True, "gumbel"), (False, True, "gumbel"), (True, False, "multinomial"), (False, False, "gumbel"),
])
def test_sampler_fills_every_position(coupling, self_correction, sampling):
    cfg = CO2JumpConfig(num_steps=8, coupling=coupling, self_correction=self_correction, image_sampling=sampling)
    out, L = run(cfg)
    assert not (out.token_ids[0, L.thinking_start:L.text_end] == MASK_TOKEN_ID).any()
    assert len(out.image_tokens) == 16 and all(0 <= c < CODEBOOK for c in out.image_tokens)


def test_sampler_is_deterministic_given_seed():
    cfg = CO2JumpConfig(num_steps=8)
    a, _ = run(cfg, seed=3)
    b, _ = run(cfg, seed=3)
    assert torch.equal(a.token_ids, b.token_ids)


def _death_events(cfg):
    """Count committed tokens that get re-masked between consecutive steps (death jumps)."""
    prev, deaths = None, 0

    def cb(payload):
        nonlocal prev, deaths
        masked = torch.tensor([c == 5442 for c in payload["image_vq_tokens"]])  # VIZ_MASK_CODE marks masks
        if prev is not None:
            deaths += int((~prev & masked).sum())
        prev = masked

    run(cfg, callback=cb)
    return deaths


def test_self_correction_remasks_only_when_enabled():
    on = CO2JumpConfig(num_steps=16, remasking_ratio_image=0.5, correction_start=0.0, correction_end=1.0)
    off = dataclasses.replace(on, self_correction=False)
    assert _death_events(on) > 0
    assert _death_events(off) == 0


def test_scene_graph_parser_and_drawing():
    answer = (
        "SOURCE IMAGE ANALYSIS:\n"
        "sky (overcast, grey) [0]: [0, 0, 1000, 140]\n"
        "TARGET IMAGE ANALYSIS:\n"
        "sky (overcast, grey) [0]: [0, 0, 1000, 140]\n"
        "person (walking, blue shirt) [0]: [790, 305, 940, 745]\n"
    )
    boxes = parse_scene_graph(answer)
    assert [b.name for b in boxes["source"]] == ["sky"]
    assert [b.name for b in boxes["target"]] == ["sky", "person"]
    img = draw_boxes(Image.new("RGB", (512, 512), "white"), boxes["target"])
    assert img.size == (512, 512)
