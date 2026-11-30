"""Trajectory rendering: token states, save/load round trip, frame generation."""

import numpy as np
from PIL import Image

from co2jump.viz import DEAD, MASK_TOKEN_ID, MASKED, NEW, PLAIN, REWRITTEN, Trajectory, TrajectoryRenderer, _token_states


def test_token_states():
    M = MASK_TOKEN_ID
    prev = np.array([M, M, 5, 6, 7])
    cur = np.array([M, 3, 5, M, 8])
    assert _token_states(cur, prev).tolist() == [MASKED, NEW, PLAIN, DEAD, REWRITTEN]


def _toy_traj(task="edit", steps=6):
    T, A = 20, 12
    traj = Trajectory(task, "Add a red balloon.", steps, T, T + 2, A, (0.25, 0.75), grid=(4, 4))
    final = np.arange(10, 10 + T + 2 + A)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(final))
    for s in range(steps + 1):
        ids = np.full_like(final, MASK_TOKEN_ID)
        k = int(len(final) * s / steps)
        ids[order[:k]] = final[order[:k]]
        traj.append(s, ids, np.arange(16) >= int(16 * s / steps), Image.new("RGB", (64, 64), (40 * s, 90, 140)))
    return traj


def test_save_load_and_render(tmp_path):
    traj = _toy_traj()
    traj.save(str(tmp_path / "t"), Image.new("RGB", (64, 64), "white"), extra={"answer": ""})
    loaded, src, meta = Trajectory.load(str(tmp_path / "t"))
    assert loaded.steps == traj.steps and meta["task"] == "edit"
    assert all((a == b).all() for a, b in zip(loaded.text_ids, traj.text_ids))
    frames, durs = TrajectoryRenderer(loaded, src, tokenizer=None).frames(max_frames=4)
    assert len(frames) == len(durs) >= 4
    assert len({f.size for f in frames}) == 1
