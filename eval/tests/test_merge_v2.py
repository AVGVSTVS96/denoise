from types import SimpleNamespace
import numpy as np
import pytest
import torch

import burst
import merge


@pytest.mark.parametrize("level", [-1e-4, 0.0, 0.1, 1.0])
def test_identical(level):
    frames = torch.full((1, 2, 32, 32), level)
    total, count = merge.merged(frames, [[0, 0], [0, 0]])
    assert torch.equal(merge.mosaic(total, count), frames[:, 0])
    assert count.isfinite().all() and count.max() == 2


@pytest.mark.parametrize("ratio", [0.5, 2.0, -1.0])
def test_exposure(ratio):
    ref = torch.full((1, 1, 64, 64), 0.2)
    ref[:, :, 16:32, 16:32] = 1.0
    frames = torch.cat([ref, (ratio * ref).clamp(max=1)], 1)
    out = merge.mosaic(*merge.merged(frames, [[0.001, 1e-5]] * 2))
    assert torch.allclose(out[:, :12, :12], ref[:, 0, :12, :12], atol=1e-6)
    assert torch.isfinite(out).all()


def test_single():
    ref = torch.randn(2, 1, 36, 32)
    assert torch.equal(merge.mosaic(*merge.merged(ref, None)), ref[:, 0])


@pytest.mark.parametrize("count", [1, 2])
def test_own_routing(tmp_path, monkeypatch, count):
    model = SimpleNamespace(more=True)
    monkeypatch.setattr(burst.small_print, "trained", lambda _: model)
    raw = [np.random.default_rng(i).normal(0.1, 0.01 * (1 + i), (64, 64)).astype("float32") for i in range(count)]
    for i in range(count):
        (tmp_path / str(i)).touch()
    monkeypatch.setattr(burst.raw_pairs, "mosaic", lambda p: raw[int(p.name)] if hasattr(p, "name") else raw[0])
    monkeypatch.setattr(burst.raw_pairs, "match", lambda *args: (raw[0], None))
    monkeypatch.setattr(burst, "onto", lambda _, x: (x + 0.02, np.zeros(2)))
    calls = []

    def run(model, x, **kwargs):
        calls.append((x, kwargs))
        return x.reshape(-1, 64, 64)[0]

    monkeypatch.setattr(burst.train_raw, "denoise", run)
    monkeypatch.setattr(burst.bench_raw, "colour", lambda _: (np.ones(3), np.eye(3)))
    monkeypatch.setattr(burst.bench_raw, "develop", lambda x, *_: x[:, None].expand(-1, 3, -1, -1))
    monkeypatch.setattr(burst.small_print, "as_bytes", lambda _: np.zeros((64, 64, 3), np.uint8))
    burst.own("weights", tmp_path, "clean")
    many = [(x, k) for x, k in calls if x.ndim == 3]
    if count == 2:
        ((frames, kwargs),) = many
        np.testing.assert_array_equal(frames, np.stack(raw))
        assert set(kwargs) == {"levels"} and kwargs["levels"][0] != kwargs["levels"][1]
    else:
        assert not many


def test_scaled_variance_and_reference(monkeypatch):
    shot_read = torch.tensor([[0.002, 0.0001], [0.003, 0.0002]])
    first = torch.full((1, 1, 64, 64), 0.2)
    peer = first * 0.5
    peer[:, :, 16:32, 16:32] = 1.0
    original = merge.flows

    def check(frames, levels):
        torch.testing.assert_close(levels[0], shot_read * torch.tensor([[1, 1], [2, 4]]))
        assert torch.equal(frames[:, :1], first)
        return original(frames, levels)

    monkeypatch.setattr(merge, "flows", check)
    total, count = merge.merged(torch.cat([first, peer], 1), shot_read)
    assert torch.allclose(merge.mosaic(total, count)[:, 20:28, 20:28], first[:, 0, 20:28, 20:28])


def test_invalid_peer_weights():
    first = torch.full((1, 1, 64, 64), 0.2)
    peer = first.clone()
    peer[:, :, 16:32, 16:32] = float("nan")
    total, count = merge.merged(torch.cat([first, peer], 1), [[0.001, 1e-5]] * 2)
    assert torch.allclose(merge.mosaic(total, count), first[:, 0])
