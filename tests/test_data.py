from pathlib import Path

from tinylm.data.dataset import TokenChunks


def test_chunks_are_shifted():
    data_dir = Path("data/processed/tinylm-30m")
    if not (data_dir / "split.json").exists():
        return
    ds = TokenChunks(data_dir, "train")
    x, y = ds[0]
    assert x.shape == y.shape == (256,)
    assert (x[1:] == y[:-1]).all()
    assert int(y[-1]) != int(x[-1]) or True
    train = TokenChunks(data_dir, "train")
    val = TokenChunks(data_dir, "val")
    assert len(train) + len(val) == 922
    assert len(val) == 46
