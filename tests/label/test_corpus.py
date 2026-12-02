import polars as pl

from georeset.label import corpus
from georeset.label.text import sha256_text


def test_distinct_texts_keeps_each_text_once_across_files(tmp_path):
    first, second = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pl.DataFrame({"text": ["x", "y", "x"]}).write_parquet(first)
    pl.DataFrame({"text": ["y", "z"]}).write_parquet(second)
    out = corpus.distinct_texts([first, second])
    assert sorted(out["text"].to_list()) == ["x", "y", "z"]
    assert out["text_sha256"].to_list() == sorted(sha256_text(t) for t in out["text"].to_list())


def test_write_shards_cuts_the_frame_into_numbered_files(tmp_path):
    ids = [f"{i:04d}" for i in range(25)]
    frame = pl.DataFrame({"text_sha256": ids, "text": [str(i) for i in range(25)]})
    paths = corpus.write_shards(frame, tmp_path / "work", size=10)
    assert [p.name for p in paths] == ["00000.parquet", "00001.parquet", "00002.parquet"]
    assert [pl.read_parquet(p).height for p in paths] == [10, 10, 5]
    assert pl.concat([pl.read_parquet(p) for p in paths]).equals(frame)
