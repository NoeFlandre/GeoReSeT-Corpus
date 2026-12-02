import polars as pl

from georeset.label import corpus


def test_write_shards_cuts_the_frame_into_numbered_files(tmp_path):
    ids = [f"{i:04d}" for i in range(25)]
    frame = pl.DataFrame({"text_sha256": ids, "text": [str(i) for i in range(25)]})
    paths = corpus.write_shards(frame, tmp_path / "work", size=10)
    assert [p.name for p in paths] == ["00000.parquet", "00001.parquet", "00002.parquet"]
    assert [pl.read_parquet(p).height for p in paths] == [10, 10, 5]
    assert pl.concat([pl.read_parquet(p) for p in paths]).equals(frame)
