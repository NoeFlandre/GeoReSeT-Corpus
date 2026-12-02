"""Read-only audit of the Fused dataset against the corpus: each folder's rows and columns.

Reads parquet footers only; nothing is written anywhere.
"""

import collections

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

FUSED = "NoeFlandre/GeoReSeT-Corpus-Fused"
CORPUS = "NoeFlandre/GeoReSeT-Corpus"


def listing(api: HfApi, repo: str) -> list[tuple[str, int]]:
    files = api.list_repo_tree(repo, repo_type="dataset", recursive=True)
    return sorted((item.path, item.size) for item in files if hasattr(item, "size"))


def footer(fs: HfFileSystem, repo: str, path: str) -> tuple[int, list[str]]:
    with fs.open(f"datasets/{repo}/{path}", "rb") as f:
        parquet = pq.ParquetFile(f)
        return parquet.metadata.num_rows, parquet.schema_arrow.names


def folder_of(path: str) -> str:
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


def main() -> None:
    api, fs = HfApi(), HfFileSystem()
    fused, corpus = listing(api, FUSED), listing(api, CORPUS)
    print(f"FUSED {len(fused)} files, {sum(s for _, s in fused) / 1e9:.2f} GB")
    print(f"CORPUS {len(corpus)} files, {sum(s for _, s in corpus) / 1e9:.2f} GB")
    groups = collections.defaultdict(list)
    for path, _ in fused:
        if path.endswith(".parquet"):
            groups[folder_of(path)].append(path)
    for folder, paths in sorted(groups.items()):
        rows, columns = 0, None
        for path in paths:
            count, names = footer(fs, FUSED, path)
            rows += count
            columns = columns or names
        print(f"FUSED {folder}: {len(paths)} files, {rows:,} rows, columns {columns}")
    corpus_folders = collections.Counter(folder_of(p) for p, _ in corpus if p.endswith(".parquet"))
    print("CORPUS parquet folders:", dict(sorted(corpus_folders.items())))


if __name__ == "__main__":
    main()
