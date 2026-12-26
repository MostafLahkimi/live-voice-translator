#!/usr/bin/env python3
"""Build the OCJS-pruned NLLB variant for weak devices.

Usage: .venv/bin/python scripts/prune_nllb.py [rank_horizon]
Writes models/nllb-600m-ocjs/ (model.bin + pruned shared_vocabulary.txt
+ tokenizer files copied). Original model is untouched.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lvt import storage  # noqa: E402


def main():
    horizon = int(sys.argv[1]) if len(sys.argv) > 1 else 140000
    src = ROOT / "models" / "nllb-600m-int8"
    dst = ROOT / "models" / "nllb-600m-ocjs"
    dst.mkdir(exist_ok=True)
    # NB: split("\n") only — str.splitlines() also splits on unicode
    # whitespace characters that occur INSIDE tokens, shifting indices.
    vocab = (src / "shared_vocabulary.txt").read_text(
        encoding="utf-8").split("\n")
    if vocab and vocab[-1] == "":
        vocab.pop()
    corpus = storage.glossary_corpus_tokens(ROOT / "models",
                                            ROOT / "glossaries")
    keep = storage.select_tokens(vocab, horizon, corpus)
    # embedding has one row per vocab entry except the final dummy
    keep = [i for i in keep if i < 256206]
    model = storage.read_ct2(src / "model.bin")
    before = (src / "model.bin").stat().st_size
    storage.prune_embedding(model, keep)
    after = storage.write_ct2(model, dst / "model.bin")
    (dst / "shared_vocabulary.txt").write_text(
        "\n".join(vocab[i] for i in keep) + "\n", encoding="utf-8")
    for f in ("config.json", "sentencepiece.bpe.model",
              "special_tokens_map.json", "tokenizer_config.json"):
        shutil.copy(src / f, dst / f)
    print(f"vocab {len(vocab)} -> {len(keep)} tokens "
          f"(rank horizon {horizon}, corpus closure {len(corpus)})")
    print(f"model.bin {before/1e6:.1f} MB -> {after/1e6:.1f} MB "
          f"({after/before:.2f}x)")
    print("written:", dst)


if __name__ == "__main__":
    main()
