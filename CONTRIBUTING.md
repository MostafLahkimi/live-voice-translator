# Contributing

Thanks for helping improve Live Voice Translator.

## Setup

```bash
./scripts/install.sh          # models + Python environment (one-time download)
cd rust && cargo build --release && cd ..
```

## Before you open a pull request

- Run the tests: `cd rust && cargo test` and
  `.venv/bin/python -m pytest tests/`.
- Keep latency honest: if you change the pipeline, run
  `.venv/bin/python scripts/benchmark.py` and report before/after numbers.
- Never commit model binaries, virtual environments, build output, or
  secrets — `.gitignore` already covers them.
- Keep the privacy rule: all processing stays local, and the other party in
  a call must be told the translation is automated.

## Good first contributions

- Wire up a new target language (Argos model + Piper voice + `config.py`
  entry).
- Improve Arabic recognition or translation quality; report example
  sentences before/after.
- Reduce latency (streaming partial translation, faster models) with
  benchmark numbers.
- Documentation and translations of the README.
