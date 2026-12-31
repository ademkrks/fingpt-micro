# fingpt-micro

From-scratch PyTorch implementation of a decoder-only transformer for point-in-time financial NLP, built with strict temporal leakage guards, KV-cache inference, and custom LoRA fine-tuning.

## Setup

```bash
pip install -e . --no-deps
pytest -v
ruff check src tests
```