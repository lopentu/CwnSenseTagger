# Security policy

## Supported versions

Security fixes are released for the latest minor version of CwnSenseTagger 1.x.

## Reporting a vulnerability

Please do not report security issues in public issues. Use GitHub's
[private vulnerability reporting](https://github.com/lopentu/CwnSenseTagger/security/advisories/new)
instead. We aim to acknowledge reports within one week.

## Model and data files

CwnSenseTagger downloads model checkpoints from the Hugging Face Hub and Chinese Wordnet images
through CwnGraph. Checkpoints are loaded from safetensors where available. Local state dicts
passed as `pretrained_model_path` are loaded with `torch.load(weights_only=True)`, which is why
torch 2.6 or later is required. CwnGraph loads CWN images with Python's `pickle` module; load
images only from sources you trust.
