# Contributing

## Setup

You need Python 3.10 or newer.

```
git clone https://github.com/jayhemnani9910/recognize
cd recognize
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest ruff==0.17.7
```

To run the real model you also need access to the gated [facebook/sam3](https://huggingface.co/facebook/sam3) weights (`hf auth login` after you're approved). You don't need them, or a GPU, to work on the code and run the tests.

The two `*_sam3_image.py` scripts need Linux, an NVIDIA GPU and the `sam3` submodule. The README has their install line.

## Checks

CI runs these. Run the same locally:

```
ruff check .
ruff format --check .
pytest
```

The tests swap SAM 3 for a fake that returns fixed masks. One test runs the real transformers class, shrunk and with random weights, to catch changes in the library.

If you change what gets found or drawn and can run the real model, run it on a few photos and say in the PR what you saw.

## Style

`recognize.py` is one file and stays small. Let `ruff format` handle formatting. Don't commit images, weights or anything under `data/`.

## Branches and PRs

Branch off `master`, keep one change per PR, and fill in the PR template. CI has to pass before I merge.

## Bugs

Open an issue with the bug template: the command you ran, what you expected, what happened (full traceback), your GPU, OS, Python and PyTorch versions.

I try to reply to issues within a few days.
