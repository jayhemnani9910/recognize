# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `run_sam3_image.py`: runs SAM 3 on `data/image.jpeg` with the prompt "person" and prints the mask count and box shape.
- `viz_sam3_image.py`: overlays the masks on the image and saves `data/output_masks.png`.
- `sam3` as a git submodule of facebookresearch/sam3.
- Config, tokenizer files and license from the facebook/sam3 Hugging Face repo under `models/facebook-sam3/`.
- CI: ruff lint and format checks, plus an install and import check.
- Tests that run both scripts on CPU against a fake SAM 3, so contributors can check changes without a GPU or the gated weights.
- CONTRIBUTING.md, issue templates and a PR template.
- `--image` and `--prompt` options on both scripts.
- `run_sam3_image.py` prints the score and box of each detection.
- `viz_sam3_image.py` draws each box and score next to its mask.
- `run_sam3_transformers.py`: the same detection through Hugging Face transformers, which also runs on CPU.

### Changed
- README rewritten with a tested install line, the GPU and gated-weights requirements, and how the scripts work.
- `.gitignore` now ignores every `.env*` file except `.env.example`.

### Fixed
- Both scripts pass `device` to `Sam3Processor`.
- `viz_sam3_image.py` creates `data/` if it is missing.
- Imports sorted and the two scripts formatted with ruff.
- `viz_sam3_image.py` colored the whole image for every mask, which hid the photo. It now colors only the masked pixels, one color per mask.
- `viz_sam3_image.py` saved a 640x480 figure with white margins. It now saves the overlay at the image's own size.

### Removed
- The GitHub Pages workflow, which never succeeded.
