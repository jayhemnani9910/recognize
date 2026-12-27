# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.2.0] - 2026-12-27

### Added
- `recognize`, one command: give it photos or folders and one or more words, get marked pictures, masks, scores and boxes, as JSON and CSV. It reads iPhone HEIC photos too. It runs on an NVIDIA GPU or on the CPU, through Hugging Face transformers.
- A stopped run goes on when the same command is given again.
- `pyproject.toml`, so `pip install .` works.
- CI also runs the tests and checks the install on two Python versions.
- Tests that run the command on CPU against a fake SAM 3, so contributors can check changes without a GPU or the gated weights.

### Changed
- Half precision on NVIDIA cards that support it, about three times as fast.
- README rewritten around the `recognize` command, with tested install lines and the gated-weights requirement.

### Fixed
- Photos with a rotation tag, like most phone photos, were processed sideways.

### Removed
- `run_sam3_image.py`, `viz_sam3_image.py`, the `sam3` submodule and the files in `models/facebook-sam3/`. The `recognize` command does their job.

## [0.1.0] - 2026-11-06

### Added
- `run_sam3_image.py`: runs SAM 3 on `data/image.jpeg` with the prompt "person" and prints the mask count and box shape.
- `viz_sam3_image.py`: overlays the masks on the image and saves `data/output_masks.png`.
- `sam3` as a git submodule of facebookresearch/sam3.
- Config, tokenizer files and license from the facebook/sam3 Hugging Face repo under `models/facebook-sam3/`.
- CI: ruff lint and format checks, plus an install and import check.
- CONTRIBUTING.md, issue templates and a PR template.

### Changed
- README rewritten with a tested install line, the GPU and gated-weights requirements, and how the scripts work.
- `.gitignore` now ignores every `.env*` file except `.env.example`.

### Fixed
- Imports sorted and the two scripts formatted with ruff.

### Removed
- The GitHub Pages workflow, which never succeeded.
