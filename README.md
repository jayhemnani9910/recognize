# recognize

[![CI](https://github.com/jayhemnani9910/recognize/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jayhemnani9910/recognize/actions/workflows/ci.yml)

Give it photos and a word. It finds every match with Meta's SAM 3, marks them on the photos, and saves the masks, scores and boxes as data.

```
recognize photos/ -p "red car"
```

## Install

You need Python 3.10 or newer. An NVIDIA GPU with 5 GB of free memory makes it fast. Without one it runs on the CPU, slower, and needs about 5 GB of free RAM. Macs need Apple silicon, and use the CPU.

```
git clone https://github.com/jayhemnani9910/recognize
cd recognize
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

On Windows, the third and fourth lines are `py -m venv .venv` and `.venv\Scripts\activate`. If PowerShell refuses the second, use the Command Prompt (`cmd`). On Ubuntu and Debian you may need `sudo apt install python3-venv` first. In a new terminal, activate again before you use `recognize`.

`pip` picks a PyTorch build for you, which is not always the right one. On Windows with an NVIDIA card, first install torch and torchvision with the CUDA command from [pytorch.org](https://pytorch.org/get-started/locally/), or everything runs on the CPU. Cards older than the GTX 16 series need `--device cpu` or an older PyTorch. On Linux without an NVIDIA card, this before `pip install .` saves a few GB of download:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

This project is not on PyPI. `pip install recognize` gets you somebody else's package.

The SAM 3 weights are gated. Ask for access on the [facebook/sam3](https://huggingface.co/facebook/sam3) page, then run `hf auth login`. The first run downloads them (3.4 GB).

## Usage

One photo:

```
recognize street.jpg -p person
```

Folders, and several things at once. Other prompts need their own output folder:

```
recognize photos/ more/ -p person -p "red car" -o trip
```

Only scores from 0.7 up:

```
recognize photos/ -p dog -o dogs -t 0.7
```

| Option | What it does | Default |
|---|---|---|
| `-p`, `--prompt` | what to find, a word or short phrase; repeat it for more | required |
| `-o`, `--out` | output folder | `recognize-out` |
| `-t`, `--threshold` | lowest score to keep, 0 to 1 | `0.5` |
| `--device` | `auto`, `cuda` or `cpu` | `auto` |
| `--model` | Hugging Face id or a local folder | `facebook/sam3` |

It reads JPG, PNG, HEIC (iPhone), WebP, BMP and TIFF, only the first page or frame of each. Export camera raw files (NEF, CR2, DNG) as JPG first. Folders inside a folder are not searched.

## What you get

```
recognize-out/
  marked/street.jpg      the photo with each match colored, boxed and numbered
  masks/street_1.png     one black and white mask per match, same size as the photo
  results.json           everything, per photo
  results.csv            one row per match, opens in a spreadsheet
```

`results.json` has one line per photo. Spread out, a photo looks like this:

```json
{
  "photo": "/home/me/photos/street.jpg",
  "modified": 1766800000.0,
  "bytes": 2481153,
  "width": 1920,
  "height": 1080,
  "marked": "marked/street.jpg",
  "matches": [
    {
      "match": 1,
      "word": "red car",
      "score": 0.9142,
      "box": [112.4, 410.2, 538.9, 692.0],
      "area": 48210,
      "mask": "masks/street_1.png"
    }
  ]
}
```

- `modified` and `bytes` are the photo file's time and size, used to notice when it changes.
- `box` is left, top, right, bottom in pixels. `area` is the number of pixels in the mask.
- Phone photos are turned upright first. Sizes, boxes and masks all fit the upright photo.
- Use English for the prompts, SAM 3 was trained on English phrases. Try the singular first: on one test photo `shoe` found all 12 and `shoes` none.
- Don't trust the count when there are many in one photo. SAM 3 can't find more than 200 of a thing, and gets worse long before that: it found 98 of 100 drawn dots, 125 of 196, and 1 of 300. Cut such photos into parts first.
- When a word finds nothing but came close, its best score is shown, like `0 found (under the threshold: shoes 0.39)`. Another word or a lower `-t` can help.
- `results.csv` is UTF-8 with a mark for Excel at the start. In Python, open it with `encoding="utf-8-sig"`.
- A photo with no match has an empty `matches`. A photo that can't be read has an `error` instead, and the rest still run.

Results are saved after every photo. If a run stops, give the same command again and it goes on from there. New and changed photos are picked up the same way. Photos you delete or move keep their old results, so start with a new folder after that. A folder holds one set of prompts, threshold and model: another set needs another `-o` folder. Keep your own files out of `marked/` and `masks/`.

The exit code is 0 when every photo was processed, 1 when some could not be read or the run broke off (full disk, full memory, an output folder that can't be written), 2 when the command, the folder or the model is wrong, and 130 when you stop it.

## Speed

Starting up takes about 10 seconds, once per run. After that a 1500 px photo takes about 0.5 s on an RTX 3070 laptop GPU, and about 26 s on a laptop CPU (Core i7-11370H). Extra prompts are cheap, because each photo is encoded only once.

NVIDIA cards that can (RTX 30 series and newer) run in half precision, three times as fast. Scores move a little: by 0.02 at most on 16 test photos, and 1 of 297 matches ended up on the other side of the cutoff.

## The sam3 scripts

`run_sam3_image.py` and `viz_sam3_image.py` do the same for one JPG or PNG photo through Meta's own [sam3](https://github.com/facebookresearch/sam3) package, a git submodule pinned at `84cc43b`. They need Linux, an NVIDIA GPU, Python 3.12 and a PyTorch older than 2.16:

```
git submodule update --init
pip install "torch<2.16" torchvision einops decord pycocotools psutil matplotlib -e ./sam3
python run_sam3_image.py --image street.jpg --prompt "red car"
python viz_sam3_image.py --image street.jpg --prompt "red car"
```

The first prints scores and boxes, the second saves `data/output_masks.png`.

Their scores are not the same as `recognize`'s, which uses the Hugging Face version of SAM 3. On one photo of six people both found the same six boxes, scored about 0.6 by `sam3` and 0.9 by `recognize`.

`models/facebook-sam3/` holds the config, tokenizer files, model card and license from the Hugging Face model repo. Nothing here reads them.

## Credits and license

The code in this repo is MIT, see [LICENSE](LICENSE).

SAM 3 is by Meta AI Research. Its code (the `sam3/` submodule), the weights and the files in `models/facebook-sam3/` are under Meta's [SAM License](models/facebook-sam3/LICENSE), which has its own terms and use restrictions. MIT does not cover them.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
