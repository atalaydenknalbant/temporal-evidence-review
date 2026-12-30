# Reciprocal Anchor Consensus for Zero Shot Action Recognition

RAC classifies a video from the contextual features of a pretrained video encoder and a bank of class text embeddings. It does not train a classifier or update model weights. It needs features for individual frame positions, not just a final vector or class logits.

## Run the example

Use Python 3.11 or newer from the repository root.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests
```

The example demonstrates the API with synthetic features. It does not evaluate a dataset. The repository contains the planner, scorer, text embeddings and tests. Supply the matching encoder and video frames separately.

## Inference

1. Choose 3 views of 8 positions from 6 timestamp proposals. Only the selected views need to be encoded.
2. For each view, the other 2 views nominate a class. Protect the position where that class has the largest lead. Pool 6 positions in each view and 3 in each group of 4 positions ordered by time.
3. Compare the pooled representation with class names and descriptions. On disagreement, test the action against matched setting prompts.
4. If the description still wins, switch to the name only for reciprocal neighbors with unanimous nominations, positive anchor margins and an opposing peak below 1.5 times the supporting peak. The peak test uses all 24 positions.

```python
from rac import RAC

reader = RAC("open8", "ucf101")

def predict(encode_views, original_times, length):
    view_ids, times = reader.plan(original_times, length)
    features = encode_views(times)
    predictions = reader.predict(features, times, length, original_times)
    return reader.names[predictions[0, 2]]
```

`original_times` is a 3 by 8 integer array of the encoder's native frame indices, starting at 0. `length` is the number of frames in the video. The encoder callback must return features of shape `(3, 8, D)` in the selected order. Do not sort frames before encoding. The returned integer columns are the name winner, description winner and RAC decision. Add a leading batch dimension to the inputs and provide a vector of lengths for multiple clips.

## Checkpoints

| Model | Key | D | Feature at each position |
| :--- | :--- | ---: | :--- |
| [Open VCLIP](https://github.com/wengzejia1/Open-VCLIP) | `open8` | 768 | Unit contextual vector, 40% K400 and 60% original CLIP weights |
| [MoTE](https://github.com/ZMHH-H/MoTE) | `mote8` | 768 | Temporal output for the active vocabulary, 99% adapted visual weights |
| [XCLIP (ViT L/14)](https://huggingface.co/microsoft/xclip-large-patch14/tree/a9dd1429a16cf305df2aaea232d5e8dceba1c675) | `xclip` | 768 | Integration transformer output before averaging |
| [LanguageBind Video 1.5 FT](https://huggingface.co/LanguageBind/LanguageBind_Video_V1.5_FT/tree/5d53aab2ec8944c4babd16fb30cab845686e296f) | `lb14` | 768 | Projected class token after visual normalization |
| [XCLIP (ViT B/16)](https://huggingface.co/microsoft/xclip-base-patch16/tree/d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6) | `xb16` | 512 | Integration transformer output before averaging |

Use `ucf101`, `hmdb51`, or the matching 160 class vocabulary `k600_split1`, `k600_split2`, or `k600_split3`. Text embeddings are specific to the checkpoint and vocabulary.

## Command line

```bash
python -m rac clock.npz --model open8 --classes ucf101 --plan
python -m rac features.npz --model open8 --classes ucf101
```

The planning file contains `times` (native frame indices) and `length` for 1 clip. The scoring file contains `features`, planned `times`, `original_times` and `length`. Optional `model` and `names` fields are checked against the selected text bank. Output is JSON. CPU is the default. Use `--device cuda` with a compatible PyTorch installation.

## Zero shot results

Top 1 accuracy (%) averaged over 3 splits. Each cell shows the native classifier followed by RAC, with the same checkpoint and frame budget.

| Model | UCF101 | HMDB51 | K600 |
| :--- | ---: | ---: | ---: |
| Open VCLIP | 87.63 → 89.24 | 58.37 → 65.80 | 81.44 → 83.85 |
| MoTE | 88.92 → 90.61 | 61.13 → 67.15 | 78.73 → 81.46 |
| XCLIP (ViT L/14) | 81.16 → 85.32 | 49.11 → 56.21 | 65.04 → 72.32 |
| LanguageBind | 84.29 → 86.41 | 51.57 → 59.87 | 79.61 → 81.38 |
| XCLIP (ViT B/16) | 75.16 → 79.43 | 45.49 → 53.66 | 58.34 → 66.07 |

The mean over 5 checkpoints and 3 datasets rose from 69.73% to 74.58%. Each checkpoint runs independently. Numerical settings selected on Kinetics 400 were kept unchanged for all 3 benchmarks. Inspection of benchmark examples informed the consensus rule and basketball descriptions. The reported comparisons are exploratory.
