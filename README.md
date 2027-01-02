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
4. If the description still wins, require reciprocal neighbors, unanimous nominations, and a positive name margin at all 3 anchors. Across all 24 positions the opposing peak must be strictly below 1.5 times the supporting peak.
5. At each anchor compare the same 2 action prompts and their matched setting controls. At least 2 anchors must each favor the name on both action prompts and not favor it on either control. Otherwise retain the paired answer.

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

## Models

| Model | Key | D | Feature at each position |
| :--- | :--- | ---: | :--- |
| [Open VCLIP](https://github.com/wengzejia1/Open-VCLIP) | `open8` | 768 | Unit contextual vector, 40% K400 and 60% original CLIP weights |
| [MoTE](https://github.com/ZMHH-H/MoTE) | `mote8` | 768 | Temporal output for the active vocabulary, 99% adapted visual weights |
| [XCLIP (ViT L/14)](https://huggingface.co/microsoft/xclip-large-patch14/tree/a9dd1429a16cf305df2aaea232d5e8dceba1c675) | `xclip` | 768 | Integration transformer output before averaging |
| [LanguageBind Video 1.5 FT](https://huggingface.co/LanguageBind/LanguageBind_Video_V1.5_FT/tree/5d53aab2ec8944c4babd16fb30cab845686e296f) | `lb14` | 768 | Projected class token after visual normalization |
| [XCLIP (ViT B/16)](https://huggingface.co/microsoft/xclip-base-patch16/tree/d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6) | `xb16` | 512 | Integration transformer output before averaging |

Use `ucf101`, `hmdb51`, or the matching 160 class vocabulary `k600_split1`, `k600_split2`, or `k600_split3`. Text embeddings are specific to the model and vocabulary.

## Command line

```bash
python -m rac clock.npz --model open8 --classes ucf101 --plan
python -m rac features.npz --model open8 --classes ucf101
```

The planning file contains `times` (native frame indices) and `length` for 1 clip. The scoring file contains `features`, planned `times`, `original_times` and `length`. Optional `model` and `names` fields are checked against the selected text bank. Output is JSON. CPU is the default. Use `--device cuda` with a compatible PyTorch installation.

## Zero shot results

Top 1 accuracy (%) averaged over 3 splits. Each cell shows the native classifier followed by RAC, using the same model weights and frame budget. The mean gives equal weight to each dataset.

| Model | UCF101 | HMDB51 | K600 | Mean |
| :--- | ---: | ---: | ---: | ---: |
| Open VCLIP | 87.63 → 88.68 | 58.37 → 65.86 | 81.44 → 84.18 | 75.811 → 79.575 |
| MoTE | 88.92 → 90.15 | 61.13 → 67.45 | 78.73 → 81.84 | 76.260 → 79.814 |
| XCLIP (ViT L/14) | 81.16 → 85.13 | 49.11 → 56.56 | 65.04 → 72.40 | 65.103 → 71.361 |
| LanguageBind | 84.29 → 86.28 | 51.57 → 61.15 | 79.61 → 81.66 | 71.822 → 76.363 |
| XCLIP (ViT B/16) | 75.16 → 79.29 | 45.49 → 54.53 | 58.34 → 66.23 | 59.663 → 66.683 |

Across 5 models and 3 datasets, RAC reached **74.759%** mean Top 1 accuracy, compared with **69.732%** for the native classifiers. The gain was **5.03 percentage points**. Each model runs independently. Confirmation at the anchors changed 94 of 301,425 paired decisions. Without this final step, mean accuracy after paired verification was 74.743%.

The comparison is exploratory. Kinetics 400 was used to set the sampling and text parameters, the peak threshold and the candidate confirmation rules. The reported rule was chosen after comparing those candidates on the transfer benchmarks. The basketball descriptions were informed by inspection of an example. No target videos were used to train the encoders.
