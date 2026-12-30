"""Plan or score RAC on contextual video features."""
import argparse
import json

import numpy as np
import torch

from . import RAC, MODELS, VOCABULARIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="NPZ input as described in README.md")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--classes", choices=VOCABULARIES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--plan", action="store_true", help="Select view indices from the clock only")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    reader = RAC(args.model, args.classes, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        if "model" in data and data["model"].item() != args.model:
            parser.error("Backbone does not match the input")
        if "names" in data and data["names"].tolist() != reader.names:
            parser.error("Label order does not match the input")
        if args.plan:
            views, times = reader.plan(data["times"], data["length"].item())
            print(json.dumps({"views": views, "times": times.tolist()}))
            return
        result = reader.predict(data["features"], data["times"], data["length"], data["original_times"])
    for title, enriched, final in result:
        print(json.dumps({"title": reader.names[title], "enriched": reader.names[enriched],
                          "prediction": reader.names[final]}))


if __name__ == "__main__":
    main()
