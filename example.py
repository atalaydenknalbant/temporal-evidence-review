"""Plan the illustrated views and classify synthetic Open VCLIP features."""
import numpy as np
import torch

from rac import RAC


def main():
    torch.set_num_threads(2)
    reader = RAC("open8", "ucf101")
    native = np.array([
        [0, 15, 30, 45, 60, 75, 90, 94],
        [36, 51, 66, 81, 96, 111, 126, 130],
        [72, 87, 102, 117, 132, 147, 162, 166],
    ])
    views, times = reader.plan(native, 202)
    print("Selected views:", views)

    # For a real clip, encode these frame indices in the planned order.
    rng = np.random.default_rng(231)
    features = rng.standard_normal((*times.shape, reader.dim), dtype=np.float32)
    features /= np.linalg.norm(features, axis=2, keepdims=True)
    result = reader.predict(features, times, 202, native)
    print("RAC prediction on synthetic features:", reader.names[result[0, 2]])


if __name__ == "__main__":
    main()
