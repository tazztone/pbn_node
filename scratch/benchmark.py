import time

import numpy as np

from pbn_node.backend.segmentation.segmenter import RegionSegmenter


def benchmark_get_regions():
    # Setup
    segmenter = RegionSegmenter(lineart_strength=0.0)

    # Create a dummy matrix with small regions
    rng = np.random.default_rng(42)
    mat = rng.integers(1, 5, size=(500, 500), dtype=np.int32)

    # Warmup
    segmenter._get_regions_pbnify(mat)

    # Benchmark
    start = time.perf_counter()
    iterations = 5
    for _ in range(iterations):
        segmenter._get_regions_pbnify(mat)
    end = time.perf_counter()

    print(f"Time taken for {iterations} iterations: {end - start:.4f} seconds")


if __name__ == "__main__":
    benchmark_get_regions()
