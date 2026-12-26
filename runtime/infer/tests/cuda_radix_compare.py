"""Print a CUDA test of the b13710 radix pass for two source trees."""
import argparse
from pathlib import Path


KERNEL = Path("ggml/src/ggml-cuda/top-k.cu")


def extract(source):
    start = source.index("template<int BLOCK_SIZE, int RADIX_BITS>\n"
                         "static __global__ void top_k_radix_select")
    return source[start:source.index("\n}", start) + 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("staged", type=Path)
    args = parser.parse_args()
    original = (args.original / KERNEL).read_text()
    candidate = extract((args.staged / KERNEL).read_text())
    reference = extract(original)
    if reference == candidate:
        parser.error("the staged kernel is identical to the original")
    print("#include <cuda_runtime.h>\n#include <cstdio>\n#include <random>\n#include <vector>")
    print(original[original.index("struct alignas(128) top_k_radix_state"):
                   original.index("static __global__ void top_k_radix_init")])
    print(reference.replace("top_k_radix_select", "baseline"))
    print(candidate)
    print(Path(__file__).with_suffix(".cu.in").read_text())


if __name__ == "__main__":
    main()
