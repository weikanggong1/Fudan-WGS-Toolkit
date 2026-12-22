"""Build an isolated, pinned BWA-MEM CUDA extension executable."""
from .._preprocessing_cuda_align import build_align
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conda-prefix', required=True)
    parser.add_argument('--cuda-prefix')
    parser.add_argument('--build-dir', required=True)
    parser.add_argument('--source-archive')
    parser.add_argument('--threads',type=int,default=4)
    print(json.dumps(build_align(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':
    main()
