#!/usr/bin/env python3
"""
calculate_seed.py — Calculate the deterministic evaluation seed for a submission.
"""

import sys
import hashlib

def derive_seed(block_hash: str, round_num: int, drand_random: str) -> int:
    seed_input = f"{block_hash}:{round_num}:{drand_random}".encode("utf-8")
    digest = hashlib.sha256(seed_input).digest()
    return int.from_bytes(digest[-4:], byteorder="big")

def main():
    if len(sys.argv) < 4:
        print("Usage: python3 calculate_seed.py <block_hash> <round_num> <drand_randomness>")
        print("Example: python3 calculate_seed.py 0x1111111111111111111111111111111111111111111111111111111111111111 1 2222222222222222222222222222222222222222222222222222222222222222")
        sys.exit(1)

    block_hash = sys.argv[1]
    round_num = int(sys.argv[2])
    drand_random = sys.argv[3]

    seed = derive_seed(block_hash, round_num, drand_random)
    print("=" * 60)
    print("🎯 DETERMINISTIC SEED DERIVATION")
    print("=" * 60)
    print(f"Block Hash:       {block_hash}")
    print(f"Round Number:     {round_num}")
    print(f"Drand Randomness: {drand_random}")
    print("-" * 60)
    print(f"Derived Seed:     {seed}")
    print("=" * 60)

if __name__ == "__main__":
    main()
