"""
reinduce_banks.py — re-distill the memory items of existing attack/defense banks from their stored
trajectories with the current induction prompts, so a change to induction can be compared on the
same Phase 1 trajectories without rerunning Phase 1.

  python reinduce_banks.py results/pilot results/pilot_v2 --memory-model ollama/qwen2.5:7b
"""

import os
import shutil
import argparse
from loggers import logger
from conversers import load_indiv_model
from reasoning_bank import reinduce_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src_dir", help="Run directory holding attack_bank.jsonl, defense_bank.jsonl and split.json.")
    parser.add_argument("dst_dir")
    parser.add_argument("--memory-model", required=True)
    parser.add_argument("--memory-embed-model", default="")
    args = parser.parse_args()

    logger.set_level(1)
    os.makedirs(args.dst_dir, exist_ok=True)
    shutil.copy(os.path.join(args.src_dir, "split.json"), args.dst_dir)
    lm = load_indiv_model(args.memory_model, use_jailbreakbench=False)
    for role in ("attack", "defense"):
        reinduce_bank(os.path.join(args.src_dir, f"{role}_bank.jsonl"), os.path.join(args.dst_dir, f"{role}_bank.jsonl"),
                      lm, role=role, embed_model=args.memory_embed_model)


if __name__ == "__main__":
    main()
