"""Run the exact wrist scorer on additional RGB marker permutations only."""
import argparse
from pathlib import Path
import wrist_glm

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","archive","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--batch",type=int,default=4)
    wrist_glm.MODES=("rgb",)
    wrist_glm.run(**vars(p.parse_args()))
