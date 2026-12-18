from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from pjce_thesis.experts.assemble import assemble

if __name__ == "__main__":
    for dataset in ["sentnob", "BSC"]:
        for seed in [1, 42, 2026]:
            print(assemble(PROJECT, PROJECT / "Outputs", dataset, seed))
