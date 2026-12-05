"""Local entry point. Unzip both packages side by side or install the core first."""
from pathlib import Path
import runpy
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"research"))
core=root.parent/"LatentCellWorld_src_R3"/"src"
if core.is_dir():sys.path.insert(0,str(core))
commands={"synthetic":"lcw_research.synthetic","archive":"lcw_research.run_archive",
          "audit":"lcw_research.summarize_evidence","gate":"lcw_mechanism.evaluation.promotion",
          "distribution-demo":"lcw_research.distribution_demo"}
if len(sys.argv)<2 or sys.argv[1] not in commands:
    raise SystemExit("Usage: python run.py {"+", ".join(commands)+"} [arguments]")
module=commands[sys.argv.pop(1)]
runpy.run_module(module,run_name="__main__")
