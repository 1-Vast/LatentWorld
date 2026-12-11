"""Record the development decision before opening historical scoring."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from prepare import digest, save

out = Path(sys.argv[1])
assert not (out/"frozen_config.json").exists()
dev = json.loads((out/"development-final/scores.json").read_text())
candidates = list(dev["chosen_by_representation"].items())
qualified = [k for k in candidates if dev["results"][k[0]]["development"]["gate"][k[1]]["pass_h1"]]
selected = min(qualified or candidates, key=lambda key:
               dev["results"][key[0]]["development"]["metrics"][key[1]]["delta_rmse"])
gate = dev["results"][selected[0]]["development"]["gate"][selected[1]]
record = dict(frozen_at=datetime.now(timezone.utc).isoformat(),
              selected_representation=selected[0], selected_arm=selected[1], h1=dev["status"],
              exact_gate=gate, historical_seeds=[7,17,29], split_sha256=digest(out/"split_manifest.json"),
              independent_confirmation=[], probe_config_sha256=digest(out/"development-final/configs.json"),
              rollout_config_sha256=digest(out/"rollout-development/configs.json"),
              checkpoint_sha256=digest(out/"representation/representation-best.pt"),
              evaluation="Historical development replay only. Frozen settings, one primary candidate against T1.",
              stop_after="CPU baseline and frozen historical replay if no representation passes H1")
save(out/"frozen_config.json", record)
print(json.dumps(record))
