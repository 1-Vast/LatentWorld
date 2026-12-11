"""Select a schedule by worst-case regret on the exact nine-schedule fixture.

Deployment query after the pairwise audit. The utility is the terminal scalar
(larger is better), and one schedule must be chosen before the model is known.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import sympy as sp

from contrast import exact_unrestricted
from identified import IdentifiedTwoStep


def run():
    mask = np.array([[[False, True]], [[True, True]]])
    model = IdentifiedTwoStep([[0], [1]], [[1], [1]], [[-1], [-1]], mask)
    actions = itertools.product((0, sp.Rational(1, 2), 1), repeat=2)
    terminal = {s: model.terminal([1], [[v] for v in s], [1]) for s in actions}
    bounds = {s: exact_unrestricted(out, model.parameters) for s, out in terminal.items()}
    rows = []
    for s, out in terminal.items():
        rivals = {r: exact_unrestricted(alt-out, model.parameters)[1] for r, alt in terminal.items()}
        joint = max(rivals.values())
        separate = max([0]+[hi-bounds[s][0] for r, (_, hi) in bounds.items() if r != s])
        rows.append({"schedule": str(s), "worst_regret": str(joint), "separate_upper": str(separate),
                     "worst_rivals": [str(r) for r, value in rivals.items() if value == joint]})
    best = min(sp.sympify(row["worst_regret"]) for row in rows)
    return {"utility": "maximize terminal scalar", "schedules": rows, "minimax_regret": str(best),
            "minimizers": [row["schedule"] for row in rows if sp.sympify(row["worst_regret"]) == best]}


if __name__ == "__main__":
    result = run()
    Path(__file__).with_name("selection.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(result["minimizers"], result["minimax_regret"])
