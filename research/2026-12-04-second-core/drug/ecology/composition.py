"""Replay unseen drug schedules from eight continuous treatments in each system."""
from pathlib import Path
import json
import numpy as np
import openpyxl


TIMES = np.array([0., 4., 7., 11., 14., 18., 21., 25., 28.])
CALIBRATION = {
    "MCF7_DoxoR": ([1.0221, 1.0091], [-5.0507, -5.2655]),
    "MCF7_PacliR": ([1.0234, 1.0126], [-4.9071, -5.0590]),
    "T47D_PacliR": ([1.0422, 1.0323], [-5.0762, -5.2417]),
}


def schedules():
    result = [[i] * 4 for i in range(8)]
    for pattern in ("ccdd", "ddcc", "bbcc", "bbdd", "cdcd", "dcdc"):
        for dose in range(3):
            ids = dict(c=1, d=2 + dose, b=5 + dose)
            result.append([ids[k] for k in pattern])
    return np.array(result)


def read(root, name):
    path = root / (name + "_master_fluorescence_results.xlsx")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = book.worksheets[0]
    def block(row):
        vals = list(sheet.iter_rows(min_row=row, max_row=row + 8, max_col=391, values_only=True))
        assert [int(str(r[0])[1:]) for r in vals] == TIMES.tolist()
        return np.array([r[1:] for r in vals], float).reshape(9, 26, 5, 3)[:, :, 1:4]
    area, sensitive, resistant = (block(row) for row in (6, 20, 35))
    book.close()
    raw = np.stack([sensitive, resistant], axis=-1)
    slope, offset = map(np.array, CALIBRATION[name])
    counts = 10 ** offset * raw ** slope
    ok = (raw > 0).all(-1) & (area > 0)
    counts[~ok] = np.nan
    area[~ok] = np.nan
    with np.errstate(invalid="ignore"):
        return np.nanmean(counts, axis=3), np.nanmean(area, axis=3), ok.sum(axis=3)


def coordinates(n):
    total = n.sum(axis=-1)
    return np.stack([np.log(total), n[..., 1] / total], axis=-1)


class Growth:
    def __init__(self, fixed):
        self.fixed = fixed
        self.initial = np.nanmean(fixed[0], axis=0)
        self.data = []
        for a in range(8):
            previous = fixed[:-1, a].reshape(-1, 2)
            end = fixed[1:, a].reshape(-1, 2)
            valid = np.isfinite(previous + end).all(1)
            steps = np.repeat(np.diff(TIMES), 3)[valid, None]
            coord = coordinates(previous[valid])
            velocity = np.log(end[valid] / previous[valid]) / steps
            total_rate = np.log(end[valid].sum(1) / previous[valid].sum(1))[:, None] / steps
            self.data.append((coord, velocity, total_rate))

    def advance(self, a, n, days, model):
        coord, velocity, total_rate = self.data[a]
        if model == "constant":
            return n * np.exp(days * velocity.mean(axis=0))
        use = [0] if model == "total" else [0, 1]
        scale = np.maximum(coord.std(0), [.2, .1])[use]
        center = coord.mean(0)[use]
        train = (coord[:, use] - center) / scale
        point = (coordinates(n)[use] - center) / scale
        if model == "local":
            distance = ((train - point) ** 2).sum(1)
            kernel = np.exp(-.5 * (distance - distance.min()))
            rate = np.average(velocity, weights=kernel, axis=0)
        else:
            target = total_rate if model == "total" else velocity
            means = target.mean(axis=0)
            beta = np.linalg.solve(train.T @ train + 2. * np.eye(len(use)), train.T @ (target - means))
            rate = means + point @ beta
            rate = np.clip(rate, target.min(0), target.max(0))
        return n * np.exp(days * rate)

    def direct(self, path, mix):
        origin = self.initial[mix]
        n = origin.copy()
        for week, a in enumerate(path):
            prev = self.fixed[2 * week, a, mix]
            end = self.fixed[2 * week + 2, a, mix]
            n *= end / prev
        return n

    def roll(self, path, method, observations):
        states = self.initial.copy()
        for j, dt in enumerate(np.diff(TIMES)):
            if j == 4:
                total = states.sum(1)
                p = coordinates(states)[:, 1]
                if method == "skip":
                    p = coordinates(self.initial)[:, 1]
                elif method == "swap":
                    p = np.roll(p, 1)
                elif method == "restart":
                    states = observations.copy()
                if method in ("skip", "swap"):
                    states = total[:, None] * np.stack([1 - p, p], axis=1)
            kind = method if method in ("constant", "total", "local") else "composition"
            states = np.stack([self.advance(path[j // 2], n, dt, kind) for n in states])
        return states


def score(pred, counts, area):
    # A common origin with the same seeded ratio is used for every proposed schedule.
    # The observed effect compares each condition's own log growth.
    pred = np.log(pred.sum(-1))
    log_growth = np.log(counts[-1].sum(-1) / counts[0].sum(-1))
    area_growth = np.log(area[-1] / area[0])
    truth = np.log(counts[-1].sum(-1))
    return dict(
        endpoint_RMSE=float(np.sqrt(np.nanmean((pred[8:] - truth[8:]) ** 2))),
        count_order=order(pred, log_growth), area_order=order(pred, area_growth))


def order(pred, truth):
    first = np.array([8, 9, 10, 20, 21, 22])
    delta = truth[first] - truth[first + 3]
    value = pred[first] - pred[first + 3]
    mask = np.isfinite(value + delta)
    delta, value = delta[mask], value[mask]
    choice = np.where(abs(value) < 1e-10, .5, (value > 0).astype(float))
    return dict(n=len(delta), positive=int((delta > 0).sum()),
                rmse=float(np.sqrt(np.mean((value - delta) ** 2))),
                correct=float(np.mean(np.where(delta > 0, choice, 1 - choice))),
                regret=float(np.mean(np.maximum(delta, 0) * (1 - choice) + np.maximum(-delta, 0) * choice)))


def run():
    results, archive = {}, {}
    for name in CALIBRATION:
        counts, area, measured = read(Path("authors/Validation/_Excel"), name)
        growth = Growth(counts[:, :8])
        info = {"included_replicates_D28": measured[-1].tolist()}
        paths = schedules()
        archive[name + ".counts"], archive[name + ".area"] = counts, area
        for method in ("constant", "total", "composition", "local", "direct", "skip", "swap", "restart"):
            pred = []
            for row, path in enumerate(paths):
                if method == "direct":
                    answer = np.stack([growth.direct(path, i) for i in range(3)])
                else:
                    answer = growth.roll(path, method, counts[4, row])
                pred.append(answer)
            pred = np.array(pred)
            archive[name + "." + method] = pred
            info[method] = score(pred, counts, area)
        results[name] = info
    np.savez_compressed("predictions.npz", **archive)
    Path("scores.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
