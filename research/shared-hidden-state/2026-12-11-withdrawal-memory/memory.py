"""Test whether trajectory-driven memory improves real EMT withdrawal forecasts."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar


COUNTS = "GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz"
SOFT = "GSE145850_family.soft.gz"
SHA = {
    COUNTS: "030f84e3ae72ab23e6ac8308990148c5895d2af2c700249c5351609f46eda09f",
    SOFT: "a8c64d8adac1c27ad038afc5dcd1b8ae76b00d22b2571a3db0b4903adf6d65f6",
}
HISTORY = (4, 10)
TIMES = np.array([2, 4, 6, 10])
ACTIVE = (2, 4, 6, 8, 10)
MODES = ("both", "held_short", "held_long", "held_clock4")


def load_data(source):
    for name, checksum in SHA.items():
        assert sha256((source/name).read_bytes()).hexdigest() == checksum
    titles = {}
    with gzip.open(source/SOFT, "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line.startswith("^SAMPLE = "):
                key = line.split(" = ", 1)[1]
            elif line.startswith("!Sample_title = "):
                titles[line.split(" = ", 1)[1]] = key
    with gzip.open(source/COUNTS, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        _, *headers = next(reader)
        rows = list(reader)
    assert len(titles) == len(headers) == 31 and set(headers) == set(titles.values())
    counts = np.asarray([r[1:] for r in rows], float)
    genes = np.asarray([r[0] for r in rows])
    profiles = np.log1p(1e6*counts/counts.sum(0)).T
    samples = {title: profiles[headers.index(gsm)] for title, gsm in titles.items()}
    out = {}
    for rep in (1, 2):
        on = {t: samples[f"{t}dTGFB_Rep{rep}"] for t in ACTIVE}
        off = {age: np.stack([samples[f"{'4' if age == 4 else '10d'}TGFB_{t}dwithdrawn_Rep{rep}"]
                              for t in TIMES]) for age in HISTORY}
        out[rep] = dict(on=on, off=off, untreated=samples[f"Untreated_D2_Rep{rep}"])
    return genes, out


def allowed(mode):
    histories = {"held_short": (10,), "held_long": (4,)}.get(mode, HISTORY)
    times = TIMES[TIMES != 4] if mode == "held_clock4" else TIMES
    return histories, times


def eligible_off(panel, mode):
    histories, times = allowed(mode)
    return [(age, times, panel["off"][age][np.isin(TIMES, times)]) for age in histories]


def estimate(series):
    intervals = []
    for time, z in series:
        intervals.append((z[:-1], z[1:], np.diff(time)))
    start, end, gap = (np.concatenate(v, axis=0) for v in zip(*intervals))
    change = max(np.mean((end-start)**2), 1e-12)

    def result(rate):
        retain = np.exp(-rate*gap)[:, None]
        w = 1-retain
        displaced = end-retain*start
        attractor = np.sum(w*displaced, axis=0)/np.sum(w*w)
        residual = np.mean((displaced-w*attractor)**2)
        return attractor, residual/change + 0.05*rate**2

    fit = minimize_scalar(lambda k: result(k)[1], bounds=(0.025, 1.5), method="bounded")
    assert fit.success
    return fit.x, result(fit.x)[0]


def affine_system(rate, attractor, tau, source, beta=None):
    k = len(attractor)
    matrix = np.zeros((k+2, k+2))
    matrix[:k, :k] = -rate*np.eye(k)
    matrix[:k, -1] = rate*attractor
    matrix[k, k] = -1/tau
    if source is not None:
        matrix[k, :-2] = source[:-1]/tau
        matrix[k, -1] = source[-1]/tau
    if beta is not None:
        matrix[:k, k] = beta
    return matrix


def state_on(z, u, tau, hours, matrix):
    memory = u*(1-np.exp(-2/tau))
    return expm((hours-2)*matrix) @ np.r_[z, memory, 1.]


def weight(rate, tau, times):
    delta = rate - 1/tau
    times = np.asarray(times)
    if abs(delta) < 1e-7:
        return times*np.exp(-rate*times)
    return np.exp(-rate*times)*np.expm1(delta*times)/delta


def path_rows(start, end, duration, rate, tau, memory):
    nodes, coefficients = np.polynomial.legendre.leggauss(3)
    phase = (nodes+1)/2
    quadrature = np.sqrt(coefficients/2)[None, :, None]
    days = duration[:, None, None]
    x = start + phase[None, :, None]*(end[:, None, :]-start)
    design = np.stack((np.broadcast_to(rate*duration[:, None], (len(duration), len(phase))),
                       duration[:, None]*memory*np.exp(-duration[:, None]*phase[None, :]/tau)), axis=-1)
    target = end[:, None, :]-start + days*rate*x
    return (design*quadrature).reshape(-1, 2), (target*quadrature).reshape(-1, start.size)


def readout(pred, real, predicted_cut, actual_cut, active, real_on):
    diff = pred[1]-pred[0]
    answer = real[1]-real[0]
    dcut = actual_cut[1]-actual_cut[0]
    cut_guess = predicted_cut[1]-predicted_cut[0]
    err = diff-answer
    pred_gap = active-pred[0, :3]
    real_gap = real_on-real[0, :3]
    return dict(history_rmse=np.sqrt(np.mean(err**2, axis=-1)),
                change_rmse=np.sqrt(np.mean((err-cut_guess+dcut)**2, axis=-1)),
                measured_change_energy=np.sqrt(np.mean((answer-dcut)**2, axis=-1)),
                facts=np.sqrt(np.mean((pred-real)**2, axis=(0, 2))),
                branch_rmse=np.sqrt(np.mean((pred_gap-real_gap)**2, axis=-1)),
                contrast_cosine=np.sum(diff*answer, axis=1)/(np.linalg.norm(diff, axis=1)*np.linalg.norm(answer, axis=1)+1e-12))


def fold(genes, panel, test, mode, tau):
    source, target = panel[3-test], panel[test]
    trained_off = eligible_off(source, mode)
    eligible = np.vstack([*source["on"].values(), *(values for _, _, values in trained_off), source["untreated"]])
    selected = np.argsort(-eligible.mean(0), kind="stable")[:2048]
    base = source["untreated"][selected]
    _, _, b = np.linalg.svd(eligible[:, selected]-base, full_matrices=False)
    basis = b[:4]

    def project(y):
        return (y[..., selected]-base) @ basis.T

    on_src = {t:project(y) for t, y in source["on"].items()}
    on_tgt = {t:project(y) for t, y in target["on"].items()}
    off_src = [(age, times, project(y)) for age,times,y in trained_off]
    on_rate, on_eq = estimate([(np.array(ACTIVE), np.stack(list(on_src.values())))])
    off_rate, off_eq = estimate([(np.r_[0, times], np.vstack((on_src[age], y))) for age,times,y in off_src])
    axis = on_src[10]-on_src[2]
    axis /= np.linalg.norm(axis)
    scale = max(abs(on_src[10]@axis), np.linalg.norm(on_src[10]-on_src[2]))
    axis /= scale
    actual = np.stack([target["off"][age][:, selected] for age in HISTORY])
    factual_on = np.stack([target["on"][t][selected] for t in (6, 8, 10)])
    cuts = np.stack([target["on"][age][selected] for age in HISTORY])
    arrays = dict(genes=genes[selected], basis=basis, base=base, truth=actual, real_on=factual_on, cuts=cuts, axis=axis,
                  on_rate=on_rate, off_rate=off_rate, times=TIMES)
    results = {}
    for method in ("none", "none_endpoint", "none_path", "clock", "cut_score", "state_path", "state_path_cfm"):
        driver = np.zeros(5)
        if method == "clock":
            driver[-1] = 1.
        if method in ("state_path", "state_path_cfm"):
            driver[:-1] = axis
        on_matrix = affine_system(on_rate, on_eq, tau, driver)

        def at_cut(enc, age, observed):
            init = enc[2]@driver[:-1]+driver[-1]
            state = state_on(enc[2], init, tau, age, on_matrix)
            if observed:
                state[:-2] = enc[age]
            if method == "cut_score":
                state[-2] = state[:-2]@axis
            return state

        memory = {age:at_cut(on_src, age, True)[-2] for age in HISTORY}
        rows, endpoints = [], []
        for age, times, y in off_src:
            if method in ("none_path", "state_path_cfm"):
                x, target_path = path_rows(on_src[age], y, times, off_rate, tau, memory[age])
                rows.append(x)
                endpoints.append(target_path)
            else:
                decay = np.exp(-off_rate*times)[:, None]
                rows.append(np.column_stack((1-decay, weight(off_rate, tau, times)*memory[age])))
                endpoints.append(y-decay*on_src[age])
        design, value = np.vstack(rows), np.vstack(endpoints)
        if method == "none":
            eq, beta = off_eq, np.zeros(4)
        elif method in ("none_endpoint", "none_path"):
            eq, beta = design[:, 0]@value/np.dot(design[:, 0], design[:, 0]), np.zeros(4)
        else:
            # The same penalty and dimensionality apply to all three memory variants.
            gram = design.T@design + np.diag((0., 0.12))
            eq, beta = np.linalg.solve(gram, design.T@value)
        off_matrix = affine_system(off_rate, eq, tau, None, beta)
        arrays[f"{method}_on"] = on_matrix
        arrays[f"{method}_off"] = off_matrix
        arrays[f"{method}_design"] = design
        states = {kind: np.stack([at_cut(enc, age, observe) for age in HISTORY])
                  for kind, enc, observe in (("open", on_tgt, False), ("measured", on_tgt, True),
                                              ("source", on_src, True))}
        states["swap_memory"] = states["open"].copy()
        states["swap_memory"][:, -2] = states["open"][::-1, -2]
        for kind, state in states.items():
            name = method+"_"+kind
            arrays[f"{name}_states"] = state
            predicted_off = np.stack([base+np.stack([(expm(t*off_matrix)@s)[:-2] for t in TIMES])@basis
                                      for s in state])
            predicted_on = base+np.stack([(expm(t*on_matrix)@state[0])[:-2] for t in TIMES[:3]])@basis
            arrays[f"{name}_predicted_off"] = predicted_off
            arrays[f"{name}_predicted_on"] = predicted_on
            results[name] = readout(predicted_off, actual, base+state[:, :-2]@basis, cuts, predicted_on, factual_on)
    histories, clocks = allowed(mode)
    for kind in ("open", "measured"):
        # A direct route template uses the same visible endpoint histories and input RNA.
        start = 2 if kind == "open" else None
        forecasts = []
        for age in HISTORY:
            a = age if age in histories else histories[0]
            curve = source["off"][a][:, selected]
            curve = np.stack([np.interp(TIMES, clocks, curve[np.isin(TIMES, clocks), j]) for j in range(len(base))], axis=1)
            ref_tgt, ref_src = start or age, start or a
            if start is not None and a != age:
                curve = curve + source["on"][age][selected]-source["on"][a][selected]
            forecasts.append(curve + target["on"][ref_tgt][selected]-source["on"][ref_src][selected])
        forecasts = np.stack(forecasts)
        predicted_on = np.stack([source["on"][t][selected] for t in (6, 8, 10)])
        predicted_on += target["on"][start or 4][selected]-source["on"][start or 4][selected]
        arrays[f"direct_{kind}_predicted_off"] = forecasts
        arrays[f"direct_{kind}_predicted_on"] = predicted_on
        direct_cut = np.stack([source["on"][age][selected] for age in HISTORY])
        direct_cut = direct_cut + target["on"][2][selected]-source["on"][2][selected] if start is not None else cuts
        arrays[f"direct_{kind}_cuts"] = direct_cut
        results[f"direct_{kind}"] = readout(forecasts, actual, direct_cut, cuts, predicted_on, factual_on)
    return results, arrays


def main(source, output):
    genes, panel = load_data(source)
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for test in (1, 2):
        for mode in MODES:
            for tau in (2., 4., 8.):
                label = f"rep{test}_{mode}_tau{int(tau)}"
                scores[label], arrays = fold(genes, panel, test, mode, tau)
                np.savez_compressed(output/f"{label}.npz", **arrays)
    (output/"scores.json").write_text(json.dumps(scores, default=lambda x:x.tolist(), indent=2,
                                                allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
