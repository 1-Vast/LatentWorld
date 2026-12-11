"""Whole-onset and whole-clock holdouts of public MCF10A blockade RNA."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from parse import group


ONSET = (1.5, 5.)
TARGET = (6, 8)


def interpolate(knots, values, query):
    upper = np.searchsorted(knots, query, side="right")
    if upper == 0:
        return values[0].copy()
    if upper == len(knots):
        return values[-1].copy()
    low, high = knots[upper-1:upper+1]
    mix = (query-low)/(high-low)
    return (1.-mix)*values[upper-1] + mix*values[upper]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def on_fit(observed, clocks):
    limit = max(float(np.mean(observed**2)), 1e-12)

    def outcome(rate):
        coeff = -np.expm1(-rate*clocks)
        eq = (observed.T@coeff)/(coeff@coeff)
        error = np.mean((observed-coeff[:, None]*eq)**2)/limit + .002*rate**2
        return eq,error

    opt = minimize_scalar(lambda r:outcome(r)[1], bounds=(.025, 1.5), method="bounded")
    assert opt.success
    return opt.x,outcome(opt.x)[0]


def off_fit(start, actual, clocks):
    size = max(float(np.mean(actual**2)),1e-12)
    opt = minimize_scalar(lambda k: np.mean((actual-np.exp(-k*clocks)[:, None]*start)**2)/size + .002*k*k,
                          bounds=(.01, 3.), method="bounded")
    assert opt.success
    primary = start/np.linalg.norm(start)
    offsets = actual-(actual@primary)[:, None]*primary
    _,_,right = np.linalg.svd(offsets, full_matrices=False)
    target = right[0]-(right[0]@primary)*primary
    target /= np.linalg.norm(target)
    rate = opt.x
    pred = clocks*np.exp(-rate*clocks)*(start@primary)
    cross = float(pred@(actual@target)/(pred@pred+.1))
    position, quadrature = np.polynomial.legendre.leggauss(3)
    phase = (position+1)/2
    weights = quadrature/2
    path = start+phase[None,:,None]*(actual[:,None,:]-start)
    x = clocks[:,None]*(path@primary)
    y = (actual-start)[:,None,:]+rate*clocks[:,None,None]*path
    matching = float(np.sum(x*(y@target)*weights)/(.1+np.sum(x*x*weights)))
    # A single additional scalar can instead alter the main axis' rate.
    def loss(q):
        x = np.exp(-q*clocks)*(start@primary)
        return np.mean((actual@primary-x)**2)/size+.002*q*q
    axis_opt = minimize_scalar(loss, bounds=(.01,3.), method="bounded")
    assert axis_opt.success
    return rate, axis_opt.x, primary, target, cross, matching


def advance(z, gap, rate, u, v, gamma):
    return np.exp(-rate*gap)*(z + gap*gamma*(z@u)*v)


def metrics(b, o, real_b, real_o, early_b=None):
    result = dict(branch=rms((b-o)-(real_b-real_o)), block=rms(b-real_b), continuing=rms(o-real_o))
    if early_b is not None:
        result["change"] = rms((b-early_b)-(real_b-early_b))
    return result


def fit(counts, labels, all_genes, source, hide, panel, hold_pre3=False):
    target = ONSET[1-ONSET.index(source)]
    suffix = hide-target
    groups = {}
    for i,name in enumerate(labels):
        groups.setdefault(group(name),[]).append(i)
    def trainable(key):
        return key[2] != hide and (key[0] in ("continue","baseline") or key[1] == source) and (
            not hold_pre3 or key != ("continue",0.,3))

    permitted = [i for key, inds in groups.items() if trainable(key) for i in inds]
    norm = np.log1p(1e6*counts/counts.sum(1, keepdims=True))/np.log(2)
    genes = np.argsort(-norm[permitted].mean(0), kind="stable")[:2048]
    if panel == "dynamic256":
        means = np.stack([norm[ids][:,genes].mean(0) for key,ids in groups.items()
                          if trainable(key)])
        genes = genes[np.argsort(-means.var(0), kind="stable")[:256]]
    panels = {key: norm[ids][:,genes] for key,ids in groups.items()}

    def mean_g(kind, cut, time):
        return panels[kind,cut,time].mean(0)

    base = mean_g("baseline", 1.5, 0)
    source_base = mean_g("baseline", source, 0)
    target_base = mean_g("baseline", target, 0)
    on_clock = np.array(sorted(key[2] for key in groups if key[0] == "continue" and trainable(key)))
    source_clock = np.array(sorted(key[2] for key in groups if key[:2] == ("block",source) and key[2] != hide))
    on_values = np.stack([mean_g("continue",0.,t) for t in on_clock])
    i_values = np.stack([mean_g("inhibitor",source,t) for t in source_clock])
    b_values = np.stack([mean_g("block",source,t) for t in source_clock])
    s_clock = source_clock-source
    src_diff = b_values-i_values
    samples = np.vstack((on_values-base, i_values-source_base, b_values-source_base, src_diff))
    _,_,basis = np.linalg.svd(samples, full_matrices=False)
    basis = basis[:4]
    rate_on,eq = on_fit((on_values-base)@basis.T,on_clock)

    def fore_on(z, h):
        fraction = np.exp(-rate_on*h)
        return fraction*z+(1.-fraction)*eq

    def ongoing(t):
        return interpolate(np.r_[0.,on_clock], np.vstack((base,on_values)),t)

    def inhibitor(t, c):
        ref = target_base if c == target else source_base
        return ref+interpolate(np.r_[0.,s_clock], np.vstack((np.zeros(len(base)),i_values-source_base)), t-c)

    init = np.zeros(len(basis))
    z_tgt = fore_on(init,target)
    z_src = fore_on(init,source)
    d0 = z_src + (base-source_base)@basis.T
    dz = z_tgt + (base-target_base)@basis.T
    d_values = src_diff@basis.T
    k,k_ax,u,v,beta,cfm = off_fit(d0,d_values,s_clock)
    np.testing.assert_allclose(u@v,0.,atol=1e-12,rtol=0)
    direct_eff = b_values-np.stack([ongoing(t) for t in source_clock])

    def time_effect(t, c):
        return interpolate(np.r_[0.,s_clock],np.vstack((np.zeros(len(base)),direct_eff)),t-c)

    def residual_clock(t,c):
        return interpolate(np.r_[0.,s_clock],np.vstack((d0@basis,src_diff)),t-c)

    def model(z, dt, kind):
        if kind == "axis":
            main = (z@u)*u
            return np.exp(-k*dt)*(z-main)+np.exp(-k_ax*dt)*main
        gamma = {"scalar":0., "cross":beta, "cfm":cfm}[kind]
        return advance(z,dt,k,u,v,gamma)

    ref = ongoing(hide)
    i_ref = inhibitor(hide,target)
    truth = mean_g("block",target,hide)
    actual_on = mean_g("continue",0.,hide)
    template = interpolate(source_clock,direct_eff,hide)
    gains = (-np.expm1(-rate_on*target))/(-np.expm1(-rate_on*source))
    forecasts = {
        "zero": (ref,ref), "absolute_clock": (ref+template,ref),
        "block_age_clock": (ref+time_effect(hide,target),ref),
        "residual_clock": (i_ref+residual_clock(hide,target),ref),
        "duration_scaled_clock": (i_ref+gains*residual_clock(hide,target),ref),
        "off_reference_only": (i_ref,ref),
        "source_cut": (i_ref+model(d0,suffix,"cross")@basis,ref),
    }
    for mode in ("scalar","axis","cross","cfm"):
        forecasts[mode] = (i_ref+model(dz,suffix,mode)@basis,ref)
    pure_on = base+fore_on(z_tgt,suffix)@basis
    forecasts["fully_shared"] = (forecasts["cross"][0],pure_on)
    forecasts["perfect_continuing"] = (forecasts["cross"][0],actual_on)
    if target == 5.:
        measured = (mean_g("continue",0.,3)-base)@basis.T
        from_three = fore_on(measured,target-3)
        state_with_pre3 = from_three+(base-target_base)@basis.T
        forecasts["cross_pre3"] = (i_ref+model(state_with_pre3,suffix,"cross")@basis,ref)
        forecasts["cross_pre3_shared"] = (forecasts["cross_pre3"][0],base+fore_on(from_three,suffix)@basis)
        measurement_delta = mean_g("continue",0.,3)-ongoing(3)
        forecasts["direct_pre3"] = (forecasts["residual_clock"][0]+measurement_delta,ref+measurement_delta)
        encoded_delta = (measurement_delta@basis.T)@basis
        before = np.exp(-rate_on*(target-3))*encoded_delta
        forecasts["direct_pre3_equal_state"] = (forecasts["residual_clock"][0]+np.exp(-k*suffix)*before,
                                                 ref+np.exp(-rate_on*suffix)*before)
        np.testing.assert_allclose(fore_on(fore_on(measured,1),1),fore_on(measured,2),atol=1e-12,rtol=0)
    arrays = dict(genes=all_genes[genes], base=base, ref=ref, i_ref=i_ref, truth=truth,
                  truth_on=actual_on, basis=basis, actual_block_samples=panels["block",target,hide],
                  actual_on_samples=panels["continue",0.,hide], source_cut=d0, cached=dz,
                  on_rate=rate_on, on_eq=eq, rate=k, axial_rate=k_ax, u=u, v=v, beta=beta, cfm=cfm,
                  ages=s_clock, evaluated_age=suffix, source_axis_strength=d0@u)
    observed_residual = truth-i_ref
    orthogonal_error = observed_residual-(observed_residual@basis.T)@basis
    scores = {}
    for name,(block,continue_) in forecasts.items():
        scores[name] = metrics(block,continue_,truth,actual_on)
        arrays[f"block_{name}"], arrays[f"on_{name}"] = block,continue_
    observation = {}
    if hide == 8:
        observed = mean_g("block",target,6)
        other = mean_g("block",source,6)
        z = (observed-inhibitor(6,target))@basis.T
        z_other = (other-inhibitor(6,target))@basis.T
        projected_observation = inhibitor(6,target)+z@basis
        orthogonal6 = observed-projected_observation
        initial = i_ref+residual_clock(hide,target)
        at_six = inhibitor(6,target)+residual_clock(6,target)
        direct = observed+ongoing(8)-ongoing(6)+time_effect(8,target)-time_effect(6,target)
        # The source schedule's 8 h truth is excluded. Copy its interpolated change instead.
        transport = observed+interpolate(source_clock,b_values,8)-mean_g("block",source,6)
        updates = {
            "copy_source_change": transport, "persist": observed, "clock_update": direct,
            "residual_clock_update": observed+initial-at_six,
            "projected_clock_update": direct-orthogonal6,
            "projected_residual_update": projected_observation+initial-at_six,
            "scalar_update": i_ref+model(z,2,"scalar")@basis,
            "cross_update": i_ref+model(z,2,"cross")@basis,
            "cross_swapped": i_ref+model(z_other,2,"cross")@basis,
            "cfm_update": i_ref+model(z,2,"cfm")@basis,
        }
        updates["cross_carry_orthogonal"] = updates["cross_update"] + orthogonal6
        updates["cross_swapped_carry_orthogonal"] = updates["cross_swapped"] + orthogonal6
        # Only nonzero training directions count toward the matched coordinate budget.
        replicate_residuals = np.vstack([x-x.mean(0) for key,x in panels.items() if trainable(key)])
        repeat_axes = right_after_core(replicate_residuals,basis)
        extra_group = right_after_core(samples,basis)
        retained_rank = min(len(repeat_axes),len(extra_group))
        extra_group = extra_group[:retained_rank]
        repeat_axes = repeat_axes[:retained_rank]
        for label,axes in (("group",extra_group),("repeat",repeat_axes)):
            residual = (orthogonal6@axes.T)@axes
            updates["retained_"+label+"_axes"] = updates["cross_update"]+residual
            arrays[f"retained_{label}_coordinates"] = orthogonal6@axes.T
            arrays[f"retained_{label}_basis"] = axes
        wide = np.vstack((basis,extra_group))
        wide_rate,*_ = off_fit((base+z_src@basis-source_base)@wide.T, src_diff@wide.T, s_clock)
        wide_state = (observed-inhibitor(6,target))@wide.T
        updates["wide_scalar_update"] = i_ref+np.exp(-2*wide_rate)*wide_state@wide
        arrays["wide_rate"] = wide_rate
        arrays["wide_state"] = wide_state
        arrays["observed6"] = observed
        arrays["updated_state"] = z
        arrays["swapped_state"] = z_other
        arrays["orthogonal6"] = orthogonal6
        for name,value in updates.items():
            observation[name] = metrics(value,ref,truth,actual_on,observed)
            arrays[f"updated_{name}"] = value
    coverage = "between" if min(s_clock) <= suffix <= max(s_clock) else ("early" if suffix < min(s_clock) else "late")
    return dict(onset=target, absolute_time=hide, source_ages=s_clock.tolist(), after=suffix, support=coverage,
                retained_rank=retained_rank if observation else None,
                projection_floor=rms(orthogonal_error),scores=scores, update=observation),arrays


def right_after_core(samples, core):
    residual = samples-(samples@core.T)@core
    _,singular,axes = np.linalg.svd(residual, full_matrices=False)
    real = singular > 1e-8*np.linalg.norm(samples)
    return axes[real][:4]


def main(panel_file, output):
    data = np.load(panel_file)
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for source in ONSET:
        for hide in TARGET:
            for panel in ("broad2048","dynamic256"):
                pre3_options = (False,True) if source == 1.5 else (False,)
                for pre3 in pre3_options:
                    tag = f"source{source:g}_held{hide}_{panel}"+("_pre3" if pre3 else "")
                    scores[tag], arrays = fit(data["counts"],data["names"],data["genes"],source,hide,panel,pre3)
                    np.savez_compressed(output/f"{tag}.npz",**arrays)
    (output/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
