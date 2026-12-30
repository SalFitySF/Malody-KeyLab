"""Standalone count-score reference and regression target, no I/O or training.

Native count Y has unbounded nonnegative integer support. A candidate capacity
is a descriptive condition only. All NLLs are *negative* natural log mass.
No datasets, models, private labels, or historical results are included.
"""
from collections import defaultdict
import math
import numpy as np
from scipy.special import gammaln, betainc

SCHEMA = "zinb-positive-nll-v1"
ARMS = ("Simple", "Local", "Full", "ShuffleFit")
MASKS = ("all", "fast", "weak", "high", "rest", "tail", "gap")
ALL_MASKS = MASKS + ("8beat",)
SWAPS = ("swap1", "swap2", "swap3")
DISTRIBUTION_FIELDS = ("nll_sum", "mae_sum", "zero_brier_sum",
                       "gap_brier_sum", "mean_sum")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(x, name="counts"):
    a = np.asarray(x)
    require(a.ndim == 1 and a.dtype.kind in "iuf" and np.all(np.isfinite(a))
            and np.all(a >= 0) and np.all(a == np.floor(a)),
            name + ": nonnegative integer vector required")
    return a.astype(np.float64)


def parameters(v, n):
    a = np.asarray(v, dtype=np.float64)
    require(a.shape == (n, 3) and np.all(np.isfinite(a)),
            "finite [mu, dispersion, structural_zero] rows required")
    require(np.all(a[:, 0] > 0) and np.all(a[:, 1] >= .5)
            and np.all((a[:, 2] > 0) & (a[:, 2] < 1)),
            "invalid ZINB parameters")
    return a


def log_probability(v, y):
    """Unbounded ZINB log pmf, using the existing NB mean/dispersion convention."""
    k = counts(y)
    mu, r, pi = parameters(v, len(k)).T
    ln = (gammaln(k+r) - gammaln(r) - gammaln(k+1)
          + r*(np.log(r)-np.log(r+mu)) + k*(np.log(mu)-np.log(r+mu)))
    ordinary = np.log1p(-pi) + ln
    z = np.where(k == 0, np.logaddexp(np.log(pi), ordinary), ordinary)
    require(np.all(np.isfinite(z)) and np.all(z <= 1e-12),
            "invalid positive or nonfinite log probability")
    # Only sub-picounit roundoff at probability 1 may be canonicalized to zero.
    return np.minimum(z, 0.0)


def negative_log_likelihood(v, y):
    """The sole conversion boundary; never apply abs() to unknown-sign values."""
    out = -log_probability(v, y)
    require(np.all(np.isfinite(out)) and np.all(out >= 0), "nonnegative NLL")
    return out


def native_masks(y, capacity, fast, weak):
    y = counts(y)
    n = counts(capacity, "capacity")
    fast, weak = np.asarray(fast), np.asarray(weak)
    require(n.shape == fast.shape == weak.shape == y.shape
            and fast.dtype == weak.dtype == np.bool_, "native mask shape/type")
    tail = np.zeros(len(y), bool)
    nonzero = np.flatnonzero(y > 0)
    if len(nonzero):
        tail[nonzero[-1]+1:] = True
    return dict(all=np.ones(len(y), bool), fast=fast, weak=weak, high=y >= 6,
                rest=y == 0, tail=tail, gap=y > n)


def expect(v, capacity):
    n = counts(capacity, "capacity")
    mu, r, pi = parameters(v, len(n)).T
    mean = (1-pi)*mu
    p0 = pi+(1-pi)*np.exp(r*(np.log(r)-np.log(r+mu)))
    gap = (1-pi)*betainc(n+1, r, mu/(r+mu))
    require(all(np.all(np.isfinite(x)) for x in (mean, p0, gap))
            and np.all((p0 >= 0) & (p0 <= 1))
            and np.all((gap >= 0) & (gap <= 1)), "finite expected probabilities")
    return mean, p0, gap


def block_mae(y, mean, window):
    w = counts(window, "window IDs")
    require(w.shape == y.shape == mean.shape, "aligned windows")
    _, i = np.unique(w//4, return_inverse=True)
    error = np.abs(np.bincount(i, weights=mean)-np.bincount(i, weights=y))
    return dict(n=len(error), mae_sum=float(error.sum()))


def metrics(y, capacity, window, fast, weak, v):
    y, n = counts(y), counts(capacity)
    masks = native_masks(y, n, fast, weak)
    mu, p0, gap = expect(v, n)
    # Exactly one explicit sign conversion for every arm, stratum, and count.
    loss = negative_log_likelihood(v, y)
    out = {}
    for k, m in masks.items():
        out[k] = dict(n=int(m.sum()), native=int(y[m].sum()), mean_sum=float(mu[m].sum()),
                      nll_sum=float(loss[m].sum()), mae_sum=float(np.abs(mu[m]-y[m]).sum()),
                      zero_brier_sum=float(np.square(p0[m]-(y[m]==0)).sum()),
                      gap_brier_sum=float(np.square(gap[m]-(y[m]>n[m])).sum()),
                      pred_gt_capacity=int((mu[m]>n[m]).sum()),
                      gap_prob_sum=float(gap[m].sum()))
    out["8beat"] = block_mae(y, mu, window)
    return out


def raw_metrics(y, capacity, window, fast, weak, mean):
    """Point-estimate baselines are MAE controls, never distribution NLL controls."""
    y, n = counts(y), counts(capacity)
    m = np.asarray(mean, np.float64)
    require(m.shape == y.shape and np.all(np.isfinite(m)) and np.all(m >= 0),
            "finite nonnegative raw means")
    out = {k: dict(n=int(z.sum()), mae_sum=float(np.abs(m[z]-y[z]).sum()),
                   expected_count_sum=float(m[z].sum()))
           for k,z in native_masks(y,n,fast,weak).items()}
    out["8beat"] = block_mae(y, m, window)
    return out


def swap_metrics(y, full, swapped, changed):
    """Same native count/changed-event support; positive delta = swap worsened."""
    k = counts(y)
    m = np.asarray(changed)
    require(m.dtype == np.bool_ and m.shape == k.shape, "same changed-mask support")
    a = negative_log_likelihood(full, k)
    b = negative_log_likelihood(swapped, k)
    return dict(all=len(k), changed=int(m.sum()),
                full_nll_sum=float(a[m].sum()), swapped_nll_sum=float(b[m].sum()))


def score_edition(mother, y, capacity, window, fast, weak, predictions,
                  hard, soft, swaps):
    require(isinstance(mother, str) and bool(mother) and len(counts(y)) > 0,
            "supported edition and opaque mother")
    require(set(predictions) == set(ARMS) and set(swaps) == set(SWAPS),
            "all prespecified paired controls required")
    return dict(nll_schema=SCHEMA, group=mother,
                arms={a: metrics(y,capacity,window,fast,weak,predictions[a]) for a in ARMS},
                raw={name: raw_metrics(y,capacity,window,fast,weak,v)
                     for name,v in (("hardC", hard),("softC",soft))},
                exchange={s: swap_metrics(y,predictions["Full"],*swaps[s]) for s in SWAPS})


def nonneg(x):
    return (isinstance(x,(int,float,np.integer,np.floating))
            and not isinstance(x,(bool,np.bool_))
            and math.isfinite(float(x)) and float(x) >= 0)


def integer(x):
    return nonneg(x) and int(x) == x


def mean_by_mother(rows, func):
    groups = defaultdict(list)
    for row in rows:
        v = func(row)
        if v is not None:
            require(math.isfinite(float(v)), "finite supported edition statistic")
            groups[row["group"]].append(float(v))
    # Each supported edition equal within mother; each supported mother equal.
    # Do not pool all windows or fill unsupported strata with artificial zeroes.
    return dict(value=(math.fsum(math.fsum(v)/len(v) for v in groups.values())/
                       len(groups) if groups else None),
                mothers=len(groups))


def validate_rows(rows):
    require(bool(rows), "nonempty score cohort")
    for row in rows:
        require(row.get("nll_schema") == SCHEMA, "unversioned/legacy score cannot be consumed")
        require(isinstance(row.get("group"),str) and bool(row["group"]), "opaque mother")
        require(set(row["arms"]) == set(ARMS) and set(row["raw"]) == {"hardC","softC"}
                and set(row["exchange"]) == set(SWAPS), "paired panel schema")
        nall = row["arms"]["Full"]["all"]["n"]
        require(integer(nall) and nall > 0, "all windows supported")
        for k in ALL_MASKS:
            records = [row["arms"][a][k] for a in ARMS]
            raw = [row["raw"][a][k] for a in ("hardC","softC")]
            n = records[0]["n"]
            expected = ({"n","mae_sum"} if k=="8beat"
                        else {"n","native","mean_sum","nll_sum","mae_sum",
                              "zero_brier_sum","gap_brier_sum","pred_gt_capacity","gap_prob_sum"})
            for r in records:
                require(set(r)==expected and integer(r["n"]) and r["n"]==n and n<=nall
                        and all(nonneg(v) for v in r.values()),
                        "strict nonnegative, finite and paired count-score sums")
                if k!="8beat":
                    require(integer(r["native"]) and r["native"]==records[0]["native"]
                            and integer(r["pred_gt_capacity"]) and r["pred_gt_capacity"]<=n
                            and all(r[f]<=n+1e-9 for f in ("zero_brier_sum","gap_brier_sum","gap_prob_sum")),
                            "native support and probability totals")
                require(n>0 or all(float(v)==0 for v in r.values()), "empty support has zero sums")
            rex = {"n","mae_sum"} if k=="8beat" else {"n","mae_sum","expected_count_sum"}
            for r in raw:
                require(set(r)==rex and r["n"]==n and all(nonneg(v)for v in r.values())
                        and (n>0 or all(float(v)==0 for v in r.values())),
                        "raw MAE only; cannot invent raw NLL")
        for s in SWAPS:
            r=row["exchange"][s]
            require(set(r)=={"all","changed","full_nll_sum","swapped_nll_sum"}
                    and integer(r["all"]) and r["all"]==nall
                    and integer(r["changed"]) and r["changed"]<=nall
                    and nonneg(r["full_nll_sum"]) and nonneg(r["swapped_nll_sum"])
                    and (r["changed"]>0 or r["full_nll_sum"]==r["swapped_nll_sum"]==0),
                    "strict paired nonnegative swap loss sums")


def aggregate(rows):
    rows = list(rows)
    validate_rows(rows)
    out, raw, exchange = {}, {}, {}
    for arm in ARMS:
        out[arm]={}
        for k in ALL_MASKS:
            rr=[x["arms"][arm][k]for x in rows]
            z={f:sum(v[f] for v in rr)for f in rr[0]}
            for f in DISTRIBUTION_FIELDS:
                if f in z:
                    z["macro_"+f.replace("_sum","")]=mean_by_mother(
                        rows,lambda x: x["arms"][arm][k][f]/x["arms"][arm][k]["n"]
                        if x["arms"][arm][k]["n"] else None)
            if "mean_sum"in z:
                z["macro_mass"]=mean_by_mother(rows,lambda x:x["arms"][arm][k]["mean_sum"])
            out[arm][k]=z
    for a in ("hardC","softC"):
        raw[a]={k:dict(n=sum(x["raw"][a][k]["n"] for x in rows),
                         macro_mae=mean_by_mother(
                            rows,lambda x:x["raw"][a][k]["mae_sum"]/x["raw"][a][k]["n"]
                            if x["raw"][a][k]["n"] else None)) for k in ALL_MASKS}
    for k in SWAPS:
        rr=[x["exchange"][k]for x in rows]
        z={f:sum(v[f]for v in rr)for f in rr[0]}
        z["macro_delta_nll"]=mean_by_mother(rows,lambda x:
            (x["exchange"][k]["swapped_nll_sum"]-x["exchange"][k]["full_nll_sum"])/
            x["exchange"][k]["changed"] if x["exchange"][k]["changed"]else None)
        moms={x["group"]for x in rows}
        z["mothers_ge50pct"]=sum(
            sum(x["exchange"][k]["changed"]for x in rows if x["group"]==m)>=
            .5*sum(x["exchange"][k]["all"]for x in rows if x["group"]==m)for m in moms)
        z["support"]=z["changed"]>=.5*z["all"] and z["mothers_ge50pct"]>=20
        exchange[k]=z
    return dict(nll_schema=SCHEMA,arms=out,raw=raw,exchange=exchange)


def relative_gain(full, baseline, fraction):
    """A relative reduction needs a strictly positive baseline and actual decrease.

    0 vs 0 is not a relative improvement: denominator zero means undefined.
    Relative tolerance only avoids granting a fake gain for near-zero baselines.
    """
    require(nonneg(fraction) and 0<fraction<1,"positive fractional gain")
    return bool(nonneg(full) and nonneg(baseline) and baseline>0 and full<baseline
                and full/baseline <= 1-fraction+1e-12)


def noninferior(full, baseline, tol=1e-9):
    return bool(nonneg(full) and nonneg(baseline) and full<=baseline+tol)


def decision(summary, components, leave):
    """Synthetic-only reference evaluation of the existing gate directions.

    No files, fit, prediction, score runs, or promotion are authorized here.
    """
    require(len(components)==3 and all(z.get("nll_schema")==SCHEMA
            for z in [summary,*components,leave]), "three component and versioned summaries")
    def val(z,a,k,name):
        return z["arms"][a][k]["macro_"+name]["value"]
    def nll(z,a,k):
        v=val(z,a,k,"nll")
        require(v is None or nonneg(v),"negative/nonfinite NLL summary rejected")
        return v
    # Reject sign-invalid summaries in every arm and stratum before evaluating gates.
    for z in [summary,*components,leave]:
        for a in ARMS:
            for k in MASKS:nll(z,a,k)
        for r in z["exchange"].values():
            require(nonneg(r["full_nll_sum"]) and nonneg(r["swapped_nll_sum"]),
                    "negative/nonfinite exchange NLL rejected")
    s=summary;g={}
    for a,delta in (("Simple",.05),("Local",.05),("ShuffleFit",.02)):
        g["full_NLL_vs_"+a+"_relative_gain"]=relative_gain(nll(s,"Full","all"),nll(s,a,"all"),delta)
    for k in ("all","8beat"):
        for a in ("Simple","Local"):
            g["full_MAE_"+k+"_vs_"+a]=noninferior(val(s,"Full",k,"mae"),val(s,a,k,"mae"))
        for a in ("hardC","softC"):
            g["full_MAE_"+k+"_vs_raw_"+a]=noninferior(val(s,"Full",k,"mae"),s["raw"][a][k]["macro_mae"]["value"])
    for k in ("fast","weak","high","rest","gap"):
        g[k+"_NLL_keep_vs_Local"]=noninferior(nll(s,"Full",k),nll(s,"Local",k))
        g[k+"_MAE_keep_vs_Local"]=noninferior(val(s,"Full",k,"mae"),val(s,"Local",k,"mae"))
    g["A_gt_n_supported_50_windows_8_mothers"]=s["arms"]["Full"]["gap"]["n"]>=50 and s["arms"]["Full"]["gap"]["macro_nll"]["mothers"]>=8
    g["gap_event_brier_keep"]=noninferior(val(s,"Full","all","gap_brier"),val(s,"Local","all","gap_brier"))
    g["rest_probability_brier_keep"]=noninferior(val(s,"Full","all","zero_brier"),val(s,"Local","all","zero_brier"))
    g["terminal_editorial_empty_mass_keep"]=s["arms"]["Full"]["tail"]["macro_mae"]["mothers"]>=8 and noninferior(s["arms"]["Full"]["tail"]["macro_mass"]["value"],s["arms"]["Local"]["tail"]["macro_mass"]["value"])
    comp=[(nll(z,"Full","all"),nll(z,"Local","all"))for z in components]
    g["components_two_of_three_and_each_loss_le5pct"]=all(x is not None and y is not None for x,y in comp) and sum(x<y for x,y in comp)>=2 and all(x<=1.05*y for x,y in comp)
    x,y=nll(leave,"Full","all"),nll(leave,"Local","all")
    g["leave_largest_component_positive"]=x is not None and y is not None and x<y
    g["three_matched_context_swaps_supported_and_harmful"]=set(s["exchange"])==set(SWAPS) and all(v["support"] and v["macro_delta_nll"]["value"] is not None and math.isfinite(v["macro_delta_nll"]["value"]) and v["macro_delta_nll"]["value"]>0 for v in s["exchange"].values())
    return dict(nll_schema=SCHEMA,gates={k:bool(v)for k,v in g.items()},passed=all(g.values()),
                native_count_demand_only=True,no_chart_or_promotion=True)
