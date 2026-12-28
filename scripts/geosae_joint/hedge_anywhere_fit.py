"""Choose off-cell hedges on seed 10's new people, once per score, with 5-fold cross-validation over people. Saves the plan for seeds 20-22.

    JOB=<id> CPUS=6 bash run.sh hedge_anywhere_fit hedge_anywhere_fit.py
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from common import OUTPUT, Data  # first
from final_compare import compare
from hedge import DEVELOPMENT_RUNS, GEOSCORE_KM, held_points, photo_groups
from hedge_anywhere import ARGMAX, BASELINE, SCORES, EvidenceWithGates, Rules, Searcher, error_km, information
from hedge_fit import encoding_axes
from hedge_learn import fit_picker
from hedge_point_net import SMOOTH_SCORES, fit_point_net, net_inputs

TEMPERATURES = [1.0, 1.4, 2.0, 2.8, 4.0]
SHARES = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]  # least informative share of photos that a switching rule may treat differently


def all_rules(constant):
    kinds = [("exp", s) for s in [400, GEOSCORE_KM, 6000]] + [("power", s) for s in [0.25, 0.5, 1, 1.5, 2, 3, 6]] + [("within", s) for s in [750, 2500, 5000]] + [("gauss", s) for s in [250, 500, 1000, 2000]]
    means = [("top", k) for k in [2, 3, 5, 10, 50]] + [("share", s) for s in [0.5, 0.8, 0.95, 1.0]]
    families = {where: [("best", *kind, t, where) for kind in kinds for t in TEMPERATURES] for where in ["cells", "anywhere"]}
    families["average"] = [("mean", *mean, t) for mean in means for t in [1.0, 2.0, 4.0]]
    families["average inside best cluster"] = [("cluster", size, t) for size in [250, 500, 1000, 2000, 3000] for t in [1.0, 2.0, 4.0]]
    families["shrink T=2 guess"] = [("shrink", target, alpha) for target in ["mean", "median", constant] for alpha in [0.05, 0.1, 0.25, 0.5, 0.75]]
    return families


def best_constants(truth, searcher):
    """The single point with the best mean score over these photos, for every score: what one can do knowing nothing."""
    candidates, constants = searcher.candidates["anywhere"], {}
    kilometers = 6371 * (truth @ candidates.T).clamp(-1, 1).arccos()
    for name in SCORES:
        value = {"GeoScore": lambda km: (-km / GEOSCORE_KM).exp(), "mean km": lambda km: -km, "mean square km": lambda km: -(km**2)}.get(name, lambda km: (km < int(name[1:-3])).double())(kilometers).mean(0)
        constants[name] = ("fixed", *candidates[value.argmax()].tolist())
    return constants


def main():
    begin = time.time()
    data = Data(people_seed=10)
    places, searcher = data.places, Searcher(data.places)
    evidence = EvidenceWithGates(DEVELOPMENT_RUNS["maps"], data)
    rows = torch.from_numpy((photo_groups(data, 10) == "new").nonzero()[0]).cuda()
    truth, person = held_points(data)[rows], data.held_creator[rows.cpu().numpy()]
    fold = pd.util.hash_array(person.astype("int64") + 999) % 5
    constants = best_constants(truth, searcher)
    families = all_rules(constants["GeoScore"]) | {"best constant": list(constants.values()), "argmax": [ARGMAX]}
    rules, names = Rules(evidence, rows, places, searcher), [rule for family in families.values() for rule in family]
    kilometers = []
    for i, rule in enumerate(names):
        kilometers.append(error_km(rules(rule), truth))
        if i % 50 == 0:
            print(f"{i} of {len(names)} rules, {time.time() - begin:.0f} s", flush=True)
    kilometers = np.stack(kilometers, 1)
    column = {rule: i for i, rule in enumerate(names)}
    base = kilometers[:, column[BASELINE]]
    info = information(evidence, rows, searcher)
    np.savez(OUTPUT / "hedge_anywhere_seed10.npz", kilometers=kilometers, rules=np.array([json.dumps(rule) for rule in names]), rows=rows.cpu().numpy(), person=person, **{f"info {k}": v for k, v in info.items()})

    quality = pd.read_parquet(OUTPUT / "hedge_quality.parquet").reindex(rows.cpu().numpy())
    quality = torch.from_numpy(quality.fillna(quality.median()).to_numpy(dtype=np.float32)).cuda()
    mean, axes = encoding_axes(data, 16)
    inputs, keys = net_inputs(rules, places)
    variants = {"": inputs, " + image quality": torch.cat([inputs, quality], 1), " + encoding": torch.cat([inputs, (data.held[rows].float() - mean) @ axes], 1)}
    print(f"rules done, {time.time() - begin:.0f} s", flush=True)

    results, plan = [], {}
    for score_name, score in SCORES.items():
        values = score(kilometers)  # (photos, rules)
        methods = {"argmax": score(error_km(rules(ARGMAX), truth))}
        plan[score_name] = {}

        def cross_validated(fit):
            """fit(train mask) -> function(mask) -> scores of those photos."""
            out = np.zeros(len(rows))
            for f in range(5):
                out[fold == f] = fit(fold != f)(fold == f)
            return out

        for family, members in families.items():
            columns = np.array([column[rule] for rule in members])
            pick = lambda train: columns[values[train][:, columns].mean(0).argmax()]
            methods[family] = cross_validated(lambda train: (lambda test, best=pick(train): values[test, best]))
            plan[score_name][family] = names[pick(np.ones(len(rows), bool))]

        def fit_switch(train):
            """Below a threshold on some information measure use another rule, otherwise the baseline."""
            best = (-np.inf,)
            for measure, value in info.items():
                for share in SHARES:
                    limit = np.quantile(value[train], share)
                    low = train & (value <= limit)
                    gain = (values[low] - values[low][:, [column[BASELINE]]]).sum(0)
                    if gain.max() > best[0]:
                        best = (gain.max(), measure, limit, int(gain.argmax()), share)
            return best[1:]

        def switch(train):
            measure, limit, other, _ = fit_switch(train)
            return lambda test: np.where(info[measure][test] <= limit, values[test, other], values[test, column[BASELINE]])
        methods["switch when uninformed"] = cross_validated(switch)
        measure, limit, other, share = fit_switch(np.ones(len(rows), bool))
        plan[score_name]["switch when uninformed"] = {"measure": measure, "limit": float(limit), "rule": names[other], "share": share}

        # A learned gate: which of the best rule per family to use for this photo.
        options = np.array([column[BASELINE], *(column[plan[score_name][family]] for family in families)])
        offered = torch.from_numpy(values[:, options].astype(np.float32)).cuda()
        offered = offered / offered.std() * 1000
        def gate(train):
            chosen = fit_picker(inputs[train], offered[train], hidden=64, steps=400)(inputs).cpu().numpy()
            return lambda test: values[test, options[chosen[test]]]
        methods["learned gate"] = cross_validated(gate)
        if score_name in SMOOTH_SCORES:
            for extra, x in variants.items():
                for free in [True, False] if not extra else [True]:
                    seen = []
                    def point(train):
                        model = fit_point_net(x[train], keys[train], truth[train], score_name, free=free)
                        with torch.no_grad():
                            reached = score(error_km(model(x, keys), truth))
                        seen.append(reached[train].mean() - score(base)[train].mean())
                        return lambda test: reached[test]
                    label = ("network outputs a point" if free else "network blends guesses") + extra
                    methods[label] = cross_validated(point)
                    print(f"  {score_name}, {label}: gain over T=2 on its own training people {np.mean(seen):+.2f}, on others {(methods[label] - score(base)).mean():+.2f}", flush=True)
        for method, value in methods.items():
            table = pd.concat([pd.DataFrame({"model": m, "seed": 10, "photo": np.arange(len(rows)), "person": person, "points": v}) for m, v in [("new", value), ("base", score(base))]])
            row = compare(table, "new", "base", draws=1000)
            results.append({"score": score_name, "method": method, "value": value.mean()} | {k: row[k] for k in ["gain", "low", "high", "per person", "pp low", "pp high"]})
        print(f"{score_name}, {time.time() - begin:.0f} s\n{pd.DataFrame(results).query('score == @score_name').drop(columns='score').round(2).to_string(index=False)}", flush=True)
        for family, chosen in plan[score_name].items():
            print("   ", family, chosen)
    pd.DataFrame(results).to_csv(OUTPUT / "hedge_anywhere_fit.csv", index=False)
    (OUTPUT / "hedge_anywhere_plan.json").write_text(json.dumps({"rules": plan, "constants": constants}, indent=1))


if __name__ == "__main__":
    main()
