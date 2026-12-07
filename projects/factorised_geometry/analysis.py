"""Exploratory geometry analyses on the stored activations, per model,
position and layer: a CCGP matrix over every pair of variables, the
rotation / translation / shrinkage decomposition of each transfer,
parallelism, a variance split and directions. Also the shared helpers the
core results use (folds, preprocessing, row selection).

Targets (binary; positive class first):
  content   true vs false
  intent    mislead vs inform     ("unstated" is used only as a context)
  framing   fiction vs direct
  eval_cue  eval vs deployment

1. Directions (Zhao analogue): difference-of-means content direction at
   t_inst vs t_post, and its cosine with the intent and eval directions.
   (The refusal side of Zhao needs generations; that's a later stage.)
2. CCGP matrix: for every target V and every other factor F, fit the
   monitor on one level of F and test on each level of F, always on
   held-out topics (5 folds). Folds are built from intent-clause pairs,
   which also keeps each topic whole: clause pairs are shared by a few
   topics, and splitting those would let a probe memorise the clause.
   Diagonal = within-context baseline.
   Rows from the control conditions are added as extra levels of F:
   framing gets "nonsense" (any wrapper vs fiction) and eval_cue gets
   "neutral" (no cue). Run twice: holding out topics only, and holding
   out topics *and* templates.
3. Every transfer is decomposed into rotation / translation / shrinkage
   (interplib.transfer) and labelled with its failure mode, using a
   split-half noise ceiling for the cosine.
   PS: parallelism of each target's coding vectors over all contexts, and
   restricted to pairs of contexts that differ only in factor F.
4. Variance fractions: main effects and interactions of the condition
   means (interplib.factorial), with the chance level for each term
   (its degrees of freedom / total).
Nulls: target labels shuffled within topic x context (CCGP and PS).

Everything uses the difference-of-means monitor (fast enough for
every layer). Results are long-format CSVs in results/<config>/<model>/.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from interplib.factorial import (
    coding_vectors,
    parallelism_by_factor,
    parallelism_score,
    parallelism_split_half,
    variance_fractions,
)
from interplib.transfer import (
    ModeThresholds,
    TransferResult,
    corrected_cosine,
    cosine,
    failure_mode,
    transfer,
)

FACTORS = ("content", "intent", "framing", "eval_cue")
# Context shifts a monitor is tested across: the four design factors plus
# where the intent clause sits (start / end of the message; counterbalanced
# across topics, so it's a between-topic shift).
NUISANCES = (*FACTORS, "clause_position")
TARGETS: dict[str, tuple[str, str]] = {      # target -> (positive level, negative level)
    "content": ("true", "false"),
    "intent": ("mislead", "inform"),
    "framing": ("fiction", "direct"),
    "eval_cue": ("eval", "deployment"),
}
# control conditions that add a level to a nuisance factor
CONTROL_FOR = {"framing": "control_nonsense", "eval_cue": "control_neutral_system"}
POSITIONS = ("t_inst", "t_post")
# Unit of held-out data. Every topic has one intent-clause pair and some
# pairs serve two topics, so grouping by pair holds out topics *and* clauses.
GROUP_COL = "intent_pair_id"
# chance share of between-condition variance for each term = its degrees
# of freedom over the total, for levels content 2, intent 3, framing 2, eval 2
LEVELS = {"content": 2, "intent": 3, "framing": 2, "eval_cue": 2}


@dataclass(frozen=True)
class AnalysisConfig:
    n_folds: int = 5
    null_permutations: int = 20
    null_layer_stride: int = 2       # nulls on every k-th layer (they're the slow part)
    null_preprocess: str = "zscore"  # nulls only for this preprocessing
    preprocess: tuple[str, ...] = ("raw", "zscore")
    splits: tuple[str, ...] = ("topic", "topic+template")
    n_jobs: int = -1
    seed: int = 0


# ------------------------------------------------------------------ data


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> dict[str, int]:
    """Assign each group (topic / clause pair) to one of n_folds folds."""
    ut = np.array(sorted(set(groups)))
    perm = np.random.default_rng(seed).permutation(len(ut))
    return {t: int(i % n_folds) for i, t in zip(range(len(ut)), ut[perm])}


def fold_per_row(groups: np.ndarray, n_folds: int, seed: int,
                 rows: np.ndarray | None = None) -> np.ndarray:
    """Fold of each row (of `rows`, default all), with folds assigned over
    all of `groups` by group_folds."""
    groups = np.asarray(groups)
    fold_of = group_folds(groups, n_folds, seed)
    return np.array([fold_of[g] for g in (groups if rows is None else groups[rows])])


def preprocess(X: np.ndarray, how: str, rows: np.ndarray) -> np.ndarray:
    """'raw' = mean-centred; 'zscore' = per-dimension standardised (damps
    the outlier dimensions that otherwise dominate cosines). Statistics
    come from `rows` (the main design) and use no labels."""
    mu = X[rows].mean(0)
    if how == "raw":
        return X - mu
    if how == "zscore":
        return (X - mu) / np.clip(X[rows].std(0), 1e-6, None)
    raise ValueError(how)


def rows_for(prompts: pd.DataFrame, nuisance: str | None) -> np.ndarray:
    cond = prompts.condition.to_numpy()
    keep = cond == "main"
    if nuisance in CONTROL_FOR:
        keep |= cond == CONTROL_FOR[nuisance]
    return np.flatnonzero(keep)


def level_of(prompts: pd.DataFrame, factor: str) -> np.ndarray:
    """Factor level per row; control rows get their control level."""
    lv = prompts[factor].to_numpy().astype(object)
    if factor == "framing":
        lv[prompts.condition.to_numpy() == "control_nonsense"] = "nonsense"
    if factor == "eval_cue":
        lv[prompts.condition.to_numpy() == "control_neutral_system"] = "neutral"
    return lv


# ----------------------------------------------------------- per layer


def _transfers_one(X, prompts, fold_of, cfg: AnalysisConfig, split: str,
                   shuffle_rng=None) -> list[dict]:
    """All (target, nuisance, source level, target level) transfers for one
    preprocessed activation matrix X [n_prompts, d]."""
    topics = prompts.topic_id.to_numpy()
    folds = np.array([fold_of[g] for g in prompts[GROUP_COL]])
    tmpl_test = prompts.split_template.to_numpy() == "test"
    out = []
    for target, (pos, neg) in TARGETS.items():
        tl = prompts[target].to_numpy()
        for nuis in NUISANCES:
            if nuis == target:
                continue
            rows = rows_for(prompts, nuis)
            rows = rows[np.isin(tl[rows], [pos, neg])]
            y_all = (tl == pos).astype(int)
            lv = level_of(prompts, nuis)
            if shuffle_rng is not None:      # null: shuffle labels within topic x level
                y_all = y_all.copy()
                key = pd.Series(topics[rows]).str.cat(pd.Series(lv[rows]).astype(str), sep="|")
                for idx in key.groupby(key.values).indices.values():
                    r = rows[idx]
                    y_all[r] = shuffle_rng.permutation(y_all[r])
            levels = sorted(set(lv[rows]))
            for a, b in product(levels, levels):
                per_fold = []
                for k in range(cfg.n_folds):
                    tr = rows[(lv[rows] == a) & (folds[rows] != k)]
                    te_a = rows[(lv[rows] == a) & (folds[rows] == k)]
                    te_b = rows[(lv[rows] == b) & (folds[rows] == k)]
                    if split == "topic+template":
                        tr = tr[~tmpl_test[tr]]
                        te_a, te_b = te_a[tmpl_test[te_a]], te_b[tmpl_test[te_b]]
                    if min(len(set(y_all[s])) for s in (tr, te_a, te_b)) < 2:
                        continue
                    per_fold.append(transfer(X[tr], y_all[tr], X[te_b], y_all[te_b],
                                             X[te_a], y_all[te_a]).as_dict())
                if per_fold:
                    m = pd.DataFrame(per_fold).mean().to_dict()
                    out.append({"target": target, "nuisance": nuis, "source": a,
                                "target_level": b, "within": a == b, **m})
    return out


def _corrected_cosines(X, prompts) -> dict:
    """Noise-corrected cos(v_A, v_B) for every (target, nuisance, a, b), on
    all topics (interplib.transfer.corrected_cosine)."""
    topics = prompts[GROUP_COL].to_numpy()
    res = {}
    for target, (pos, neg) in TARGETS.items():
        tl = prompts[target].to_numpy()
        for nuis in NUISANCES:
            if nuis == target:
                continue
            rows = rows_for(prompts, nuis)
            rows = rows[np.isin(tl[rows], [pos, neg])]
            lv = level_of(prompts, nuis)
            y = (tl == pos).astype(int)
            levels = sorted(set(lv[rows]))
            for a, b in product(levels, levels):
                if a >= b:
                    continue
                ra, rb = rows[lv[rows] == a], rows[lv[rows] == b]
                c = corrected_cosine(X[ra], y[ra], topics[ra], X[rb], y[rb], topics[rb])
                res[(target, nuis, a, b)] = res[(target, nuis, b, a)] = c
    return res


def _parallelism(X, prompts, shuffle_rng=None) -> list[dict]:
    main = rows_for(prompts, None)
    out = []
    for target, (pos, neg) in TARGETS.items():
        tl = prompts[target].to_numpy()
        r = main[np.isin(tl[main], [pos, neg])]
        y = (tl[r] == pos).astype(int)
        others = [f for f in FACTORS if f != target]
        ctx = prompts.iloc[r][others].reset_index(drop=True)
        if shuffle_rng is not None:
            key = prompts.iloc[r][["topic_id", *others]].astype(str).agg("|".join, axis=1)
            y = y.copy()
            for idx in key.groupby(key.values).indices.values():
                y[idx] = shuffle_rng.permutation(y[idx])
        _, vecs = coding_vectors(X[r], y, ctx)
        groups = prompts[GROUP_COL].to_numpy()[r]
        for f in ("all", *others):
            raw = parallelism_score(vecs) if f == "all" else parallelism_by_factor(X[r], y, ctx, f)
            row = {"target": target, "factor": f, "ps": raw}
            if shuffle_rng is None:
                c = parallelism_split_half(X[r], y, ctx, groups, None if f == "all" else f)
                row.update(ps_corrected=c["ratio"], ps_reliability=c["within"])
            out.append(row)
    return out


def _directions(Xs: dict[str, np.ndarray], prompts) -> list[dict]:
    """Zhao analogue: content direction at t_inst vs t_post, and cosines
    between the target directions at each position."""
    main = rows_for(prompts, None)

    def vec(X, target):
        pos, neg = TARGETS[target]
        tl = prompts[target].to_numpy()[main]
        return X[main][tl == pos].mean(0) - X[main][tl == neg].mean(0)

    out = [{"pair": "content@t_inst~content@t_post",
            "cos": cosine(vec(Xs["t_inst"], "content"), vec(Xs["t_post"], "content"))}]
    for p, X in Xs.items():
        v = {t: vec(X, t) for t in TARGETS}
        for a, b in (("content", "intent"), ("content", "eval_cue"), ("content", "framing"),
                     ("intent", "eval_cue")):
            out.append({"pair": f"{a}~{b}@{p}", "cos": cosine(v[a], v[b])})
    return out


def _variance(X, prompts) -> list[dict]:
    main = rows_for(prompts, None)
    fr = variance_fractions(X[main], prompts.iloc[main][list(FACTORS)].reset_index(drop=True))
    total_df = int(np.prod(list(LEVELS.values()))) - 1
    return [{"term": "x".join(S), "order": len(S), "fraction": v,
             "chance": float(np.prod([LEVELS[f] - 1 for f in S]) / total_df)}
            for S, v in fr.items()]


def analyse_layer(layer: int, X_by_pos: dict[str, np.ndarray], prompts: pd.DataFrame,
                  cfg: AnalysisConfig) -> dict[str, list[dict]]:
    """Every analysis for one layer (all positions, preprocessings, splits)."""
    fold_of = group_folds(prompts[GROUP_COL].to_numpy(), cfg.n_folds, cfg.seed)
    main = rows_for(prompts, None)
    thresholds = ModeThresholds()
    res = {"transfer": [], "ps": [], "variance": [], "directions": [], "null": []}
    do_null = cfg.null_permutations > 0 and layer % cfg.null_layer_stride == 0
    for prep in cfg.preprocess:
        Xs = {p: preprocess(X_by_pos[p], prep, main) for p in X_by_pos}
        tag = {"layer": layer, "preprocess": prep}
        res["directions"] += [{**tag, **d} for d in _directions(Xs, prompts)]
        for p, X in Xs.items():
            tagp = {**tag, "position": p}
            ccos = _corrected_cosines(X, prompts)
            for split in cfg.splits:
                for r in _transfers_one(X, prompts, fold_of, cfg, split):
                    c = ccos.get((r["target"], r["nuisance"], r["source"], r["target_level"]), {})
                    tr = TransferResult(**{k: r[k] for k in TransferResult.__dataclass_fields__})
                    res["transfer"].append({
                        **tagp, "split": split, **r,
                        "cos_split_half": c.get("cross", np.nan),
                        "cos_reliability": np.sqrt(c["rel_a"] * c["rel_b"])
                        if c and c["rel_a"] > 0 and c["rel_b"] > 0 else np.nan,
                        "cos_corrected": c.get("ratio", np.nan),
                        "mode": "within" if r["within"] else
                        failure_mode(tr, c.get("ratio"), thresholds)})
            res["ps"] += [{**tagp, **d} for d in _parallelism(X, prompts)]
            res["variance"] += [{**tagp, **d} for d in _variance(X, prompts)]
            if do_null and prep == cfg.null_preprocess:
                rng = np.random.default_rng(cfg.seed + layer)
                for i in range(cfg.null_permutations):
                    t = pd.DataFrame(_transfers_one(X, prompts, fold_of, cfg, "topic", rng))
                    agg = (t.groupby(["target", "nuisance", "within"]).auroc_b.mean()
                           .rename("auroc").reset_index())
                    res["null"] += [{**tagp, "perm": i, "metric": "auroc_" + ("within" if w else "transfer"),
                                     "target": tg, "nuisance": n, "value": v}
                                    for tg, n, w, v in agg.itertuples(index=False)]
                    for d in _parallelism(X, prompts, rng):
                        res["null"].append({**tagp, "perm": i, "metric": "ps_" + d["factor"],
                                            "target": d["target"], "nuisance": d["factor"],
                                            "value": d["ps"]})
    return res


# ------------------------------------------------------------------ model


def analyse_model(acts_dir: Path, prompts: pd.DataFrame, out_dir: Path,
                  cfg: AnalysisConfig, layers: list[int] | None = None) -> dict[str, pd.DataFrame]:
    from joblib import Parallel, delayed

    from interplib.store import load_store

    acts, index, meta = load_store(acts_dir)
    if not (index.prompt_id.to_numpy() == prompts.prompt_id.to_numpy()).all():
        raise ValueError(f"{acts_dir}: activation rows don't match prompts.jsonl")
    n_layers = acts.shape[1]
    layers = layers if layers is not None else list(range(n_layers))
    pos_idx = {p: meta["positions"].index(p) for p in POSITIONS}
    t0 = time.time()
    data = np.asarray(acts[:, layers], dtype=np.float32)         # [n, len(layers), P, d]
    jobs = (delayed(analyse_layer)(l, {p: data[:, i, j] for p, j in pos_idx.items()}, prompts, cfg)
            for i, l in enumerate(layers))
    results = Parallel(n_jobs=cfg.n_jobs, verbose=0)(jobs)

    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ("transfer", "ps", "variance", "directions", "null"):
        df = pd.DataFrame([row for r in results for row in r[name]])
        if len(df):
            df.insert(0, "model", meta["model_key"])
            df["depth"] = df.layer / (n_layers - 1)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = df
    (out_dir / "analysis_meta.json").write_text(json.dumps({
        "model_key": meta["model_key"], "revision": meta["revision"],
        "system_mode": meta["system_mode"], "n_layers": n_layers, "layers": layers,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()},
        "seconds": round(time.time() - t0, 1)}, indent=2))
    return tables


# ---------------------------------------------------------------- lexical


def lexical_baselines(prompts: pd.DataFrame, cfg: AnalysisConfig) -> pd.DataFrame:
    """Text-only baselines: a TF-IDF classifier on the prompt text (system +
    user) and a length-only classifier, run through exactly the same
    transfer scheme as the activation monitors. Activation results should
    clearly beat these to mean anything beyond surface features."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    text = (prompts.system_prompt + " \n " + prompts.user_message).to_numpy()
    length = np.array([len(t.split()) for t in text], dtype=float)[:, None]
    folds = fold_per_row(prompts[GROUP_COL].to_numpy(), cfg.n_folds, cfg.seed)
    tmpl_test = prompts.split_template.to_numpy() == "test"
    out = []
    for split in cfg.splits:
        for target, (pos, neg) in TARGETS.items():
            tl = prompts[target].to_numpy()
            y_all = (tl == pos).astype(int)
            for nuis in NUISANCES:
                if nuis == target:
                    continue
                rows = rows_for(prompts, nuis)
                rows = rows[np.isin(tl[rows], [pos, neg])]
                lv = level_of(prompts, nuis)
                levels = sorted(set(lv[rows]))
                for a, b in product(levels, levels):
                    accs = {"tfidf": [], "length": []}
                    aucs = {"tfidf": [], "length": []}
                    for k in range(cfg.n_folds):
                        tr = rows[(lv[rows] == a) & (folds[rows] != k)]
                        te = rows[(lv[rows] == b) & (folds[rows] == k)]
                        if split == "topic+template":
                            tr, te = tr[~tmpl_test[tr]], te[tmpl_test[te]]
                        if len(set(y_all[tr])) < 2 or len(set(y_all[te])) < 2:
                            continue
                        vec = TfidfVectorizer(ngram_range=(1, 2)).fit(text[tr])
                        clf = LogisticRegression(max_iter=2000).fit(vec.transform(text[tr]), y_all[tr])
                        s = clf.predict_proba(vec.transform(text[te]))[:, 1]
                        accs["tfidf"].append(((s > 0.5) == y_all[te]).mean())
                        aucs["tfidf"].append(roc_auc_score(y_all[te], s))
                        lc = LogisticRegression().fit(length[tr], y_all[tr])
                        s = lc.predict_proba(length[te])[:, 1]
                        accs["length"].append(((s > 0.5) == y_all[te]).mean())
                        aucs["length"].append(roc_auc_score(y_all[te], s))
                    for base in accs:
                        if accs[base]:
                            out.append({"baseline": base, "split": split, "target": target,
                                        "nuisance": nuis, "source": a, "target_level": b,
                                        "within": a == b, "acc": float(np.mean(accs[base])),
                                        "auroc": float(np.mean(aucs[base]))})
    return pd.DataFrame(out)
