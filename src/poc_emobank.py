import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import describe, paired_test, random_texts, remove_words, spearman, top_k, topk_overlap
from src.perturb import typo
from src.poc import BLUE, GRAY, GRID, INK, MUTED, ORANGE, _colored, _jsonable, _round, _style

KS = (1, 3, 5)
DIMS = ("V", "A")
NAMES = {"V": "valence", "A": "arousal"}
EPSILON = 0.1           # "same prediction" threshold on the 1-5 scale
RANDOM_REPEATS = 5


def run_emobank(texts, gold, predict_fn, ig_fn, shap_fn, std, ks=KS, seed=42,
                random_repeats=RANDOM_REPEATS, log_every=10, checkpoint=None):
    """predict_fn(texts) -> (n, 2) z-scores
    ig_fn(text, dim_index) -> dict(words, scores, seconds, delta)
    shap_fn(text) -> dict(words, scores=[scores_V, scores_A], seconds, unmatched_pieces)
    std: SD of V and A on the 1-5 scale (to convert the threshold EPSILON)
    """
    preds = predict_fn(texts)
    rows, attributions, done = [], [], set()

    if checkpoint is not None and Path(checkpoint).exists():
        for line in Path(checkpoint).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            i = rec["attr"]["id"]
            if i >= len(texts):
                continue
            if rec["attr"]["text"] != texts[i]:
                raise ValueError(f"{checkpoint} belongs to a different run (sentence {i} differs). "
                                 "Use another --out folder or delete the old one.")
            rows.extend(rec["rows"])
            attributions.append(rec["attr"])
            done.add(i)
        print(f"  resuming: {len(done)} sentences already done")

    for i, text in enumerate(texts):
        if i in done:
            continue
        rng = np.random.default_rng([seed, i])
        words = text.split()
        z = preds[i]

        ig = [ig_fn(text, d) for d in range(len(DIMS))]
        sh = shap_fn(text)

        # one batched model call for all removed-word texts of both dimensions
        batch, tags = [], []
        for d in range(len(DIMS)):
            a, b = np.asarray(ig[d]["scores"]), np.asarray(sh["scores"][d])
            for k in ks:
                batch.append(remove_words(words, top_k(np.abs(a), k))); tags.append((d, "ig", k))
                batch.append(remove_words(words, top_k(np.abs(b), k))); tags.append((d, "shap", k))
                for t in random_texts(words, k, rng, random_repeats):
                    batch.append(t); tags.append((d, "random", k))
        p_removed = predict_fn(batch)
        comp = {}
        for (d, m, k), p in zip(tags, p_removed):
            comp.setdefault((d, m, k), []).append(abs(float(z[d]) - float(p[d])))

        # robustness: one typo for the whole sentence
        pert, changed = typo(text, rng)
        z2 = predict_fn([pert])[0] if pert is not None else None
        same = [z2 is not None and abs(float(z2[d] - z[d])) * std[d] < EPSILON for d in range(len(DIMS))]
        ig2 = [ig_fn(pert, d) if same[d] else None for d in range(len(DIMS))]
        sh2 = shap_fn(pert) if any(same) else None

        sent_rows = []
        for d, dim in enumerate(DIMS):
            a, b = np.asarray(ig[d]["scores"]), np.asarray(sh["scores"][d])
            row = {
                "id": i, "dim": dim, "text": text, "n_words": len(words),
                "gold": float(gold[i][d]), "pred_z": round(float(z[d]), 4),
                "ig_seconds": round(ig[d]["seconds"], 3), "shap_seconds": round(sh["seconds"], 3),
                "ig_delta": round(ig[d].get("delta", np.nan), 4),
                "shap_unmatched": sh.get("unmatched_pieces", 0),
                "spearman_ig_shap": spearman(a, b),
            }
            for k in ks:
                row[f"overlap@{k}"] = topk_overlap(np.abs(a), np.abs(b), k)
                row[f"overlap_chance@{k}"] = min(k, len(words)) / len(words)
                for m in ("ig", "shap", "random"):
                    row[f"comp_{m}@{k}"] = float(np.mean(comp[(d, m, k)]))
            row.update(pert_text=pert, pert_changed=",".join(map(str, changed)),
                       pert_same_pred=None if pert is None else int(same[d]),
                       rob_spearman_ig=np.nan, rob_spearman_shap=np.nan,
                       rob_overlap3_ig=np.nan, rob_overlap3_shap=np.nan)
            if same[d]:
                a2, b2 = np.asarray(ig2[d]["scores"]), np.asarray(sh2["scores"][d])
                row.update(rob_spearman_ig=spearman(a, a2), rob_spearman_shap=spearman(b, b2),
                           rob_overlap3_ig=topk_overlap(np.abs(a), np.abs(a2), 3),
                           rob_overlap3_shap=topk_overlap(np.abs(b), np.abs(b2), 3))
            sent_rows.append(row)

        attr = {"id": i, "text": text, "words": words, "pred_z": _round(z),
                "ig": {dim: _round(ig[d]["scores"]) for d, dim in enumerate(DIMS)},
                "shap": {dim: _round(sh["scores"][d]) for d, dim in enumerate(DIMS)}}
        rows.extend(sent_rows)
        attributions.append(attr)
        if checkpoint is not None:
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps({"rows": [_jsonable(r) for r in sent_rows], "attr": attr}) + "\n")
        if log_every and len(attributions) % log_every == 0:
            print(f"  {len(attributions)}/{len(texts)} sentences done")

    df = pd.DataFrame(rows).sort_values(["id", "dim"]).reset_index(drop=True)
    return df, sorted(attributions, key=lambda a: a["id"])

METRICS_H3 = ["spearman_ig_shap", "overlap@3", "comp_ig@3", "comp_shap@3",
              "rob_spearman_ig", "rob_spearman_shap"]


def summarize(df, ks=KS):
    s = {"n_sentences": int(df["id"].nunique()),
         "runtime_seconds_per_sentence": {"ig_per_dimension": describe(df["ig_seconds"]),
                                          "shap_both_dimensions": describe(df.drop_duplicates("id")["shap_seconds"])},
         "ig_convergence_delta": describe(df["ig_delta"]),
         "shap_unmatched_pieces_total": int(df.drop_duplicates("id")["shap_unmatched"].sum())}

    for dim in DIMS:
        d = df[df["dim"] == dim]
        part = {"agreement": {"spearman_ig_shap": describe(d["spearman_ig_shap"])}, "faithfulness": {}}
        for k in ks:
            part["agreement"][f"overlap@{k}"] = describe(d[f"overlap@{k}"])
            part["agreement"][f"overlap@{k}_vs_chance"] = paired_test(d[f"overlap@{k}"], d[f"overlap_chance@{k}"])
            ig, sh, rnd = d[f"comp_ig@{k}"], d[f"comp_shap@{k}"], d[f"comp_random@{k}"]
            part["faithfulness"][f"k={k}"] = {
                "ig": describe(ig), "shap": describe(sh), "random": describe(rnd),
                "ig_vs_random": paired_test(ig, rnd), "shap_vs_random": paired_test(sh, rnd),
                "ig_vs_shap": paired_test(ig, sh)}
        same = d[d["pert_same_pred"] == 1]
        part["robustness"] = {
            "n_perturbed": int(d["pert_text"].notna().sum()), "n_same_prediction": int(len(same)),
            "spearman_orig_vs_typo": {"ig": describe(same["rob_spearman_ig"]),
                                      "shap": describe(same["rob_spearman_shap"])},
            "overlap@3_orig_vs_typo": {"ig": describe(same["rob_overlap3_ig"]),
                                       "shap": describe(same["rob_overlap3_shap"])},
            "ig_vs_shap_spearman": paired_test(same["rob_spearman_ig"], same["rob_spearman_shap"])}
        s[NAMES[dim]] = part

    # H3: valence vs. arousal on the same sentences (paired)
    wide = df.pivot(index="id", columns="dim", values=METRICS_H3)
    s["H3_valence_vs_arousal"] = {m: paired_test(wide[(m, "V")], wide[(m, "A")]) for m in METRICS_H3}
    return s


VIOLET, AMBER = "#6a4bd6", "#c98a12"


def plot_emobank(df, path, ks=KS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    V, A = df[df["dim"] == "V"], df[df["dim"] == "A"]

    ax = axes[0]
    x, w = np.arange(len(ks)), 0.27
    ax.bar(x - w, [V[f"overlap@{k}"].mean() for k in ks], w * 0.95, color=VIOLET, label="valence")
    ax.bar(x, [A[f"overlap@{k}"].mean() for k in ks], w * 0.95, color=AMBER, label="arousal")
    ax.bar(x + w, [V[f"overlap_chance@{k}"].mean() for k in ks], w * 0.95, color=GRAY, label="chance")
    ax.set_xticks(x, [f"top-{k}" for k in ks])
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("mean overlap IG vs. SHAP", color=MUTED)
    ax.set_title("Agreement IG vs. SHAP", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    _style(ax)

    ax = axes[1]
    x = np.arange(2)
    for j, (m, name, c) in enumerate([("ig", "IG", BLUE), ("shap", "SHAP", ORANGE), ("random", "random", GRAY)]):
        ax.bar(x + (j - 1) * w, [V[f"comp_{m}@3"].mean(), A[f"comp_{m}@3"].mean()], w * 0.95, color=c, label=name)
    ax.set_xticks(x, ["valence", "arousal"])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)          # room for the legend above the bars
    ax.set_ylabel("|change| after removing top-3 (SD units)", color=MUTED)
    ax.set_title("Faithfulness (comprehensiveness, k = 3)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    _style(ax)

    ax = axes[2]
    data, labels, colors = [], [], []
    for m, c in (("ig", BLUE), ("shap", ORANGE)):
        for dim, part in (("V", V), ("A", A)):
            same = part[part["pert_same_pred"] == 1]
            data.append(same[f"rob_spearman_{m}"].dropna())
            labels.append(f"{m.upper()}\n{NAMES[dim]}")
            colors.append(c)
    parts = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": INK})
    for patch, c in zip(parts["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman original vs. typo", color=MUTED)
    ax.set_title("Robustness", loc="left", fontsize=11, color=INK)
    _style(ax)

    fig.suptitle(f"EmoBank test set: n = {df['id'].nunique()} sentences", x=0.01, ha="left",
                 fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def examples_html(attributions, path, mean, std, n=8):
    """Sentences with the highest predicted arousal and the lowest predicted valence."""
    by_a = sorted(attributions, key=lambda a: -a["pred_z"][1])[: n // 2]
    by_v = sorted(attributions, key=lambda a: a["pred_z"][0])[: n - n // 2]
    blocks = []
    for a in by_a + by_v:
        v, ar = (np.asarray(a["pred_z"]) * std + mean).tolist()
        rows = "".join(
            f"<div class='row'><span class='m'>{m.upper()} {d}</span>{_colored(a['words'], a[m][d])}</div>"
            for m in ("ig", "shap") for d in DIMS)
        blocks.append(f"<div class='ex'><div class='meta'>#{a['id']} · predicted valence {v:.2f} · "
                      f"predicted arousal {ar:.2f}</div>{rows}</div>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>EmoBank examples</title>
<style>.xai{{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#0b0b0b;background:#fcfcfb}}
.xai .ex{{border-bottom:1px solid #e6e5e1;padding:12px 0}}.xai .meta{{color:#52514e;font-size:13px;margin-bottom:6px}}
.xai .row{{line-height:2;margin:2px 0}}.xai .m{{display:inline-block;width:70px;font-weight:600;color:#52514e}}
.xai span[title]{{padding:2px 3px;border-radius:3px}}</style></head><body><div class="xai">
<h2>IG vs. SHAP for valence (V) and arousal (A)</h2>
<p style="color:#52514e">Orange = word raises the predicted value, blue = word lowers it. Darker = more important (scaled per row).
Top: highest predicted arousal. Bottom: lowest predicted valence.</p>
{''.join(blocks)}</div></body></html>"""
    Path(path).write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--n", type=int, default=0, help="number of EmoBank test sentences (0 = all 1000)")
    p.add_argument("--n_steps", type=int, default=50)
    p.add_argument("--max_evals", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/poc_emobank")
    args = p.parse_args()

    from src.data import emobank_splits, sample_emobank
    from src.explain import (ig_explain, load_model, make_shap_explainer, predict,
                             shap_explain_all, target_scale)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_total = len(emobank_splits()[2])
    n = args.n if args.n and args.n > 0 else n_total
    test = sample_emobank(n=n, seed=args.seed)
    texts = test["text"].str.strip().tolist()
    gold = test[list(DIMS)].to_numpy(float)

    model, tok, device = load_model(args.model_dir)
    mean, std = target_scale(model)
    explainer = make_shap_explainer(model, tok, device, task="regression")
    print(f"Model loaded on {device}. Explaining {len(texts)} sentences (valence and arousal) ...")

    predict_fn = lambda t: predict(t, model, tok, device, task="regression")
    df, attributions = run_emobank(
        texts, gold, predict_fn=predict_fn,
        ig_fn=lambda t, d: ig_explain(t, model, tok, device, d, task="regression", n_steps=args.n_steps),
        shap_fn=lambda t: shap_explain_all(t, explainer, max_evals=args.max_evals),
        std=std, seed=args.seed, checkpoint=out / "progress.jsonl",
    )

    summary = summarize(df)
    summary["settings"] = vars(args)
    summary["target_mean"], summary["target_std"] = mean.tolist(), std.tolist()
    df.to_csv(out / "emobank_sentences.csv", index=False)
    (out / "attributions.json").write_text(json.dumps(attributions, indent=1))
    (out / "emobank_summary.json").write_text(json.dumps(summary, indent=2))
    plot_emobank(df, out / "emobank_metrics.png")
    examples_html(attributions, out / "examples.html", mean, std)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()