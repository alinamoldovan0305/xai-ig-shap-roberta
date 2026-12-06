import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import (comprehensiveness_texts, describe, paired_test, random_texts,
                         spearman, topk_overlap)
from src.perturb import typo

KS = (1, 3, 5)
RANDOM_REPEATS = 5


def run_poc(sentences, labels, predict_fn, ig_fn, shap_fn, ks=KS, seed=42,
            random_repeats=RANDOM_REPEATS, log_every=10, checkpoint=None):
    probs = predict_fn(sentences)
    rows, attributions = [], []

    done = set()
    if checkpoint is not None and Path(checkpoint).exists():
        for line in Path(checkpoint).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            i = rec["row"]["id"]
            if i >= len(sentences):
                continue
            if rec["row"]["text"] != sentences[i]:
                raise ValueError(f"{checkpoint} belongs to a different run (sentence {i} differs). "
                                 "Use another --out folder or delete the old one.")
            rows.append(rec["row"])
            attributions.append(rec["attr"])
            done.add(i)
        print(f"  resuming: {len(done)} sentences already done")

    for i, (text, label) in enumerate(zip(sentences, labels)):
        if i in done:
            continue

        rng = np.random.default_rng([seed, i])
        words = text.split()
        target = int(probs[i].argmax())
        p_orig = float(probs[i][target])

        ig = ig_fn(text, target)
        sh = shap_fn(text, target)
        a, b = np.asarray(ig["scores"]), np.asarray(sh["scores"])

        row = {
            "id": i, "text": text, "n_words": len(words), "label": int(label),
            "pred": target, "p_pred": round(p_orig, 4), "correct": int(target == label),
            "ig_seconds": round(ig["seconds"], 3), "shap_seconds": round(sh["seconds"], 3),
            "ig_delta": round(ig.get("delta", np.nan), 4),
            "shap_unmatched": sh.get("unmatched_pieces", 0),
            "spearman_ig_shap": spearman(a, b),
        }

        for k in ks:
            row[f"overlap@{k}"] = topk_overlap(a, b, k)
            row[f"overlap_chance@{k}"] = min(k, len(words)) / len(words)

        texts, tags = [], []
        for k in ks:
            texts.append(comprehensiveness_texts(words, a, k)); tags.append(("ig", k))
            texts.append(comprehensiveness_texts(words, b, k)); tags.append(("shap", k))
            for t in random_texts(words, k, rng, random_repeats):
                texts.append(t); tags.append(("random", k))
        p_removed = predict_fn(texts)[:, target]
        comp = {}
        for (method, k), p in zip(tags, p_removed):
            comp.setdefault((method, k), []).append(p_orig - float(p))
        for (method, k), vals in comp.items():
            row[f"comp_{method}@{k}"] = float(np.mean(vals))

        pert, changed = typo(text, rng)
        row.update(pert_text=pert, pert_changed=",".join(map(str, changed)),
                   pert_same_pred=None, rob_spearman_ig=np.nan, rob_spearman_shap=np.nan,
                   rob_overlap3_ig=np.nan, rob_overlap3_shap=np.nan)
        pert_attr = None
        if pert is not None:
            same = int(predict_fn([pert])[0].argmax()) == target
            row["pert_same_pred"] = int(same)
            if same:
                ig2, sh2 = ig_fn(pert, target), shap_fn(pert, target)
                a2, b2 = np.asarray(ig2["scores"]), np.asarray(sh2["scores"])
                row.update(rob_spearman_ig=spearman(a, a2), rob_spearman_shap=spearman(b, b2),
                           rob_overlap3_ig=topk_overlap(a, a2, 3),
                           rob_overlap3_shap=topk_overlap(b, b2, 3))
                pert_attr = {"text": pert, "ig": _round(a2), "shap": _round(b2)}

        attr = {"id": i, "text": text, "words": words, "pred": target,
                "ig": _round(a), "shap": _round(b), "perturbed": pert_attr}
        rows.append(row)
        attributions.append(attr)
        if checkpoint is not None:
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps({"row": _jsonable(row), "attr": attr}) + "\n")
        if log_every and len(rows) % log_every == 0:
            print(f"  {len(rows)}/{len(sentences)} sentences done")

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    attributions = sorted(attributions, key=lambda a: a["id"])
    return df, attributions


def _jsonable(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, float)):
            out[k] = None if np.isnan(v) else float(v)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _round(x):
    return [round(float(v), 5) for v in x]


def summarize(df, ks=KS):
    s = {
        "n_sentences": int(len(df)),
        "model_accuracy_on_sample": round(float(df["correct"].mean()), 4),
        "runtime_seconds_per_sentence": {"ig": describe(df["ig_seconds"]),
                                         "shap": describe(df["shap_seconds"])},
        "ig_convergence_delta": describe(df["ig_delta"]),
        "shap_unmatched_pieces_total": int(df["shap_unmatched"].sum()),
    }

    s["agreement"] = {"spearman_ig_shap": describe(df["spearman_ig_shap"])}
    for k in ks:
        s["agreement"][f"overlap@{k}"] = describe(df[f"overlap@{k}"])
        s["agreement"][f"overlap@{k}_vs_chance"] = paired_test(df[f"overlap@{k}"],
                                                               df[f"overlap_chance@{k}"])

    s["faithfulness"] = {}
    for k in ks:
        ig, sh, rnd = df[f"comp_ig@{k}"], df[f"comp_shap@{k}"], df[f"comp_random@{k}"]
        s["faithfulness"][f"k={k}"] = {
            "ig": describe(ig), "shap": describe(sh), "random": describe(rnd),
            "ig_vs_random": paired_test(ig, rnd),
            "shap_vs_random": paired_test(sh, rnd),
            "ig_vs_shap": paired_test(ig, sh),
        }

    same = df[df["pert_same_pred"] == 1]
    s["robustness"] = {
        "n_perturbed": int(df["pert_text"].notna().sum()),
        "n_same_prediction": int(len(same)),
        "spearman_orig_vs_typo": {"ig": describe(same["rob_spearman_ig"]),
                                  "shap": describe(same["rob_spearman_shap"])},
        "overlap@3_orig_vs_typo": {"ig": describe(same["rob_overlap3_ig"]),
                                   "shap": describe(same["rob_overlap3_shap"])},
        "ig_vs_shap_spearman": paired_test(same["rob_spearman_ig"], same["rob_spearman_shap"]),
    }
    return s


BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_poc(df, path, ks=KS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(ks))

    ax = axes[0]
    w = 0.38
    ax.bar(x - w / 2, [df[f"overlap@{k}"].mean() for k in ks], w * 0.95, color=BLUE, label="IG vs. SHAP")
    ax.bar(x + w / 2, [df[f"overlap_chance@{k}"].mean() for k in ks], w * 0.95, color=GRAY, label="chance")
    ax.set_xticks(x, [f"top-{k}" for k in ks])
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("mean overlap", color=MUTED)
    ax.set_title("Agreement IG vs. SHAP", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    _style(ax)

    ax = axes[1]
    w = 0.27
    for j, (m, name, c) in enumerate([("ig", "IG", BLUE), ("shap", "SHAP", ORANGE), ("random", "random", GRAY)]):
        ax.bar(x + (j - 1) * w, [df[f"comp_{m}@{k}"].mean() for k in ks], w * 0.95, color=c, label=name)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, [f"remove top-{k}" for k in ks])
    ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.25)
    ax.set_ylabel("drop in predicted probability", color=MUTED)
    ax.set_title("Faithfulness (comprehensiveness)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    _style(ax)

    ax = axes[2]
    same = df[df["pert_same_pred"] == 1]
    data = [same["rob_spearman_ig"].dropna(), same["rob_spearman_shap"].dropna()]
    parts = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": INK})
    for patch, c in zip(parts["boxes"], (BLUE, ORANGE)):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xticks([1, 2], ["IG", "SHAP"])
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman original vs. typo", color=MUTED)
    ax.set_title(f"Robustness (n = {len(same)})", loc="left", fontsize=11, color=INK)
    _style(ax)

    fig.suptitle(f"Proof of concept: SST-2, n = {len(df)} sentences", x=0.01, ha="left",
                 fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _colored(words, scores):
    scores = np.asarray(scores, float)
    m = np.abs(scores).max() or 1.0
    out = []
    for w, v in zip(words, scores):
        a = min(abs(v) / m, 1.0) * 0.85
        rgb = "235,104,52" if v > 0 else "42,120,214"
        out.append(f'<span style="background:rgba({rgb},{a:.2f})" title="{v:.4f}">{html.escape(w)}</span>')
    return " ".join(out)


def examples_html(df, attributions, path, n=8, labels=("negative", "positive")):
    order = df.sort_values("spearman_ig_shap")
    pick = list(order.head(n // 2)["id"]) + list(order.tail(n - n // 2)["id"])
    by_id = {a["id"]: a for a in attributions}
    blocks = []
    for i in pick:
        a, r = by_id[i], df.loc[df["id"] == i].iloc[0]
        blocks.append(
            f"<div class='ex'><div class='meta'>#{i} · prediction: <b>{labels[a['pred']]}</b> "
            f"({r['p_pred']:.3f}) · true: {labels[int(r['label'])]} · "
            f"Spearman IG–SHAP: {r['spearman_ig_shap']:.2f} · overlap@3: {r['overlap@3']:.2f}</div>"
            f"<div class='row'><span class='m'>IG</span>{_colored(a['words'], a['ig'])}</div>"
            f"<div class='row'><span class='m'>SHAP</span>{_colored(a['words'], a['shap'])}</div></div>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>IG vs SHAP examples</title>
<style>.xai{{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#0b0b0b;background:#fcfcfb}}
.xai .ex{{border-bottom:1px solid #e6e5e1;padding:12px 0}}.xai .meta{{color:#52514e;font-size:13px;margin-bottom:6px}}
.xai .row{{line-height:2;margin:2px 0}}.xai .m{{display:inline-block;width:52px;font-weight:600;color:#52514e}}
.xai span[title]{{padding:2px 3px;border-radius:3px}}</style></head><body><div class="xai">
<h2>IG vs. SHAP: example explanations</h2>
<p style="color:#52514e">Orange = word supports the predicted class, blue = word speaks against it.
Darker = more important (scaled per row). Top: lowest agreement, bottom: highest agreement.</p>
{''.join(blocks)}</div></body></html>"""
    Path(path).write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--n", type=int, default=0,
                   help="number of SST-2 validation sentences (0 = all 872)")
    p.add_argument("--n_steps", type=int, default=50, help="IG integration steps")
    p.add_argument("--max_evals", type=int, default=500, help="SHAP model evaluations per sentence")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/poc")
    args = p.parse_args()

    from src.data import load_sst2, sample_sst2
    from src.explain import ig_explain, load_model, make_shap_explainer, predict, shap_explain

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_total = len(load_sst2()[1])
    n = args.n if args.n and args.n > 0 else n_total
    sample = sample_sst2(n=n, seed=args.seed).to_pandas()
    sentences = sample["sentence"].str.strip().tolist()
    labels = sample["label"].tolist()

    model, tok, device = load_model(args.model_dir)
    explainer = make_shap_explainer(model, tok, device)
    print(f"Model loaded on {device}. Explaining {len(sentences)} sentences ...")

    df, attributions = run_poc(
        sentences, labels,
        predict_fn=lambda texts: predict(texts, model, tok, device),
        ig_fn=lambda text, t: ig_explain(text, model, tok, device, t, n_steps=args.n_steps),
        shap_fn=lambda text, t: shap_explain(text, explainer, t, max_evals=args.max_evals),
        seed=args.seed,
        checkpoint=out / "progress.jsonl",
    )

    summary = summarize(df)
    summary["settings"] = vars(args)
    df.to_csv(out / "poc_sentences.csv", index=False)
    (out / "attributions.json").write_text(json.dumps(attributions, indent=1))
    (out / "poc_summary.json").write_text(json.dumps(summary, indent=2))
    plot_poc(df, out / "poc_metrics.png")
    examples_html(df, attributions, out / "examples.html")

    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()