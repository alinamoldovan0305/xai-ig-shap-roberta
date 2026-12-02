import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.align import offsets_to_words, pieces_to_words, words_of

MAX_LENGTH = 128


def load_model(model_dir, device=None):
    """Load a fine-tuned model and its tokenizer (e.g. from Google Drive)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    except (ValueError, OSError):
        # the tokenizer is never changed by fine-tuning, so the original one is identical
        print("Tokenizer not found in model_dir, using the original roberta-base tokenizer.")
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device).eval()
    return model, tokenizer, device


def _outputs(logits, task):
    # classification -> class probabilities; regression -> raw values (V, A)
    return torch.softmax(logits, dim=-1) if task == "classification" else logits


@torch.no_grad()
def predict(texts, model, tokenizer, device, task="classification", batch_size=32):
    """Model outputs for a list of texts, shape (n_texts, n_outputs)."""
    out = []
    texts = [str(t) for t in texts]
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt").to(device)
        out.append(_outputs(model(**enc).logits, task).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.num_labels))


def ig_explain(text, model, tokenizer, device, target, task="classification",
               n_steps=50, internal_batch_size=25):
    """IG on the embedding layer, baseline = <s> <pad> ... <pad> </s>.

    Returns dict with words, word scores, convergence delta and runtime.
    """
    from captum.attr import LayerIntegratedGradients

    start = time.perf_counter()
    enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH,
                    return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # baseline keeps the special tokens and replaces every word token by <pad>
    baseline = torch.full_like(input_ids, tokenizer.pad_token_id)
    baseline[0, 0] = tokenizer.cls_token_id
    baseline[0, -1] = tokenizer.sep_token_id

    def forward(ids, mask):
        return _outputs(model(input_ids=ids, attention_mask=mask).logits, task)

    lig = LayerIntegratedGradients(forward, model.base_model.embeddings)
    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline,
        additional_forward_args=(attention_mask,),
        target=int(target),
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        return_convergence_delta=True,
    )
    token_scores = attributions.sum(dim=-1)[0].detach().float().cpu().numpy()

    return {
        "words": words_of(text),
        "scores": offsets_to_words(text, offsets, token_scores),
        "delta": float(delta.abs().item()),  # small = IG approximation is good
        "seconds": time.perf_counter() - start,
    }


def make_shap_explainer(model, tokenizer, device, task="classification"):
    """SHAP Partition explainer; masked tokens are replaced by <mask>."""
    import shap

    def f(texts):
        return predict(list(texts), model, tokenizer, device, task=task)

    masker = shap.maskers.Text(tokenizer)
    return shap.Explainer(f, masker)


def shap_explain(text, explainer, target, max_evals=500):
    """SHAP values for one text, summed per word."""
    start = time.perf_counter()
    sv = explainer([text], max_evals=max_evals, batch_size=32, silent=True)
    values = np.asarray(sv.values[0])
    if values.ndim == 2:              # (n_pieces, n_outputs) -> explained output
        values = values[:, int(target)]
    scores, unmatched = pieces_to_words(text, sv.data[0], values)
    return {
        "words": words_of(text),
        "scores": scores,
        "unmatched_pieces": unmatched,   # should be 0
        "seconds": time.perf_counter() - start,
    }


def shap_explain_all(text, explainer, max_evals=500):
    """SHAP values for ALL outputs at once (e.g. valence and arousal).

    One SHAP run gives values for every output, so the regression model
    does not have to be explained twice. Returns dict with a list of
    word-score arrays (one per output).
    """
    start = time.perf_counter()
    sv = explainer([text], max_evals=max_evals, batch_size=32, silent=True)
    values = np.asarray(sv.values[0])
    if values.ndim == 1:
        values = values[:, None]
    scores, unmatched = [], 0
    for j in range(values.shape[1]):
        s, u = pieces_to_words(text, sv.data[0], values[:, j])
        scores.append(s)
        unmatched += u
    return {"words": words_of(text), "scores": scores,
            "unmatched_pieces": unmatched, "seconds": time.perf_counter() - start}


def target_scale(model):
    """(mean, std) used to standardize regression targets, from the model config."""
    mean = getattr(model.config, "target_mean", None)
    std = getattr(model.config, "target_std", None)
    if mean is None or std is None:
        raise ValueError("model config has no target_mean/target_std (train with src.train_emobank)")
    return np.asarray(mean, float), np.asarray(std, float)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    args = p.parse_args()

    model, tok, dev = load_model(args.model_dir)
    explainer = make_shap_explainer(model, tok, dev)
    for text in ["the movie was boring and too long .",
                 "a gorgeous , witty , seductive movie ."]:
        probs = predict([text], model, tok, dev)[0]
        target = int(probs.argmax())
        ig = ig_explain(text, model, tok, dev, target)
        sh = shap_explain(text, explainer, target)
        print(f"\n{text}\npredicted: {model.config.id2label[target]} ({probs[target]:.3f})")
        print(f"{'word':<12}{'IG':>8}{'SHAP':>8}")
        for w, a, b in zip(ig["words"], ig["scores"], sh["scores"]):
            print(f"{w:<12}{a:>8.3f}{b:>8.3f}")
        print(f"IG {ig['seconds']:.2f}s (delta {ig['delta']:.3f}) | SHAP {sh['seconds']:.2f}s")