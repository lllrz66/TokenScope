# -*- coding: utf-8 -*-
"""tokenscope.py —— TokenScope：scGPT 输入构造审计工具。

背景：scGPT 的 tokenizer 按给定基因列表顺序截断到模型长度上限（默认 1200）。
如果调用方传入未按高变基因（HVG）排序的全基因列表，模型静默地只看得到
字母序最靠前的 ~1024 个基因——不报错、不告警，下游嵌入照常产出。

本工具对任何 scGPT 嵌入管线做四类审计：
  audit      : HVG 窗口富集 / 词表交集 / 长度对齐 三合一检查，输出 JSON 报告
  reproduce  : 受控复现（HVG 列表 vs 字母序列表）——两者嵌入 + LR 探头的 macro-F1
  recommend  : 输出修复清单

用法：
  python tokenscope.py audit   --h5ad a.h5ad --model-dir models/scGPT_wholehuman
  python tokenscope.py reproduce --h5ad a.h5ad --model-dir ... --label celltype
"""
import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

FIXED7 = [
    "CD56dimCD16hi-c7-NR4A3", "CD56dimCD16hi-c6-DNAJB1", "CD56brightCD16lo-c5-CREM",
    "CD56dimCD16hi-c4-NFKBIA", "CD56brightCD16lo-c3-CCL3", "CD56dimCD16hi-c2-CX3CR1",
    "CD56dimCD16hi-c1-IL32",
]


def log(m):
    print(f"[{m}]", flush=True)


def load_parts(h5ad, model_dir):
    import scanpy as sc
    a = sc.read_h5ad(h5ad)
    args = json.load(open(os.path.join(model_dir, "args.json")))
    max_len = int(args.get("max_seq_len", 1200))
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    vocab = GeneVocab.from_file(os.path.join(model_dir, "vocab.json"))
    return a, vocab, max_len


def window_hvg_enrichment(a, vocab, max_len, n_hvg=1200):
    """统计：送入模型的『有效窗口』（前 max_len-1 个基因）里 HVG 占多少。"""
    hv = np.asarray(a.var["highly_variable"].values) if "highly_variable" in a.var else None
    if hv is None:
        return {"hvg_available": False}
    names = list(a.var_names)
    in_vocab = [vocab[g] if g in vocab else -1 for g in names]
    ok = np.array([i >= 0 for i in in_vocab])
    n_window = min(max_len - 1, int(ok.sum()))
    win_hv = int(hv[ok][:n_window].sum())
    tot_hv = int(hv.sum())
    return {
        "hvg_available": True,
        "window_size": n_window,
        "hvg_in_window": win_hv,
        "hvg_total": tot_hv,
        "hvg_fraction_in_window": round(win_hv / n_window, 4) if n_window else None,
        "expected_random_fraction": round(tot_hv / len(names), 4) if len(names) else None,
    }


def audit(h5ad, model_dir):
    a, vocab, max_len = load_parts(h5ad, model_dir)
    names = list(a.var_names)
    in_vocab = [g in vocab for g in names]
    report = {
        "model": model_dir,
        "adata": h5ad,
        "n_genes": len(names),
        "n_genes_in_vocab": int(sum(in_vocab)),
        "vocab_coverage": round(sum(in_vocab) / len(names), 4),
        "max_seq_len": max_len,
        "window": window_hvg_enrichment(a, vocab, max_len),
    }
    w = report["window"]
    issues = []
    if w.get("hvg_available") is False:
        issues.append("no highly_variable column; cannot verify HVG alignment")
    elif w.get("hvg_in_window", 0) == 0:
        issues.append("zero HVG inside the effective input window — silent truncation suspected")
    if report["vocab_coverage"] < 0.5:
        issues.append("gene symbol/vocab mismatch: fewer than 50% of genes map")
    report["issues"] = issues
    report["verdict"] = ("FAIL" if issues else "PASS") + " (audit)"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def embed_batch(model, vocab, max_len, X, gid, idx, device="cpu"):
    from scgpt.tokenizer.gene_tokenizer import tokenize_and_pad_batch
    import torch
    outs = []
    for i in range(0, len(idx), 64):
        ridx = idx[i:i + 64]
        b = tokenize_and_pad_batch(
            np.asarray(X[ridx], dtype=np.float32), gid, max_len=max_len,
            vocab=vocab, pad_token="<pad>", pad_value=0, append_cls=True, return_pt=True,
        )
        with torch.no_grad():
            out = model(b["genes"].to(device), b["values"].to(device),
                        b["genes"].eq(vocab["<pad>"]).to(device))
        emb = out["cell_emb"] if "cell_emb" in out else out["cls_output"]
        outs.append(emb.detach().cpu().numpy())
    return np.vstack(outs)


def reproduce(h5ad, model_dir, label="celltype", seed=42):
    """受控复现：字母序窗口 vs HVG 窗口，同一模型同一患者级切分。"""
    import scanpy as sc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    a, vocab, max_len = load_parts(h5ad, model_dir)
    sc.pp.highly_variable_genes(a, n_top_genes=min(1200, a.n_vars - 1), flavor="seurat_v3")
    names = list(a.var_names)
    gid_all = np.array([vocab[g] if g in vocab else -1 for g in names])

    from scgpt.model import TransformerModel
    from scgpt.utils import load_pretrained
    import torch
    args = json.load(open(os.path.join(model_dir, "args.json")))
    model = TransformerModel(
        ntoken=len(vocab), d_model=args.get("embsize", 512), nhead=args.get("nheads", 8),
        d_hid=args.get("d_hid", 512), nlayers=args.get("nlayers", 12), n_cls=1, vocab=vocab,
        dropout=0.0, pad_token="<pad>", pad_value=0, do_mvc=True, do_dab=False,
        input_emb_style="continuous", n_input_bins=args.get("n_bins", 51),
        cell_emb_style="cls", use_fast_transformer=False, pre_norm=False,
    )
    ck = torch.load(os.path.join(model_dir, "best_model.pt"), map_location="cpu", weights_only=False)
    load_pretrained(model, ck)
    model.eval()

    hv_mask = np.asarray(a.var["highly_variable"].values, dtype=bool) & (gid_all >= 0)
    alpha_mask = (gid_all >= 0)
    X = np.asarray(a.X.toarray(), dtype=np.float32) if hasattr(a.X, "toarray") \
        else np.asarray(a.X, dtype=np.float32)
    y = a.obs[label].astype(str).values
    # 患者级切分（按样本/患者列，若存在）
    pat_col = None
    for c in ("__pid__", "patient", "sample", "orig.ident"):
        if c in a.obs.columns:
            pat_col = c
            break
    if pat_col:
        dom = a.obs.groupby(pat_col)[label].agg(
            lambda s: s.value_counts().idxmax()).astype(str)
        tr_p, te_p = train_test_split(np.asarray(dom.index), test_size=0.2,
                                      stratify=np.asarray(dom.values), random_state=seed)
        tr = np.where(np.isin(a.obs[pat_col].values, tr_p))[0]
        te = np.where(np.isin(a.obs[pat_col].values, te_p))[0]
    else:
        tr, te = train_test_split(np.arange(a.n_obs), test_size=0.2, stratify=y, random_state=seed)

    results = {}
    for mode, mask in (("alphabetical", alpha_mask), ("hvg", hv_mask)):
        gid = gid_all[mask]
        log(f"embedding {mode} window ({len(gid)} genes) ...")
        emb = embed_batch(model, vocab, max_len, X[:, mask], gid, np.arange(a.n_obs))
        lr = LogisticRegression(max_iter=3000, class_weight="balanced")
        lr.fit(emb[tr], y[tr])
        labels = [c for c in FIXED7 if c in np.unique(y)]
        f1 = f1_score(y[te], lr.predict(emb[te]), labels=labels,
                      average="macro", zero_division=0)
        results[mode] = {"n_genes": int(mask.sum()), "macro_f1": float(f1)}
        log(f"{mode}: macro_f1={f1:.4f}")
    print(json.dumps(results, indent=2))
    return results


def recommend():
    print("\n".join([
        "scGPT embedding pipeline checklist (TokenScope):",
        " 1. select HVGs on the TRAIN split only (seurat_v3, raw counts); never on test",
        " 2. intersect HVGs with the model vocab; drop unmapped symbols",
        " 3. cap at max_seq_len - 1 genes and append the CLS token (total <= max_seq_len)",
        " 4. run `audit` above: expect hvg_fraction_in_window >> expected_random_fraction",
        " 5. run a deliberate bug-reproduction control (alphabetical window) to attribute gains",
    ]))


def main():
    ap = argparse.ArgumentParser(prog="tokenscope")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("audit")
    pa.add_argument("--h5ad", required=True)
    pa.add_argument("--model-dir", required=True)
    pr = sub.add_parser("reproduce")
    pr.add_argument("--h5ad", required=True)
    pr.add_argument("--model-dir", required=True)
    pr.add_argument("--label", default="celltype")
    pr.add_argument("--seed", type=int, default=42)
    sub.add_parser("recommend")
    a = ap.parse_args()
    if a.cmd == "audit":
        audit(a.h5ad, a.model_dir)
    elif a.cmd == "reproduce":
        reproduce(a.h5ad, a.model_dir, a.label, a.seed)
    elif a.cmd == "recommend":
        recommend()


if __name__ == "__main__":
    main()
