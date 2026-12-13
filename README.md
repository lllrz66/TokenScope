# TokenScope

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-ready%20for%20submission-lightgrey)

**Audit scGPT embedding pipelines for silent gene-list truncation — and quantify it with a controlled reproduction.**

scGPT tokenizes a cell as a fixed-length sequence of gene tokens (default limit: 1200, including one CLS token). When a pipeline feeds a gene list that is not HVG-aligned, the tokenizer silently keeps only the alphabetically first ~1000 genes: no error, no warning, embeddings look normal, and every downstream metric is computed as usual — they are simply ~3× too low for what the model can actually do.

TokenScope detects that condition in seconds, and optionally re-embeds the same dataset with an HVG-aligned window to attribute the performance change.

## Quick start

```bash
git clone https://github.com/<user>/TokenScope.git
cd TokenScope
pip install -r requirements.txt

# 1. Audit an existing pipeline (h5ad + scGPT model dir):
python tokenscope.py audit \
  --h5ad data/GSE212890_NK_raw.h5ad \
  --model-dir /path/to/scGPT_wholehuman

# 2. Controlled reproduction (alphabetical vs HVG window, same probe):
python tokenscope.py reproduce \
  --h5ad data/GSE212890_NK_raw.h5ad \
  --model-dir /path/to/scGPT_wholehuman \
  --label celltype

# 3. Print the repair checklist:
python tokenscope.py recommend
```

`audit` emits a JSON report: vocabulary coverage, the HVG fraction inside the effective input window versus the expected random fraction, and a PASS/FAIL verdict. `reproduce` prints the probe macro-F1 under both windows on patient-level splits.

Sample `audit` output:

```json
{
  "n_genes": 28991,
  "n_genes_in_vocab": 25986,
  "vocab_coverage": 0.8963,
  "max_seq_len": 1200,
  "window": { "hvg_in_window": 0, "hvg_fraction_in_window": 0.0 },
  "issues": ["zero HVG inside the effective input window — silent truncation suspected"],
  "verdict": "FAIL (audit)"
}
```

## The failure in numbers

Pan-cancer NK atlas (Tang et al., *Cell* 2023; development subset 11,963 cells × 28,991 genes; whole-human scGPT):

| Input window | LR probe macro-F1 |
| --- | --- |
| Alphabetical (silent truncation) | **0.178** |
| HVG-aligned (1,199 HVGs + CLS = 1,200 tokens) | **0.513** |
| Deliberate bug-reproduction control (alphabetical, recomputed) | 0.186 |

A ~2.9× swing — larger than most reported method-comparison effects in the scFM benchmark literature. The gap is retained under a later frozen 7-class metric (0.18 vs 0.48–0.51).

## What TokenScope looks for

1. **HVG window enrichment** — the first `max_seq_len − 1` genes in the caller's order should be enriched for highly variable genes; depletion means the model is seeing a biologically uninformative window.
2. **Vocabulary intersection** — gene symbols must map to the model's vocabulary; unmapped symbols silently drop out of the window.
3. **Length alignment** — the caller's list must fit `max_seq_len − 1` genes + CLS; longer lists are silently truncated.

## Benchmark author checklist

1. Select HVGs on the **training split only** (seurat_v3, raw counts); never on pooled or test data.
2. Intersect HVGs with the model vocabulary; drop unmapped symbols.
3. Cap the list at `max_seq_len − 1` genes and append the CLS token.
4. Run `audit` before trusting any embedding.
5. Report a deliberate alphabetical-window control when comparing scFM against baselines.

## Repository contents

```
tokenscope.py                  # the tool (audit / reproduce / recommend)
data/GSE212890_NK_raw.h5ad     # 12k NK development set (Tang et al. 2023, GSE212890 NK subset)
results/appnote_key_numbers.csv  # the numbers behind the Application Note
requirements.txt
LICENSE
```

The scGPT model weights are not redistributed here; download them from
<https://huggingface.co/MohamedMabrouk/scGPT> (files: `best_model.pt`, `args.json`, `vocab.json`).

## 中文说明

TokenScope 审计 scGPT 嵌入管线的**静默基因列表截断**问题：当调用方传入的基因列表没有按高变基因（HVG）对齐时，tokenizer 会不报错地只保留字母序最靠前的约 1000 个基因，导致下游指标系统性低估模型能力（实测约 3 倍差距，0.178 → 0.513）。`audit` 几秒钟完成检查，`reproduce` 用对照实验把性能变化归因到输入构造，`recommend` 输出修复清单。详见随附的 Bioinformatics Application Note 投稿稿。

## License

MIT. Copyright (c) 2026 <author name>.
