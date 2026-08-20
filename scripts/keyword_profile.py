#!/usr/bin/env python3
"""Per-paper keyword profile over full texts: models, metrics, splits, imbalance, secondary flags."""
import html as htmllib
import json
import os
import re

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
CACHE = os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
TAG_RE = re.compile(r"<[^>]+>")

GROUPS = {
    "models": {
        "xgboost": r"xgboost",
        "lightgbm": r"lightgbm|light gbm",
        "catboost": r"catboost",
        "gbdt_generic": r"gradient[- ]boost|gbdt|gbm\b",
        "random_forest": r"random forest",
        "logistic_regression": r"logistic regression",
        "svm": r"\bsvm\b|support vector",
        "mlp_shallow_nn": r"\bmlp\b|multi-?layer perceptron|feed-?forward (neural )?network",
        "lstm_gru": r"\blstm\b|\bgru\b|recurrent neural",
        "transformer": r"transformer",
        "bert_family": r"\bbert\b|roberta|distilbert",
        "llm_named": r"\bgpt-?[34o5]|\bllama\b|\bqwen\b|\bgemma\b|deepseek|mistral|chatgpt|\bo[13]\b",
        "gcn": r"\bgcn\b|graph convolutional",
        "gat": r"\bgat\b|graph attention",
        "graphsage": r"graphsage|graph sage",
        "gnn_generic": r"graph neural network|\bgnn\b",
        "hetero_gnn": r"heterogeneous graph|\bhgt\b|rgcn|hetgnn",
        "temporal_gnn": r"temporal graph|tgat|tgn\b|dynamic graph",
        "hypergraph": r"hypergraph",
        "autoencoder_vae": r"auto-?encoder|\bvae\b|variational",
        "gan": r"generative adversarial|\bgans\b|ctgan|wgan|tablegan",
        "diffusion": r"diffusion model|denoising diffusion",
        "isolation_forest": r"isolation forest",
        "one_class": r"one-?class",
        "tabpfn": r"tabpfn",
        "tabnet": r"tabnet",
        "ft_transformer_tabular_dl": r"ft-?transformer|saint\b|tab-?transformer",
        "rl": r"reinforcement learning|\bppo\b|\bdqn\b|policy optimi",
        "bandit": r"bandit",
        "contrastive_ssl": r"contrastive|self-?supervised",
        "federated": r"federated",
        "diff_privacy": r"differential privacy|dp-sgd",
        "point_process": r"point process|hawkes",
        "quantum": r"quantum",
        "ensemble_stacking": r"stacking|ensemble",
    },
    "metrics": {
        "roc_auc": r"roc[- ]?auc|auc[- ]?roc|auroc|area under the (receiver|roc)|\bauc\b",
        "pr_auc": r"pr[- ]?auc|auprc|aupr\b|average precision|area under the precision",
        "f1": r"\bf1[- ]?(score|measure)?\b|macro-?f1",
        "precision_recall_basic": r"\bprecision\b|\brecall\b",
        "precision_at_k": r"precision@|recall@|p@\d|hit rate|top-?k (precision|recall|accuracy|alert)|precision at (the )?top",
        "recall_at_fpr": r"@ ?fpr|at (a )?(low |fixed )?false.?positive|fpr ?=",
        "ks_stat": r"kolmogorov|ks[- ]statistic|ks value|ks test",
        "gmean": r"g-?mean",
        "mcc": r"matthews|\bmcc\b",
        "cost_money_metrics": r"cost-?sensitive|cost matrix|monetary|dollar|savings|financial loss|money (saved|lost)",
        "alert_budget_workload": r"alert (volume|budget|rate)|review (budget|workload|capacity)|investigat\w+ (budget|capacity|queue)|(analyst|human|reviewer)s?['\u2019s]* workload|manual[- ]review workload|workload (for|of) (the )?(aml )?analysts?",
        "brier_ece_calibration": r"brier|\bece\b|expected calibration|calibrat",
        "latency_throughput": r"latency|throughput|inference time|qps\b|real-?time",
    },
    "protocol": {
        "temporal_split": r"temporal(ly)?[- ](split|hold|separa)|chronologic|time-?based split|out-?of-?time|future (transactions|period|data)|train on (earlier|past)",
        "random_split_cv": r"random(ly)? split|cross-?validation|k-?fold|train/test split|80/20|stratified (sampl|split)",
        "imbalance_handling": r"smote|oversampl|undersampl|class weight|resampl|focal loss|imbalance",
        "concept_drift": r"concept drift|distribution shift|non-?stationar|temporal shift",
        "multi_seed_ci": r"(multiple|five|ten|\d+) (random )?seeds|confidence interval|std\.? dev|standard deviation|error bars|bootstrap",
    },
    "secondary": {
        "shap_lime_xai": r"\bshap\b|shapley|\blime\b|explainab|interpretab",
        "adversarial_robust": r"adversarial|evasion|camouflage|robustness",
        "human_in_loop": r"human-?in-?the-?loop|analyst|investigator|manual review|human review",
        "online_learning": r"online learning|incremental learning|streaming",
        "graph_scalability": r"billion-?scale|million-?scale|scalab",
        "privacy": r"privacy|gdpr|confidential",
        "regulatory": r"regulat|compliance|sr 11-7|fincen|basel|aml directive",
    },
}

COMPILED = {g: {k: re.compile(p) for k, p in d.items()} for g, d in GROUPS.items()}

def get_text(pid):
    h = os.path.join(CACHE, "fulltext", pid + ".html")
    t = os.path.join(CACHE, "pdf_fallback", pid + ".txt")
    if os.path.exists(h):
        raw = open(h, encoding="utf-8", errors="replace").read()
        return " ".join(htmllib.unescape(TAG_RE.sub(" ", raw)).split())
    if os.path.exists(t):
        raw = open(t, encoding="utf-8", errors="replace").read()
        return " ".join(raw.replace("-\n", "").replace("\n", " ").split())
    return None

allc = json.load(open(os.path.join(HERE, "classified_all.json")))
out = {}
for c in allc:
    text = get_text(c["id"])
    if text is None:
        continue
    low = text.lower()
    prof = {}
    for g, pats in COMPILED.items():
        prof[g] = {k: len(p.findall(low)) for k, p in pats.items() if p.search(low)}
    out[c["id"]] = prof

json.dump(out, open(os.path.join(HERE, "keyword_profiles.json"), "w"), indent=1)
print(f"profiled {len(out)} papers")
