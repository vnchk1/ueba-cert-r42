"""Эксперименты: метрики, сравнение подходов, кейсы, графики.

Запуск: python src/03_experiments.py
Вход:  data/features/{daily,scores,labels,insiders_r42,users}.csv
Выход: figures/*.png, results/*.json, results/*.csv
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score

BASE = os.environ.get("AIB_WORK_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Данные и артефакты - вне папки кода: в корне проекта рядом с папкой репозитория
# либо в корне репозитория у свежего клона со скачанными данными.
if not os.path.isdir(os.path.join(BASE, "data")):
    _parent = os.path.dirname(BASE)
    if os.path.isdir(os.path.join(_parent, "data")):
        BASE = _parent
FEAT_DIR = os.path.join(BASE, "data", "features")
FIG_DIR = os.path.join(BASE, "figures")
RES_DIR = os.path.join(BASE, "results")
CLEAN_END = pd.Timestamp("2010-06-01")
PRIMARY_Q = 0.995
CASES = {"AAM0658": 1, "AAF0535": 2}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
})
C_MODEL, C_IF, C_STATIC = "#1f77b4", "#d62728", "#7f7f7f"
C_MAL = "#d62728"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def metrics(y, flag):
    tp = int(((y == 1) & (flag == 1)).sum())
    fp = int(((y == 0) & (flag == 1)).sum())
    fn = int(((y == 1) & (flag == 0)).sum())
    tn = int(((y == 0) & (flag == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "fpr": round(fpr, 6),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "alerts": tp + fp}


def user_level(df, flag_col, insiders):
    rows = []
    for _, r in insiders.iterrows():
        m = df[(df["user"] == r["user"]) & (df["day"] >= r["start"].normalize())
               & (df["day"] <= r["end"].normalize())]
        hit = m[m[flag_col] == 1]
        first = hit["day"].min() if len(hit) else pd.NaT
        rows.append({
            "user": r["user"], "scenario": int(r["scenario"]),
            "detected": int(len(hit) > 0),
            "mal_days": len(m), "flagged_days": len(hit),
            "first_detection": first,
            "days_to_detect": (first - r["start"].normalize()).days if len(hit) else None,
        })
    return pd.DataFrame(rows)


def case_figure(user, scenario, daily, scores, insiders, fname, feature, ylabel, threshold, logscale=False):
    d = daily[daily["user"] == user].set_index("day")
    s = scores[scores["user"] == user].set_index("day")
    r = insiders[insiders["user"] == user].iloc[0]
    x = d[feature]
    if feature == "bytes_sent":
        x = x.clip(lower=1)
    past = x.shift(1)
    roll = past.rolling("30D", min_periods=14)
    lo, hi = roll.quantile(0.01), roll.quantile(0.99)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    ax.fill_between(d.index, lo, hi, color=C_MODEL, alpha=0.15,
                    label="Коридор личной нормы (q01–q99, окно 30 дней)")
    ax.plot(d.index, x, lw=0.9, color="#333333", label=ylabel)
    if logscale:
        ax.set_yscale("log")
    ax.axvspan(r["start"], r["end"], color=C_MAL, alpha=0.15,
               label="Размеченный вредоносный интервал")
    flagged = s[(s["score_flag"] == 1)]
    ax.scatter(flagged.index, x.reindex(flagged.index), color=C_MAL, s=18,
               zorder=5, label="Дни, помеченные моделью")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Сотрудник {user} (сценарий {scenario}): наблюдение vs индивидуальная норма")
    ax.legend(loc="upper left", fontsize=9)
    ax2 = axes[1]
    ax2.plot(s.index, s["score"], lw=0.9, color=C_MODEL, label="Аномальный балл")
    ax2.axhline(threshold, color=C_MAL, ls="--", lw=1,
                label=f"Порог (q{PRIMARY_Q} чистого периода)")
    ax2.axvspan(r["start"], r["end"], color=C_MAL, alpha=0.15)
    ax2.set_ylabel("Балл")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    daily = pd.read_csv(os.path.join(FEAT_DIR, "daily.csv"), parse_dates=["day"])
    scores = pd.read_csv(os.path.join(FEAT_DIR, "scores.csv"), parse_dates=["day"])
    labels = pd.read_csv(os.path.join(FEAT_DIR, "labels.csv"), parse_dates=["day"])
    insiders = pd.read_csv(os.path.join(FEAT_DIR, "insiders_r42.csv"),
                           parse_dates=["start", "end"])
    with open(os.path.join(FEAT_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    df = scores.merge(labels[["user", "day", "scenario"]], on=["user", "day"], how="left")
    df["y"] = df["scenario"].notna().astype(int)
    df = df[df["warmup"] == 0].copy()
    clean = df[df["day"] < CLEAN_END]
    log(f"eval rows: {len(df)}, malicious: {df['y'].sum()}, clean-period rows: {len(clean)}")

    thresholds = {
        "model": float(clean["score"].quantile(PRIMARY_Q)),
        "iforest": float(clean["if_score"].quantile(PRIMARY_Q)),
    }
    df["score_flag"] = (df["score"] >= thresholds["model"]).astype(int)
    df["if_flag"] = (df["if_score"] >= thresholds["iforest"]).astype(int)
    df["static_flag"] = (df["static_score"] >= 1).astype(int)

    comparison = {}
    for name, col in (("Профиль (предлагаемая модель)", "score_flag"),
                      ("Isolation Forest", "if_flag"),
                      ("Статические правила", "static_flag")):
        comparison[name] = metrics(df["y"].values, df[col].values)
    pd.DataFrame(comparison).T.to_csv(os.path.join(RES_DIR, "comparison_table.csv"),
                                      encoding="utf-8-sig")

    per_scenario = {}
    for sc in (1, 2, 3):
        sub = df[(df["scenario"].isna()) | (df["scenario"] == sc)]
        per_scenario[sc] = {
            name: metrics(sub["y"].values, sub[col].values)
            for name, col in (("model", "score_flag"), ("iforest", "if_flag"),
                              ("static", "static_flag"))
        }
    with open(os.path.join(RES_DIR, "per_scenario.json"), "w", encoding="utf-8") as f:
        json.dump(per_scenario, f, ensure_ascii=False, indent=2)

    ul = {}
    for name, col in (("model", "score_flag"), ("iforest", "if_flag"), ("static", "static_flag")):
        t = user_level(df, col, insiders)
        ul[name] = t
        t.to_csv(os.path.join(RES_DIR, f"detection_users_{name}.csv"),
                 index=False, encoding="utf-8-sig")
    user_summary = {}
    for name, t in ul.items():
        by_sc = t.groupby("scenario")["detected"].agg(["sum", "count"])
        user_summary[name] = {
            "detected_total": int(t["detected"].sum()),
            "by_scenario": {int(k): [int(v["sum"]), int(v["count"])] for k, v in by_sc.iterrows()},
            "median_days_to_detect": float(t["days_to_detect"].dropna().median())
            if t["days_to_detect"].notna().any() else None,
        }

    sensitivity = []
    for q in (0.98, 0.99, 0.995, 0.999, 0.9995):
        th = float(clean["score"].quantile(q))
        m = metrics(df["y"].values, (df["score"] >= th).astype(int).values)
        sensitivity.append({"q": q, "threshold": round(th, 3), **m})
    sens_df = pd.DataFrame(sensitivity)
    sens_df.to_csv(os.path.join(RES_DIR, "sensitivity.csv"), index=False, encoding="utf-8-sig")

    pr = {}
    for name, col in (("model", "score"), ("iforest", "if_score"), ("static", "static_score")):
        p, r, _ = precision_recall_curve(df["y"], df[col])
        ap = average_precision_score(df["y"], df[col])
        pr[name] = {"precision": p.tolist(), "recall": r.tolist(), "ap": float(ap)}
    with open(os.path.join(RES_DIR, "pr_curves.json"), "w") as f:
        json.dump(pr, f)

    # --- Рисунок: распределения норма/аномалия ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    a = axes[0]
    dmal = daily.merge(labels[["user", "day"]], on=["user", "day"], how="inner")
    dnorm = daily.merge(labels[["user", "day"]], on=["user", "day"], how="left", indicator=True)
    dnorm = dnorm[dnorm["_merge"] == "left_only"]
    a.hist(dnorm["first_logon"].dropna(), bins=np.arange(0, 24.5, 0.5),
           density=True, alpha=0.6, label="Легитимные дни", color=C_MODEL)
    a.hist(dmal["first_logon"].dropna(), bins=np.arange(0, 24.5, 0.5),
           density=True, alpha=0.6, label="Вредоносные дни", color=C_MAL)
    a.set_xlabel("Время первого входа, ч")
    a.set_ylabel("Плотность")
    a.set_title("Время первого входа")
    a.legend()
    b = axes[1]
    b.hist(np.log1p(dnorm["bytes_sent"]), bins=60, density=True, alpha=0.6,
           label="Легитимные дни", color=C_MODEL)
    b.hist(np.log1p(dmal["bytes_sent"]), bins=60, density=True, alpha=0.6,
           label="Вредоносные дни", color=C_MAL)
    b.set_xlabel("ln(1 + объём исходящей почты, байт)")
    b.set_title("Объём исходящей почты")
    b.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_distributions.png"))
    plt.close(fig)

    # --- Рисунок: PR-кривые ---
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, color, label in (("model", C_MODEL, "Профиль (предлагаемая модель)"),
                               ("iforest", C_IF, "Isolation Forest"),
                               ("static", C_STATIC, "Статические правила")):
        ax.plot(pr[name]["recall"], pr[name]["precision"], color=color,
                label=f"{label} (AP={pr[name]['ap']:.3f})")
    ax.set_xlabel("Полнота (recall)")
    ax.set_ylabel("Точность (precision)")
    ax.set_title("PR-кривые, уровень «пользователь × день»")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_pr_curves.png"))
    plt.close(fig)

    # --- Рисунок: сравнение метрик ---
    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(comparison.keys())
    keys = ["precision", "recall", "f1", "fpr"]
    xpos = np.arange(len(keys))
    width = 0.25
    for i, (name, color) in enumerate(zip(names, (C_MODEL, C_IF, C_STATIC))):
        vals = [comparison[name][k] for k in keys]
        bars = ax.bar(xpos + (i - 1) * width, vals, width, label=name, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(xpos, ["Precision", "Recall", "F1", "FPR"])
    ax.set_title("Сравнение подходов (порог — q0.995 баллов чистого периода)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_comparison.png"))
    plt.close(fig)

    # --- Рисунок: чувствительность к порогу ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sens_df["q"], sens_df["recall"], "o-", color=C_MODEL, label="Полнота (recall)")
    ax.plot(sens_df["q"], sens_df["fpr"], "s-", color=C_MAL, label="FPR")
    ax.plot(sens_df["q"], sens_df["precision"], "^-", color="#2ca02c", label="Точность (precision)")
    ax.set_xscale("log")
    ax.set_xlabel("Квантиль порога по баллам чистого периода")
    ax.set_ylabel("Значение метрики")
    ax.set_title("Чувствительность модели к порогу")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_threshold.png"))
    plt.close(fig)

    # --- Кейсы ---
    scores_flagged = df[["user", "day", "score", "score_flag"]]
    case_figure("AAM0658", 1, daily, scores_flagged, insiders,
                "fig_case_AAM0658.png", "first_logon", "Время первого входа, ч",
                thresholds["model"])
    case_figure("AAF0535", 2, daily, scores_flagged, insiders,
                "fig_case_AAF0535.png", "bytes_sent", "Исходящая почта, байт/сут",
                thresholds["model"], logscale=True)

    # --- Рисунок: конвейер ---
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    boxes = [
        ("Журналы событий\nlogon / email /\nhttp / device / LDAP", 0.01),
        ("Агрегация\n«пользователь × день»\n(признаки темы + контекст)", 0.21),
        ("Индивидуальный профиль\nскользящее окно 30 дней\nквантили q01/q50/q99", 0.41),
        ("Аномальный балл\nвзвешенные превышения\nграниц + объяснение", 0.61),
        ("Порог / ранжирование\nоповещение аналитику\n(+ MITRE ATT&CK)", 0.81),
    ]
    for text, x0 in boxes:
        ax.add_patch(plt.Rectangle((x0, 0.25), 0.17, 0.55, fill=True,
                                   facecolor="#eaf2fb", edgecolor=C_MODEL, lw=1.5))
        ax.text(x0 + 0.085, 0.525, text, ha="center", va="center", fontsize=9.5)
    for x0 in (0.18, 0.38, 0.58, 0.78):
        ax.annotate("", xy=(x0 + 0.03, 0.525), xytext=(x0, 0.525),
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.annotate("", xy=(0.495, 0.25), xytext=(0.695, 0.25),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="#2ca02c",
                                connectionstyle="arc3,rad=0.35"))
    ax.text(0.595, 0.06, "обновление профиля по окну (адаптация к дрейфу)",
            ha="center", fontsize=9, color="#2ca02c")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_pipeline.png"))
    plt.close(fig)

    # --- Обоснование консервативности дневной разметки ---
    mal_daily = daily.merge(labels[["user", "day", "scenario"]], on=["user", "day"], how="inner")
    inactive = int(((mal_daily["n_logons"] == 0) & (mal_daily["n_sent"] == 0)
                    & (mal_daily["n_http"] == 0)).sum())
    label_stats = {
        "malicious_days": len(mal_daily),
        "inactive_malicious_days": inactive,
        "inactive_share": round(inactive / len(mal_daily), 4),
    }

    # --- Рисунок: обнаружение инсайдеров по сценариям (уровень пользователя) ---
    fig, ax = plt.subplots(figsize=(9, 5))
    scens = [1, 2, 3]
    xpos = np.arange(len(scens))
    width = 0.25
    for i, (name, color, label) in enumerate((
            ("model", C_MODEL, "Профиль (предлагаемая модель)"),
            ("iforest", C_IF, "Isolation Forest"),
            ("static", C_STATIC, "Статические правила"))):
        t = ul[name]
        rates = []
        for sc in scens:
            sub = t[t["scenario"] == sc]
            rates.append(sub["detected"].mean() if len(sub) else 0)
        bars = ax.bar(xpos + (i - 1) * width, rates, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8,
                     labels=[f"{r*100:.0f}%" for r in rates])
    ax.set_xticks(xpos, ["Сценарий 1\n(ночные входы + выгрузка)",
                         "Сценарий 2\n(почта на личные адреса)",
                         "Сценарий 3\n(кейлоггер, чужой ПК)"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Доля обнаруженных инсайдеров")
    ax.set_title("Обнаружение инсайдеров по сценариям (уровень пользователя)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_scenarios.png"))
    plt.close(fig)

    results = {
        "meta": meta,
        "eval_rows": len(df), "malicious_days": int(df["y"].sum()),
        "thresholds": thresholds,
        "comparison": comparison,
        "user_level": user_summary,
        "average_precision": {k: v["ap"] for k, v in pr.items()},
        "sensitivity": sensitivity,
        "label_stats": label_stats,
        "elapsed_sec": round(time.time() - t0),
    }
    with open(os.path.join(RES_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("DONE. Comparison:")
    for name, m in comparison.items():
        log(f"  {name}: P={m['precision']} R={m['recall']} F1={m['f1']} FPR={m['fpr']}")
    log(f"user-level: {json.dumps(user_summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()