"""Модель индивидуального профиля легитимного поведения + базовые подходы.

Запуск: python src/02_model.py
Вход:  data/features/daily.csv
Выход: data/features/scores.csv, model_params.json

Модель: для каждого пользователя по скользящему окну 30 дней (только прошлые
наблюдения, минимум 14) оцениваются квантили q01/q50/q99 каждого признака.
Аномальный балл — сумма нормированных превышений границ, взвешенная по группам
признаков. Разметка атак не используется.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE = os.environ.get("AIB_WORK_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Данные и артефакты - вне папки кода: в корне проекта рядом с папкой репозитория
# либо в корне репозитория у свежего клона со скачанными данными.
if not os.path.isdir(os.path.join(BASE, "data")):
    _parent = os.path.dirname(BASE)
    if os.path.isdir(os.path.join(_parent, "data")):
        BASE = _parent
FEAT_DIR = os.path.join(BASE, "data", "features")

WINDOW = "30D"
MIN_PERIODS = 14
Q_LO, Q_HI = 0.01, 0.99
CLIP = 5.0
CLEAN_END = "2010-06-01"  # до первого размеченного инцидента r4.2 (10.06.2010)

# feature: (transform, direction, weight, floor)
FEATURES = {
    "first_logon":     ("raw",   "both",  1.0, 1.0),
    "last_logoff":     ("raw",   "upper", 1.0, 1.0),
    "n_night_logons":  ("log1p", "upper", 1.0, 0.5),
    "bytes_sent":      ("log1p", "upper", 1.0, 0.5),
    "n_personal":      ("log1p", "upper", 1.0, 0.5),
    "n_personal_att":  ("log1p", "upper", 1.0, 0.5),
    "n_http":          ("log1p", "upper", 1.0, 0.5),
    "http_len":        ("log1p", "upper", 1.0, 0.5),
    "n_job_sites":     ("log1p", "upper", 1.0, 0.5),
    "n_leak_sites":    ("log1p", "upper", 1.0, 0.5),
    "n_ext":           ("log1p", "upper", 0.5, 0.5),
    "n_pcs":           ("log1p", "upper", 0.5, 0.5),
    "n_device":        ("log1p", "upper", 0.5, 0.5),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def transform(df):
    X = pd.DataFrame(index=df.index)
    for f, (tr, _, _, _) in FEATURES.items():
        X[f] = np.log1p(df[f]) if tr == "log1p" else df[f]
    return X


def user_scores(g, Xg):
    past = Xg.shift(1)
    # сетка пользователя непрерывна (календарные дни), поэтому 30 строк = 30 дней
    roll = past.rolling(30, min_periods=MIN_PERIODS)
    q01, q50, q99 = roll.quantile(Q_LO), roll.quantile(0.5), roll.quantile(Q_HI)
    score = pd.Series(0.0, index=g.index)
    warm = q50.isna().all(axis=1)
    ecols = {}
    for f, (_, direction, w, floor) in FEATURES.items():
        x = Xg[f]
        hi, med, lo = q99[f], q50[f], q01[f]
        e = pd.Series(0.0, index=g.index)
        scale_hi = (hi - med).clip(lower=floor)
        e_hi = ((x - hi) / scale_hi).clip(lower=0, upper=CLIP).fillna(0)
        if direction == "upper":
            e = e_hi.where(x > hi, 0.0)
        else:
            scale_lo = (med - lo).clip(lower=floor)
            e_lo = ((lo - x) / scale_lo).clip(lower=0, upper=CLIP).fillna(0)
            e = np.maximum(e_hi.where(x > hi, 0.0), e_lo.where(x < lo, 0.0))
        ecols["e_" + f] = e
        score += w * e
    score[warm] = np.nan
    E = pd.DataFrame(ecols)
    top = E.idxmax(axis=1).str.removeprefix("e_")
    top[E.max(axis=1) <= 0] = ""
    return score, E, top, warm


def main():
    t0 = time.time()
    daily = pd.read_csv(os.path.join(FEAT_DIR, "daily.csv"), parse_dates=["day"])
    daily = daily.sort_values(["user", "day"]).reset_index(drop=True)
    X = transform(daily)
    log(f"loaded {len(daily)} user-days, computing profiles...")

    scores, es, tops, warms = [], [], [], []
    for i, (user, g) in enumerate(daily.groupby("user", sort=False)):
        s, E, top, warm = user_scores(g, X.loc[g.index])
        scores.append(s)
        es.append(E)
        tops.append(top)
        warms.append(warm)
        if (i + 1) % 1000 == 0:
            log(f"profiles: {i + 1} users")
    out = daily[["user", "day"]].copy()
    out["score"] = pd.concat(scores).sort_index()
    E = pd.concat(es).sort_index()
    out = pd.concat([out, E], axis=1)
    out["top_feature"] = pd.concat(tops).sort_index()
    out["warmup"] = pd.concat(warms).sort_index().astype(int)

    log("fitting Isolation Forest on clean period...")
    clean_mask = out["day"] < pd.Timestamp(CLEAN_END)
    X_if = X.copy()
    med = X_if[clean_mask.values].median()
    X_if = X_if.fillna(med)
    iforest = IsolationForest(
        n_estimators=300, max_samples="auto", random_state=42, n_jobs=-1,
    )
    iforest.fit(X_if[clean_mask.values])
    out["if_score"] = -iforest.score_samples(X_if)

    r1 = (
        (daily["first_logon"] < 7.0)
        | (daily["first_logon"] >= 20.0)
        | ((daily["is_weekend"] == 1) & (daily["n_logons"] > 0))
    )
    r2 = daily["bytes_sent"] > 1_000_000
    r3 = (daily["n_personal"] >= 1) & (daily["n_att"] >= 3)
    out["static_score"] = r1.astype(int) + r2.astype(int) + r3.astype(int)

    out.to_csv(os.path.join(FEAT_DIR, "scores.csv"), index=False, float_format="%.4f")
    params = {
        "window": WINDOW, "min_periods": MIN_PERIODS,
        "q_lo": Q_LO, "q_hi": Q_HI, "clip": CLIP,
        "clean_end": CLEAN_END, "features": FEATURES,
        "static_rules": {
            "R1": "первый вход до 07:00 или после 20:00, либо вход в выходной",
            "R2": "исходящая почта > 1 000 000 байт/сут",
            "R3": "письмо на личный адрес и >= 3 вложений за день",
        },
        "iforest": {"n_estimators": 300, "random_state": 42, "train_period": "< " + CLEAN_END},
        "elapsed_sec": round(time.time() - t0),
    }
    with open(os.path.join(FEAT_DIR, "model_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    log(f"DONE in {params['elapsed_sec']}s")


if __name__ == "__main__":
    main()