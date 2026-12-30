"""Подготовка данных CERT r4.2: потоковая распаковка + агрегация «пользователь × день».

Запуск: python src/01_prepare_data.py
Вход:  data/r4.2.tar.bz2, data/answers/insiders.csv
Выход: data/features/daily.csv, users.csv, labels.csv, insiders_r42.csv, meta.json
"""
import bz2
import io
import json
import os
import tarfile
import time

import numpy as np
import pandas as pd

BASE = os.environ.get("AIB_WORK_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Данные и артефакты - вне папки кода: в корне проекта рядом с папкой репозитория
# либо в корне репозитория у свежего клона со скачанными данными.
if not os.path.isdir(os.path.join(BASE, "data")):
    _parent = os.path.dirname(BASE)
    if os.path.isdir(os.path.join(_parent, "data")):
        BASE = _parent
ARCHIVE = os.path.join(BASE, "data", "r4.2.tar.bz2")
EXTRACT_DIR = os.path.join(BASE, "data", "r4.2")
FEAT_DIR = os.path.join(BASE, "data", "features")
DATE_FMT = "%m/%d/%Y %H:%M:%S"
ORG_DOMAIN = "dtaa.com"
PERSONAL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "aol.com", "msn.com", "live.com",
    "outlook.com", "mail.com", "gmx.com", "inbox.com", "hushmail.com",
    "comcast.net", "verizon.net", "att.net", "sbcglobal.net", "earthlink.net",
    "juno.com", "netzero.net", "rocketmail.com", "ymail.com", "icloud.com",
    "me.com", "mac.com", "protonmail.com", "cox.net", "charter.net",
}
JOB_SITES = ("monster.com", "careerbuilder.com", "craigslist.org",
             "jobhuntersbible.com", "indeed.com", "simplyhired.com", "dice.com")
LEAK_SITES = ("wikileaks.org",)
NIGHT_START, NIGHT_END = 7.0, 20.0
CHUNKSIZE = 500_000

meta = {"source_rows": {}, "chunks": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class MultiBZ2Reader(io.RawIOBase):
    """Поток распаковки многопоточного (multi-stream) bz2 для tarfile r|.

    Архив r4.2 склеен из множества bz2-потоков; штатный tarfile r|bz2
    обрывается на первом из них. Читатель склеивает потоки через unused_data.
    """

    def __init__(self, path):
        self._f = open(path, "rb")
        self._d = bz2.BZ2Decompressor()
        self._buf = b""
        self._pos = 0
        self._raw_eof = False

    def readable(self):
        return True

    def seekable(self):
        return True

    def _decompress(self, raw):
        out = self._d.decompress(raw)
        while self._d.eof:
            tail = self._d.unused_data
            self._d = bz2.BZ2Decompressor()
            if tail:
                out += self._d.decompress(tail)
            else:
                break
        return out

    def _fill(self, target):
        while len(self._buf) < target and not self._raw_eof:
            raw = self._f.read(1024 * 1024)
            if not raw:
                self._raw_eof = True
                break
            self._buf += self._decompress(raw)

    def readinto(self, b):
        n = len(b)
        self._fill(n)
        take = min(n, len(self._buf))
        b[:take] = self._buf[:take]
        self._buf = self._buf[take:]
        self._pos += take
        return take

    def seek(self, pos, whence=0):
        if whence == 1:
            pos = self._pos + pos
        elif whence == 2:
            raise OSError("seek from end unsupported")
        if pos < self._pos:
            raise OSError("backward seek unsupported")
        while self._pos < pos:
            chunk = self.read(min(1024 * 1024, pos - self._pos))
            if not chunk:
                break
        return self._pos

    def tell(self):
        return self._pos

    def close(self):
        self._f.close()
        super().close()


def domains(series):
    return series.fillna("").str.lower().str.split(";").apply(
        lambda lst: [a.split("@")[-1].strip() for a in lst if "@" in a]
    )


def aggregate_http(stream):
    parts = []
    n_rows = 0
    for chunk in pd.read_csv(
        stream, chunksize=CHUNKSIZE, usecols=["date", "user", "url", "content"],
        dtype=str, engine="c",
    ):
        n_rows += len(chunk)
        day = pd.to_datetime(chunk["date"].str[:10], format="%m/%d/%Y")
        url = chunk["url"].fillna("").str.lower()
        clen = chunk["content"].fillna("").str.len()
        is_job = url.str.contains("|".join(JOB_SITES), regex=True)
        is_leak = url.str.contains("|".join(LEAK_SITES), regex=True)
        df = pd.DataFrame({
            "user": chunk["user"].to_numpy(), "day": day.to_numpy(),
            "n_http": 1, "http_len": clen.to_numpy(),
            "n_job_sites": is_job.to_numpy().astype(int),
            "n_leak_sites": is_leak.to_numpy().astype(int),
        })
        parts.append(df.groupby(["user", "day"], as_index=False).sum())
        if len(parts) % 20 == 0:
            log(f"http: {n_rows / 1e6:.1f}M rows")
            parts = [pd.concat(parts, ignore_index=True)
                     .groupby(["user", "day"], as_index=False).sum()]
    meta["source_rows"]["http"] = n_rows
    agg = pd.concat(parts, ignore_index=True)
    return agg.groupby(["user", "day"], as_index=False).sum()


def aggregate_email(path):
    parts = []
    n_rows = 0
    for chunk in pd.read_csv(
        path, chunksize=CHUNKSIZE,
        usecols=lambda c: c in ("date", "user", "to", "cc", "bcc", "size",
                                "#att", "att", "attachments"),
        dtype={"user": str, "to": str, "cc": str, "bcc": str},
    ):
        n_rows += len(chunk)
        att_col = next(c for c in ("#att", "att", "attachments") if c in chunk.columns)
        day = pd.to_datetime(chunk["date"].str[:10], format="%m/%d/%Y")
        to_d = domains(chunk["to"])
        cc_d = domains(chunk["cc"])
        bcc_d = domains(chunk["bcc"])
        all_d = [a + b + c for a, b, c in zip(to_d, cc_d, bcc_d)]
        ext = np.array([any(d != ORG_DOMAIN for d in ds) if ds else False for ds in all_d])
        pers = np.array([any(d in PERSONAL_DOMAINS for d in ds) for ds in all_d])
        att = pd.to_numeric(chunk[att_col], errors="coerce").fillna(0).astype(int)
        size = pd.to_numeric(chunk["size"], errors="coerce").fillna(0)
        df = pd.DataFrame({
            "user": chunk["user"], "day": day,
            "n_sent": 1, "bytes_sent": size, "n_att": att,
            "n_ext": ext.astype(int), "n_personal": pers.astype(int),
            "n_personal_att": att * pers,
        })
        parts.append(df.groupby(["user", "day"], as_index=False).sum())
    meta["source_rows"]["email"] = n_rows
    agg = pd.concat(parts, ignore_index=True)
    return agg.groupby(["user", "day"], as_index=False).sum()


def aggregate_logon(path):
    df = pd.read_csv(path, usecols=["date", "user", "pc", "activity"])
    meta["source_rows"]["logon"] = len(df)
    dt = pd.to_datetime(df["date"], format=DATE_FMT)
    df["day"] = dt.dt.normalize()
    df["hour"] = dt.dt.hour + dt.dt.minute / 60 + dt.dt.second / 3600
    logon = df[df["activity"] == "Logon"]
    logoff = df[df["activity"] == "Logoff"]
    g = logon.groupby(["user", "day"])
    agg = g.agg(
        first_logon=("hour", "min"),
        n_logons=("hour", "size"),
        n_pcs=("pc", "nunique"),
    ).reset_index()
    night = logon[(logon["hour"] < NIGHT_START) | (logon["hour"] >= NIGHT_END)]
    agg = agg.merge(
        night.groupby(["user", "day"]).size().rename("n_night_logons").reset_index(),
        on=["user", "day"], how="left",
    )
    last = logoff.groupby(["user", "day"])["hour"].max().rename("last_logoff").reset_index()
    agg = agg.merge(last, on=["user", "day"], how="outer")
    return agg


def aggregate_device(path):
    df = pd.read_csv(path, usecols=["date", "user", "pc", "activity"])
    meta["source_rows"]["device"] = len(df)
    df["dt"] = pd.to_datetime(df["date"], format=DATE_FMT)
    df = df.sort_values(["user", "pc", "dt"])
    grp = df.groupby(["user", "pc"])
    nxt_dt = grp["dt"].shift(-1)
    nxt_act = grp["activity"].shift(-1)
    dur = np.where(
        (df["activity"] == "Connect") & (nxt_act == "Disconnect"),
        (nxt_dt - df["dt"]).dt.total_seconds() / 60, 0,
    )
    df["day"] = df["dt"].dt.normalize()
    df["device_min"] = dur
    conn = df[df["activity"] == "Connect"]
    return conn.groupby(["user", "day"]).agg(
        n_device=("activity", "size"), device_min=("device_min", "sum"),
    ).reset_index()


def load_ldap():
    ldap_dir = os.path.join(EXTRACT_DIR, "LDAP")
    frames = []
    for name in sorted(os.listdir(ldap_dir)):
        if name.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(ldap_dir, name)))
    ldap = pd.concat(frames, ignore_index=True)
    users = ldap.drop_duplicates(subset="user_id", keep="last").set_index("user_id")
    users.index.name = "user"
    return users.reset_index()


def build_labels():
    ins = pd.read_csv(os.path.join(BASE, "data", "answers", "insiders.csv"))
    ins = ins[ins["dataset"].astype(str) == "4.2"].copy()
    ins["start"] = pd.to_datetime(ins["start"], format=DATE_FMT)
    ins["end"] = pd.to_datetime(ins["end"], format=DATE_FMT)
    rows = []
    for _, r in ins.iterrows():
        for day in pd.date_range(r["start"].normalize(), r["end"].normalize()):
            rows.append({"user": r["user"], "day": day, "scenario": int(r["scenario"])})
    labels = pd.DataFrame(rows)
    ins_out = ins[["user", "scenario", "start", "end", "details"]]
    return labels, ins_out


def main():
    os.makedirs(FEAT_DIR, exist_ok=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    small = {"logon.csv", "email.csv", "device.csv", "psychometric.csv"}
    t0 = time.time()
    http_cache = os.path.join(FEAT_DIR, "http_daily.csv")
    if os.path.exists(http_cache):
        http_agg = pd.read_csv(http_cache, parse_dates=["day"])
        with open(http_cache + ".rows", encoding="utf-8") as f:
            meta["source_rows"]["http"] = int(f.read().strip())
        log(f"loaded http cache: {len(http_agg)} user-days")
    else:
        http_agg = None
        log("streaming archive...")
        with tarfile.open(fileobj=MultiBZ2Reader(ARCHIVE), mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.replace("\\", "/")
                base = os.path.basename(name)
                if base == "http.csv":
                    log(f"aggregating http.csv in-stream ({member.size / 1e9:.1f} GB)...")
                    http_agg = aggregate_http(tar.extractfile(member))
                    http_agg.to_csv(http_cache, index=False)
                    with open(http_cache + ".rows", "w", encoding="utf-8") as f:
                        f.write(str(meta["source_rows"]["http"]))
                    log(f"http done + cached: {len(http_agg)} user-days")
                elif base in small:
                    dest = os.path.join(EXTRACT_DIR, base)
                    if os.path.exists(dest) and os.path.getsize(dest) == member.size:
                        continue
                    with tar.extractfile(member) as src, open(dest, "wb") as dst:
                        while True:
                            buf = src.read(1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                    log(f"extracted {base} ({member.size / 1e6:.0f} MB)")
                elif "/LDAP/" in name or name.startswith("LDAP/"):
                    dest_dir = os.path.join(EXTRACT_DIR, "LDAP")
                    os.makedirs(dest_dir, exist_ok=True)
                    dest = os.path.join(dest_dir, base)
                    if os.path.exists(dest):
                        continue
                    with tar.extractfile(member) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
        if http_agg is None:
            raise RuntimeError("http.csv not found in archive")

    log("aggregating logon...")
    logon_agg = aggregate_logon(os.path.join(EXTRACT_DIR, "logon.csv"))
    log("aggregating email...")
    email_agg = aggregate_email(os.path.join(EXTRACT_DIR, "email.csv"))
    log("aggregating device...")
    device_agg = aggregate_device(os.path.join(EXTRACT_DIR, "device.csv"))
    users = load_ldap()
    log(f"ldap users: {len(users)}")

    daily = logon_agg
    for agg in (email_agg, device_agg, http_agg):
        daily = daily.merge(agg, on=["user", "day"], how="outer")

    count_cols = ["n_logons", "n_night_logons", "n_pcs", "n_sent", "bytes_sent",
                  "n_att", "n_ext", "n_personal", "n_personal_att",
                  "n_device", "device_min", "n_http", "http_len",
                  "n_job_sites", "n_leak_sites"]
    log("building per-user calendar grid...")
    grids = []
    for user, g in daily.groupby("user", sort=False):
        idx = pd.date_range(g["day"].min(), g["day"].max(), name="day")
        g = g.set_index("day").reindex(idx)
        g["user"] = user
        g[count_cols] = g[count_cols].fillna(0)
        grids.append(g.reset_index())
    daily = pd.concat(grids, ignore_index=True)
    daily["is_weekend"] = (daily["day"].dt.dayofweek >= 5).astype(int)
    daily = daily.sort_values(["user", "day"]).reset_index(drop=True)

    labels, insiders = build_labels()
    daily.to_csv(os.path.join(FEAT_DIR, "daily.csv"), index=False, float_format="%.4f")
    users.to_csv(os.path.join(FEAT_DIR, "users.csv"), index=False)
    labels.to_csv(os.path.join(FEAT_DIR, "labels.csv"), index=False)
    insiders.to_csv(os.path.join(FEAT_DIR, "insiders_r42.csv"), index=False)

    meta.update({
        "n_users": int(daily["user"].nunique()),
        "n_user_days": len(daily),
        "date_min": str(daily["day"].min().date()),
        "date_max": str(daily["day"].max().date()),
        "n_insiders": len(insiders),
        "n_malicious_user_days": len(labels),
        "malicious_share": len(labels) / len(daily),
        "elapsed_sec": round(time.time() - t0),
    })
    with open(os.path.join(FEAT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log(f"DONE in {meta['elapsed_sec']}s: {meta['n_user_days']} user-days, "
        f"{meta['n_users']} users, {meta['n_malicious_user_days']} malicious days")


if __name__ == "__main__":
    main()