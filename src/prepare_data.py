# -*- coding: utf-8 -*-
"""
원자료 → data/merged.csv 재생성 (선택).
data/raw/ 에 아래 둘(또는 압축 해제한 폴더)을 두고 실행:
  - KPX 시간별 전국 전력수요량 CSV들 (연도별)
  - 기상청 ASOS 시간자료 CSV들 (연도별, cp949)
동봉된 merged.csv 가 이미 있으면 이 단계는 건너뛰어도 된다.
사용:  python src/prepare_data.py
"""
import glob
import io
import zipfile
import pathlib

import numpy as np
import pandas as pd
import holidays

import config as cfg

RAW = cfg.DATA / "raw"


def _read_kr(path_or_bytes, **kw):
    for enc in ("cp949", "utf-8-sig"):
        try:
            return pd.read_csv(path_or_bytes, encoding=enc, **kw)
        except (UnicodeDecodeError, Exception):
            if isinstance(path_or_bytes, io.BytesIO):
                path_or_bytes.seek(0)
            continue
    raise ValueError(f"인코딩 판별 실패: {path_or_bytes}")


def _iter_csvs(patterns):
    """raw 폴더의 CSV 또는 ZIP 내부 CSV 를 (이름, 바이트) 로 순회."""
    for p in sorted(glob.glob(str(RAW / "**" / "*"), recursive=True)):
        low = p.lower()
        if low.endswith(".csv") and any(k in p for k in patterns):
            yield p, open(p, "rb").read()
        elif low.endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.lower().endswith(".csv") and any(k in n for k in patterns):
                        yield n, z.read(n)


def build_demand():
    frames = []
    for name, b in _iter_csvs(["전력수요", "수요량"]):
        d = _read_kr(io.BytesIO(b)).dropna(axis=1, how="all")
        d = d.rename(columns={d.columns[0]: "날짜"}).dropna(subset=["날짜"])
        frames.append(d)
    raw = pd.concat(frames).drop_duplicates("날짜")
    raw["날짜"] = pd.to_datetime(raw["날짜"])
    raw = raw[raw["날짜"] >= "2020-01-01"]
    long = raw.melt(id_vars="날짜", var_name="시", value_name="demand")
    long["시"] = long["시"].astype(str).str.replace("시", "").astype(int)
    long["datetime"] = long["날짜"] + pd.to_timedelta(long["시"], unit="h")
    return long.dropna(subset=["demand"]).set_index("datetime")["demand"].sort_index()


def build_weather():
    cols = {"지점명": "stn", "일시": "datetime", "기온(°C)": "temp", "강수량(mm)": "rain",
            "풍속(m/s)": "wind", "습도(%)": "humid", "일조(hr)": "sun",
            "일사(MJ/m2)": "rad", "전운량(10분위)": "cloud"}
    frames = []
    for name, b in _iter_csvs(["기상", "ASOS", "asos"]):
        w = _read_kr(io.BytesIO(b), usecols=lambda c: c in cols, low_memory=False).rename(columns=cols)
        frames.append(w)
    w = pd.concat(frames, ignore_index=True)
    w["datetime"] = pd.to_datetime(w["datetime"])
    night = ~w.datetime.dt.hour.between(6, 19)
    for c in ["sun", "rad"]:
        w.loc[night, c] = w.loc[night, c].fillna(0)
    w["rain"] = w["rain"].fillna(0)
    city = (w[w.stn.isin(cfg.BIG_CITIES)]
            .groupby("datetime")[["temp", "humid", "wind", "sun", "rad", "rain", "cloud"]].mean())
    city[["sun", "rad"]] = city[["sun", "rad"]].fillna(0)
    return city.interpolate(limit_direction="both")


def main():
    demand = build_demand()
    city = build_weather()
    df = demand.to_frame().join(city, how="inner")
    df = df.dropna(subset=["temp"])
    shifted = df.index - pd.Timedelta(hours=1)
    df["date"] = shifted.normalize()
    df["hour"] = shifted.hour + 1
    df["dow"] = df["date"].dt.dayofweek
    hol = pd.to_datetime(list(holidays.KR(years=range(2020, 2027)).keys()))
    df["holiday"] = df["date"].isin(hol).astype(int)
    df["offday"] = ((df.dow >= 5) | (df.holiday == 1)).astype(int)
    df = df[df.index < "2026-01-01"].round(2)
    df.index.name = "datetime"
    df.to_csv(cfg.MERGED, encoding="utf-8")
    print(f"merged.csv 생성: {df.shape} → {cfg.MERGED}")


if __name__ == "__main__":
    main()
