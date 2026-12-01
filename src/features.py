# -*- coding: utf-8 -*-
"""
변수(피처) 생성 — EDA·모델 공용.
입력: merged.csv 를 읽은 DataFrame (index=datetime 시각끝, demand+기상+달력 기본열 포함)
출력: 모델 입력 변수가 모두 붙은 DataFrame
"""
import numpy as np
import pandas as pd
import holidays

from config import HDD_BASE, CDD_BASE


def _runs(flag):
    """연속 True 구간의 길이·위치(1부터). False 는 0."""
    grp = (flag != flag.shift()).cumsum()
    length = (flag.groupby(grp).transform("size") * flag).astype(int)
    pos = ((flag.groupby(grp).cumcount() + 1) * flag).astype(int)
    return length, pos


def load_merged(path):
    # round_trip: CSV에 쓴 실수를 비트 단위까지 그대로 읽음 (노트북과 결과를 똑같이 맞추기 위해 필요)
    df = pd.read_csv(path, float_precision="round_trip")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("datetime").sort_index()


def build(df):
    """merged → 모델 변수 프레임."""
    m = df.copy()
    m["year"] = m["date"].dt.year
    m["month"] = m["date"].dt.month
    m["doy"] = m["date"].dt.dayofyear
    m["hdd"] = np.maximum(HDD_BASE - m["temp"], 0)
    m["cdd"] = np.maximum(m["temp"] - CDD_BASE, 0)

    day_temp = m.groupby("date")["temp"].mean()
    m["t_day"] = m["date"].map(day_temp)
    m["t_prev"] = m["date"].map(day_temp.shift(1))

    off = m.groupby("date")["offday"].first()
    m["prev_off"] = m["date"].map(off.shift(1))
    m["next_off"] = m["date"].map(off.shift(-1)).fillna(1)

    m["daytype"] = np.select(
        [m["holiday"] == 1, m["dow"] == 6, m["dow"] == 5, m["dow"] == 0],
        ["hol", "sun", "sat", "mon"], default="wk")

    # 연휴(연속된 쉬는 날) 길이·위치 파생변수
    daily = m.groupby("date").agg(off=("offday", "first"), hol=("holiday", "first")).sort_index()
    daily["off_run_len"], daily["off_run_pos"] = _runs(daily["off"].astype(bool))
    daily["off_run_left"] = (daily["off_run_len"] - daily["off_run_pos"]).clip(lower=0)
    daily["hol_run_len"], _ = _runs(daily["hol"].astype(bool))
    for c in ["off_run_len", "off_run_pos", "off_run_left", "hol_run_len"]:
        m[c] = m["date"].map(daily[c])

    m["lag24"] = m["demand"].shift(24)
    m["lag168"] = m["demand"].shift(168)
    return m


# 모델별 입력 변수 묶음
STREAK = ["off_run_len", "off_run_pos", "off_run_left", "hol_run_len"]
GBM_BASE = ["hour", "dow", "holiday", "prev_off", "next_off", "month", "doy", "year",
            "temp", "t_day", "t_prev", "humid", "wind", "rad", "sun", "cloud", "rain", "hdd", "cdd"]
GBM_NOLAG = GBM_BASE + STREAK
GBM_FULL = GBM_NOLAG + ["lag24", "lag168"]


def linear_design(d):
    """선형회귀용 설계행렬: 시간×요일유형 더미 + 시간대별 HDD/CDD + 추세."""
    X = pd.get_dummies(d["hour"].astype(str) + "_" + d["daytype"], dtype=float)
    H = pd.get_dummies(d["hour"], prefix="h", dtype=float)
    for c in ["hdd", "cdd"]:
        X = pd.concat([X, H.mul(d[c].values, axis=0).add_prefix(c + "_")], axis=1)
    X["trend"] = d["year"] - 2020
    X["prev_off"] = d["prev_off"].values
    X["next_off"] = d["next_off"].values
    return X


def kr_holiday_names(years):
    kr = holidays.KR(years=list(years))
    return {pd.Timestamp(k): v for k, v in kr.items()}
