# -*- coding: utf-8 -*-
"""공용 유틸: 한글 폰트, 평가지표(MAPE·RMSPE 등)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager


def set_korean_font():
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if f in {x.name for x in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def mape(pred, actual):
    pred, actual = np.asarray(pred), np.asarray(actual)
    return float(np.mean(np.abs(pred - actual) / actual) * 100)


def pct_err(pred, actual):
    """시간별 오차율(%) = (예측 − 실제) ÷ 실제 × 100.  + 는 예측이 높음"""
    pred, actual = np.asarray(pred), np.asarray(actual)
    return (pred - actual) / actual * 100


def rmspe(pred, actual):
    """RMSPE(%) = √(오차율² 의 평균). 큰 오차에 더 큰 벌점을 주는 MAPE"""
    return float(np.sqrt(np.mean(pct_err(pred, actual) ** 2)))


METRIC_COLS = ["시간별", "일 최대", "평일", "주말·휴일", "공휴일만", "여름(7–8월)",
               "MSPE", "RMSPE", "공휴일 RMSPE", "|오차| 95%", "최대 |오차|"]


def metric_row(te, k, masks):
    """모델 k 의 평가지표 한 줄 (노트북 3-3 의 metric_row 와 같은 계산)
    시간별~여름: MAPE(%), MSPE: %², RMSPE·공휴일 RMSPE·|오차| 95%·최대 |오차|: %"""
    y = te.demand.values
    p = te[k].values
    r = {name: mape(p[mk], y[mk]) for name, mk in masks.items()}
    peak = te.groupby("date").agg(a=("demand", "max"), q=(k, "max"))
    r["일 최대"] = float((abs(peak.q - peak.a) / peak.a).mean() * 100)
    e = pct_err(p, y)
    hol = masks["공휴일만"]
    r["MSPE"] = float(np.mean(e ** 2))
    r["RMSPE"] = rmspe(p, y)
    r["공휴일 RMSPE"] = rmspe(p[hol], y[hol])
    r["|오차| 95%"] = float(np.quantile(np.abs(e), 0.95))
    r["최대 |오차|"] = float(np.abs(e).max())
    return r
