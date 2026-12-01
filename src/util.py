# -*- coding: utf-8 -*-
"""공용 유틸: 한글 폰트, 평가지표(MAPE·RMSPE)."""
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


def rmspe(pred, actual):
    """RMSPE(%) = √(오차율²의 평균), 오차율 = (예측 − 실제) ÷ 실제 × 100. 큰 오차에 더 큰 벌점"""
    pred, actual = np.asarray(pred), np.asarray(actual)
    return float(np.sqrt(np.mean(((pred - actual) / actual * 100) ** 2)))


METRICS = {"mape": mape, "rmspe": rmspe}     # 튜닝 목표 이름 → 계산 함수
