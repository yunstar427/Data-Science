# -*- coding: utf-8 -*-
"""공용 유틸: 한글 폰트, MAPE."""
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
