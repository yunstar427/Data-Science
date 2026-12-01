# -*- coding: utf-8 -*-
"""outputs/ 의 결과 표(CSV)를 그래프(PNG)로 바꿉니다. 원본 데이터·노트북 실행 없이 몇 초면 끝납니다.

입력:  outputs/일별_설명변수_전력수요.csv, outputs/월별_요약.csv
출력:  outputs/그래프1_일별_수요_도일_연휴.png … 그래프4_연휴_수요.png

실행:  python src/plot_outputs.py            (검증 연도 기본값 2025)
       python src/plot_outputs.py --year 2024
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
HDD_BASE, CDD_BASE = 14.0, 19.5   # 노트북 2-3에서 찾은 난방/냉방 기준온도 (src/config.py 와 같음)

# 색: 파랑=평일·최대수요·난방, 주황=쉬는날·평균수요, 빨강=냉방, 회색=주말·배경
C_BLUE, C_ORANGE, C_RED, C_GRAY, C_INK, C_MUTED = "#257de0", "#f47230", "#ec4647", "#9aa4b2", "#191919", "#666666"


def set_korean_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
        if font in installed:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False


def tidy(ax):
    """축·격자를 옅게 정리"""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8cdd4")
    ax.tick_params(colors=C_MUTED, labelsize=9)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)


def load():
    dt = pd.read_csv(OUT / "일별_설명변수_전력수요.csv", encoding="utf-8-sig", parse_dates=["날짜"], index_col="날짜")
    dt["공휴일명"] = dt["공휴일명"].fillna("")
    mt = pd.read_csv(OUT / "월별_요약.csv", encoding="utf-8-sig", index_col="월")
    mt.index = pd.PeriodIndex(mt.index, freq="M").to_timestamp()
    return dt, mt


def fig_daily(dt, year):
    """① 한 해 하루하루: 수요 / 냉·난방도일 / 연휴 (같은 날짜 축)"""
    y = dt[dt.index.year == year]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.8, 1.1], "hspace": 0.12})
    long_off = y[y["연휴길이"] >= 3]
    for _, g in long_off.groupby((long_off.index.to_series().diff() != pd.Timedelta("1D")).cumsum()):
        for a in axes:
            a.axvspan(g.index.min() - pd.Timedelta("12h"), g.index.max() + pd.Timedelta("12h"), color="#eef0f3", zorder=0)

    ax = axes[0]
    ax.plot(y.index, y["일최대수요(MW)"] / 1000, color=C_BLUE, lw=1.6, label="일최대수요")
    ax.plot(y.index, y["일평균수요(MW)"] / 1000, color=C_ORANGE, lw=1.6, label="일평균수요")
    for name, key in [("설 연휴", "설날"), ("추석 연휴", "추석")]:
        d = y[y["공휴일명"].str.contains(key)]
        if len(d):
            ax.annotate(name, (d.index[len(d) // 2], d["일평균수요(MW)"].min() / 1000), xytext=(0, -22),
                        textcoords="offset points", ha="center", fontsize=9, color=C_INK,
                        arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.8))
    ax.set_ylim(y["일평균수요(MW)"].min() / 1000 - 8, None)
    ax.set_ylabel("전력수요 (GW)", color=C_MUTED)
    ax.set_title(f"{year}년 일별 전력수요와 설명변수  (회색 띠 = 3일 이상 연휴)", loc="left", fontsize=12, color=C_INK, pad=10)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

    ax = axes[1]
    ax.bar(y.index, y["난방도일HDD"], width=1, color=C_BLUE, edgecolor="white", lw=0.3, label="난방도일 HDD")
    ax.bar(y.index, y["냉방도일CDD"], width=1, color=C_RED, edgecolor="white", lw=0.3, label="냉방도일 CDD")
    ax.set_ylabel("도일 (℃)", color=C_MUTED)
    ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=9)

    ax = axes[2]
    off = y[y["쉬는날"] == 1]
    ax.bar(off.index, off["연휴길이"], width=1, color=np.where(off["공휴일"] == 1, C_ORANGE, C_GRAY), edgecolor="white", lw=0.3)
    ax.set_ylabel("연휴(일)", color=C_MUTED)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_GRAY), plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)],
              labels=["주말", "공휴일"], loc="upper left", frameon=False, ncol=2, fontsize=9)
    for a in axes:
        tidy(a)
    axes[2].xaxis.set_major_locator(mdates.MonthLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%-m월"))
    return fig


def fig_monthly(mt):
    """② 월별: 수요 / 냉·난방도일 합계"""
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.25})
    ax = axes[0]
    ax.plot(mt.index, mt["월최대수요"] / 1000, color=C_BLUE, lw=1.8, marker="o", ms=3.5, label="월최대수요")
    ax.plot(mt.index, mt["일평균수요"] / 1000, color=C_ORANGE, lw=1.8, marker="o", ms=3.5, label="월평균수요")
    top = mt["월최대수요"].idxmax()
    ax.annotate(f"최대 {mt['월최대수요'].max() / 1000:.1f}GW\n({top:%Y-%m})", (top, mt["월최대수요"].max() / 1000),
                xytext=(-60, -6), textcoords="offset points", fontsize=9, color=C_INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.8))
    ax.set_ylabel("전력수요 (GW)", color=C_MUTED)
    ax.set_title(f"{mt.index.year.min()}–{mt.index.year.max()} 월별 전력수요와 냉·난방도일 — 여름·겨울 두 번의 봉우리",
                 loc="left", fontsize=12, color=C_INK, pad=10)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

    ax = axes[1]
    ax.bar(mt.index, mt["난방도일합"], width=24, color=C_BLUE, edgecolor="white", lw=1, label="난방도일 합계")
    ax.bar(mt.index, mt["냉방도일합"], width=24, bottom=mt["난방도일합"], color=C_RED, edgecolor="white", lw=1, label="냉방도일 합계")
    ax.set_ylabel("월 도일 합계 (℃·일)", color=C_MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2, fontsize=9)
    for a in axes:
        tidy(a)
    return fig


def fig_temp(dt):
    """③ 기온과 수요: U자형 + 냉·난방 기준온도"""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for flag, label, color in [(0, "평일", C_BLUE), (1, "쉬는 날(주말·공휴일)", C_ORANGE)]:
        d = dt[dt["쉬는날"] == flag]
        ax.scatter(d["평균기온(℃)"], d["일평균수요(MW)"] / 1000, s=9, alpha=0.45, color=color, edgecolors="none", label=label)
    for x, txt in [(HDD_BASE, f"난방 기준 {HDD_BASE}℃\n← 추울수록 난방도일↑"), (CDD_BASE, f"냉방 기준 {CDD_BASE}℃\n더울수록 냉방도일↑ →")]:
        ax.axvline(x, color=C_MUTED, ls="--", lw=1)
        ax.text(x, ax.get_ylim()[1], txt, ha="right" if x == HDD_BASE else "left", va="top", fontsize=9, color=C_INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set(xlabel="일평균기온 (℃, 8개 도시)", ylabel="일평균 전력수요 (GW)")
    ax.set_title(f"기온과 전력수요 — 기준온도 바깥에서 수요가 오른다 ({dt.index.year.min()}–{dt.index.year.max()})",
                 loc="left", fontsize=12, color=C_INK, pad=10)
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=9, markerscale=2)
    tidy(ax)
    ax.grid(axis="x", color="#e5e7eb", lw=0.8)
    return fig


def fig_holiday(dt):
    """④ 연휴 길이·위치와 수요 (같은 달 평일 평균 = 100)"""
    ym = dt.index.to_period("M")
    wk = dt["쉬는날"] == 0
    base = dt[wk].groupby(ym[wk])["일평균수요(MW)"].mean()
    level = dt["일평균수요(MW)"] / ym.map(base).values * 100

    grp = pd.cut(dt["연휴길이"], [-1, 0, 1, 2, 3, 4, 99], labels=["평일", "하루", "2일\n(보통 주말)", "3일", "4일", "5일 이상"])
    by_len = level.groupby(grp, observed=True).agg(["mean", "size"])
    long5 = dt["연휴길이"] >= 5
    by_pos = level[long5].groupby(dt.loc[long5, "연휴며칠째"].clip(upper=7)).mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.25})
    bars = a1.bar(range(len(by_len)), by_len["mean"], color=[C_BLUE] + [C_ORANGE] * (len(by_len) - 1), width=0.6)
    for b, (v, n) in zip(bars, by_len.values):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", fontsize=9, color=C_INK)
        a1.text(b.get_x() + b.get_width() / 2, 61.5, f"{int(n)}일", ha="center", fontsize=8, color="white")
    a1.set_xticks(range(len(by_len)), by_len.index)
    a1.set(ylim=(60, 106), ylabel="같은 달 평일 대비 수요 (%)")
    a1.set_title("쉬는 날 길이별 수요 — 4일 이상 연휴에서 크게 내려간다", loc="left", fontsize=12, color=C_INK, pad=10)

    a2.plot(by_pos.index, by_pos.values, color=C_ORANGE, lw=2, marker="o", ms=7)
    for x, v in by_pos.items():
        a2.text(x, v - 1.6, f"{v:.0f}", ha="center", va="top", fontsize=9, color=C_INK)
    a2.axhline(100, color=C_BLUE, ls="--", lw=1)
    a2.text(by_pos.index.max(), 100.8, "평일 = 100", ha="right", fontsize=9, color=C_INK)
    a2.set_xticks(by_pos.index, [f"{i}일째" if i < 7 else "7일째+" for i in by_pos.index])
    a2.set(ylim=(60, 106), ylabel="같은 달 평일 대비 수요 (%)")
    a2.set_title("5일 이상 연휴: 며칠째인지에 따른 수요", loc="left", fontsize=12, color=C_INK, pad=10)
    for a in (a1, a2):
        tidy(a)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025, help="그래프 ①에 그릴 연도 (기본 2025)")
    args = ap.parse_args()

    set_korean_font()
    dt, mt = load()
    figs = {
        "그래프1_일별_수요_도일_연휴.png": fig_daily(dt, args.year),
        "그래프2_월별_수요_도일.png": fig_monthly(mt),
        "그래프3_기온_수요.png": fig_temp(dt),
        "그래프4_연휴_수요.png": fig_holiday(dt),
    }
    for name, fig in figs.items():
        fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("저장:", OUT / name)


if __name__ == "__main__":
    main()
