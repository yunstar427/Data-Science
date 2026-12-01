# -*- coding: utf-8 -*-
"""outputs/ 의 결과 표(CSV)를 그래프(PNG)로 바꿉니다. 원본 데이터·노트북 실행 없이 몇 초면 끝납니다.

입력:  outputs/공통/일별_설명변수_전력수요.csv, outputs/공통/월별_요약.csv, outputs/<실험>/2025_시간별_실제_예측.csv
출력:  outputs/<실험>/그래프1_월별/그래프1_2025-01.png … 2025-12.png   (<실험> = MAPE 또는 RMSPE)
         한 달에 한 장(12장): 매일 시간별 실제 수요 vs 예측 수요, 예측 오차, 냉·난방도일, 연휴
       outputs/공통/그래프2_월별_수요_도일.png … 그래프4_연휴_수요.png

실행:  python src/plot_outputs.py                    (예측값 = MAPE 로 튜닝한 LightGBM)
       python src/plot_outputs.py --exp RMSPE        (예측값 = RMSPE 로 튜닝한 LightGBM → outputs/RMSPE/)
       python src/plot_outputs.py --model ols_lag    (다른 모델의 예측값으로 그리기)
"""
import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import config as cfg

COMMON = cfg.COMMON      # 설명변수 요약표·그래프 2~4 (모델과 무관)
EXP = cfg.EXP            # 시간별 예측·그래프 1 의 기본 실험 폴더 (MAPE). --exp 로 바꿈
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
    dt = pd.read_csv(COMMON / "일별_설명변수_전력수요.csv", encoding="utf-8-sig", parse_dates=["날짜"], index_col="날짜")
    dt["공휴일명"] = dt["공휴일명"].fillna("")
    mt = pd.read_csv(COMMON / "월별_요약.csv", encoding="utf-8-sig", index_col="월")
    mt.index = pd.PeriodIndex(mt.index, freq="M").to_timestamp()
    return dt, mt


MODEL_NAMES = {"gbm_tuned": "LightGBM(튜닝)", "gbm": "LightGBM", "gbm_nolag": "LightGBM(과거수요 제외)",
               "ols_lag_log": "선형회귀(시차·로그)", "ols_lag": "선형회귀(시차)", "ols_log": "선형회귀(로그)",
               "ols": "선형회귀", "naive": "전주 같은 시각"}


def load_hourly(exp_dir=None):
    """시간별 실제·예측 수요. datetime 은 '그 시각까지 1시간'의 끝 시각(1시~24시 표기)"""
    hr = pd.read_csv((exp_dir or EXP) / "2025_시간별_실제_예측.csv", encoding="utf-8-sig", parse_dates=["datetime"], index_col="datetime")
    return hr


def hourly_limits(hr, model):
    """12장의 y축을 같게 맞추기 위한 범위"""
    v = pd.concat([hr["demand"], hr[model]]) / 1000
    err = (hr[model] - hr["demand"]) / hr["demand"] * 100
    e = max(5, np.ceil(err.abs().quantile(0.999) / 5) * 5)
    return dict(demand=(np.floor(v.min() / 5) * 5 - 5, np.ceil(v.max() / 5) * 5 + 3), err=(-e, e))


def fig_hourly_month(hr, dt, month, lim, dlim, model="gbm_tuned", exp="MAPE"):
    """① 한 달: 매일 시간별 실제 vs 예측 수요 / 예측 오차(%) / 냉·난방도일 / 연휴 (같은 시간 축)"""
    h = hr[(hr.index - pd.Timedelta("1h")).month == month]
    year = (h.index[0] - pd.Timedelta("1h")).year
    t = h.index - pd.Timedelta("30min")             # 각 시간 구간의 가운데에 점을 찍음
    days = pd.date_range(f"{year}-{month:02d}-01", periods=pd.Period(f"{year}-{month:02d}").days_in_month, freq="D")
    y = dt.reindex(days)
    err = (h[model] - h["demand"]) / h["demand"] * 100
    mape = err.abs().mean()
    rmspe = float(np.sqrt((err ** 2).mean()))
    show_rmspe = exp == "RMSPE"                     # RMSPE 실험 그래프에는 RMSPE 도 표시
    name = MODEL_NAMES.get(model, model)
    if model == "gbm_tuned" and exp != "MAPE":
        name = f"LightGBM(튜닝·목표 {exp})"

    fig, axes = plt.subplots(4, 1, figsize=(15, 9.6), sharex=True,
                             gridspec_kw={"height_ratios": [3.2, 1.3, 1.2, 0.9], "hspace": 0.1})
    for d in y.index[y["쉬는날"] == 1]:
        for a in axes:
            a.axvspan(d, d + pd.Timedelta("1D"), color="#eef0f3", zorder=0, lw=0)
    for a in axes:                                   # 하루 경계선
        for d in days[1:]:
            a.axvline(d, color="#e5e7eb", lw=0.6, zorder=0)

    ax = axes[0]
    ax.plot(t, h["demand"] / 1000, color=C_BLUE, lw=1.5, label="실제 수요")
    ax.plot(t, h[model] / 1000, color=C_ORANGE, lw=1.3, ls=(0, (4, 1.5)), label=f"예측 수요\n{name}")
    ax.set_ylim(*lim["demand"])
    for d, nm in y.loc[y["공휴일명"].fillna("") != "", "공휴일명"].items():
        ax.text(d + pd.Timedelta("12h"), lim["demand"][1] - 1, nm, rotation=90, ha="center", va="top", fontsize=8.5, color=C_INK)
    top = h["demand"].idxmax()
    ax.annotate(f"최대 {h.loc[top, 'demand'] / 1000:.1f}GW ({(top - pd.Timedelta('1h')).day}일 {top.hour if top.hour else 24}시)",
                (top - pd.Timedelta("30min"), h.loc[top, "demand"] / 1000), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, color=C_INK)
    ax.set_ylabel("시간별 전력수요 (GW)", color=C_MUTED)
    ax.set_title(f"{year}년 {month}월 시간별 전력수요 — 실제 vs 예측", loc="left", fontsize=13, color=C_INK, pad=24)
    ax.text(0, 1.02, f"예측 모델 {name}  ·  월 MAPE {mape:.2f}%{f'  ·  RMSPE {rmspe:.2f}%' if show_rmspe else ''}  ·  월평균기온 {y['평균기온(℃)'].mean():.1f}℃  ·  "
            f"쉬는 날 {int(y['쉬는날'].sum())}일 (회색 띠)", transform=ax.transAxes, fontsize=9, color=C_MUTED, va="bottom")
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), frameon=False, fontsize=9)

    # 예측 오차(%) = (예측 − 실제) ÷ 실제 × 100  →  + 는 예측이 실제보다 높음(과대), − 는 낮음(과소)
    ax = axes[1]
    ax.axhline(0, color=C_MUTED, lw=0.8)
    ax.fill_between(t, err, 0, color=C_GRAY, lw=0, step="mid")
    ax.plot(t, err, color="#5b6470", lw=0.6, drawstyle="steps-mid")
    # 일 MAPE(하루 24시간 |오차|의 평균)가 가장 큰 날: 데이터를 가리지 않도록 칸 위쪽 테두리에 ▼만 찍고 설명은 오른쪽 여백에
    day_mape = err.abs().groupby((h.index - pd.Timedelta("1h")).normalize()).mean()
    wd = day_mape.idxmax()
    ax.plot(wd + pd.Timedelta("12h"), lim["err"][1], marker="v", ms=8, color=C_INK, clip_on=False, zorder=5)
    ax.set_ylim(*lim["err"])
    ax.set_ylabel("예측 오차 (%)", color=C_MUTED)
    ax.text(1.005, 1.0,
            "(예측-실제)÷실제\n"
            "＋ 예측이 높음\n"
            "－ 예측이 낮음\n\n"
            f"이달 MAPE {mape:.2f}%\n"
            + (f"이달 RMSPE {rmspe:.2f}%\n" if show_rmspe else "") +
            f"이달 평균 {err.mean():+.2f}%\n"
            f"▼ 일 MAPE 최대\n   {wd.day}일 {day_mape.max():.1f}%",
            transform=ax.transAxes, fontsize=8.5, color=C_MUTED, va="top", linespacing=1.35)

    noon = y.index + pd.Timedelta("12h")
    ax = axes[2]
    ax.bar(noon, y["난방도일HDD"], width=0.7, color=C_BLUE, label="난방도일 HDD")
    ax.bar(noon, y["냉방도일CDD"], width=0.7, bottom=y["난방도일HDD"], color=C_RED, label="냉방도일 CDD")
    ax.set_ylim(*dlim["degree"])
    ax.set_ylabel("도일 (℃)", color=C_MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), frameon=False, fontsize=9)

    ax = axes[3]
    off = y[y["쉬는날"] == 1]
    ax.bar(off.index + pd.Timedelta("12h"), off["연휴길이"], width=0.7, color=np.where(off["공휴일"] == 1, C_ORANGE, C_GRAY))
    for d, v in off.loc[off["연휴며칠째"] == 1, "연휴길이"].items():
        ax.text(d + pd.Timedelta("12h"), v + 0.3, f"{int(v)}일", ha="center", va="bottom", fontsize=8.5, color=C_INK)
    ax.set_ylim(*dlim["run"])
    ax.set_ylabel("연휴(일)", color=C_MUTED)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_GRAY), plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)],
              labels=["주말", "공휴일"], loc="upper left", bbox_to_anchor=(1.005, 1), frameon=False, fontsize=9)

    for a in axes:
        tidy(a)
        a.grid(axis="x", visible=False)
    ax.set_xlim(days[0], days[-1] + pd.Timedelta("1D"))
    ax.set_xticks(noon, [f"{d.day}\n{w}" for d, w in zip(y.index, y["요일"])])
    ax.tick_params(axis="x", length=0)
    for lbl, is_off in zip(ax.get_xticklabels(), y["쉬는날"]):
        if is_off == 1:
            lbl.set_color(C_INK)
            lbl.set_fontweight("bold")
    return fig


def daily_limits(dt, year):
    """12장의 y축을 같게 맞추기 위한 범위 (달끼리 높이를 바로 비교할 수 있게)"""
    y = dt[dt.index.year == year]
    lo = np.floor(y["일평균수요(MW)"].min() / 1000 / 5) * 5 - 5
    hi = np.ceil(y["일최대수요(MW)"].max() / 1000 / 5) * 5 + 5
    dd = np.ceil(max(y["난방도일HDD"].max(), y["냉방도일CDD"].max()) / 5) * 5 + 2
    return dict(demand=(lo, hi), degree=(0, dd), run=(0, max(8, y["연휴길이"].max() + 1)))


def fig_daily_month(dt, year, month, lim):
    """① 한 달 하루하루: 수요 / 냉·난방도일 / 연휴 (같은 날짜 축, 12장 모두 같은 y축)"""
    y = dt[(dt.index.year == year) & (dt.index.month == month)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.6, 1.1], "hspace": 0.1})
    # 쉬는 날은 세 칸 모두에 회색 띠
    for d in y.index[y["쉬는날"] == 1]:
        for a in axes:
            a.axvspan(d - pd.Timedelta("12h"), d + pd.Timedelta("12h"), color="#eef0f3", zorder=0, lw=0)

    ax = axes[0]
    ax.plot(y.index, y["일최대수요(MW)"] / 1000, color=C_BLUE, lw=2, marker="o", ms=4.5, label="일최대수요")
    ax.plot(y.index, y["일평균수요(MW)"] / 1000, color=C_ORANGE, lw=2, marker="o", ms=4.5, label="일평균수요")
    ax.set_ylim(*lim["demand"])
    # 공휴일 이름은 위쪽에 세로로
    for d, name in y.loc[y["공휴일명"] != "", "공휴일명"].items():
        ax.text(d, lim["demand"][1] - 1, name, rotation=90, ha="center", va="top", fontsize=8.5, color=C_INK)
    # 이달 최대·최저 수요일에만 값 표시
    for col, fn, dy, va in [("일최대수요(MW)", "idxmax", 6, "bottom"), ("일평균수요(MW)", "idxmin", -6, "top")]:
        d = getattr(y[col], fn)()
        ax.annotate(f"{y.loc[d, col] / 1000:.1f}", (d, y.loc[d, col] / 1000), xytext=(0, dy), textcoords="offset points",
                    ha="center", va=va, fontsize=8.5, color=C_INK)
    ax.set_ylabel("전력수요 (GW)", color=C_MUTED)
    ax.set_title(f"{year}년 {month}월 일별 전력수요와 설명변수", loc="left", fontsize=13, color=C_INK, pad=24)
    ax.text(0, 1.02, f"월평균기온 {y['평균기온(℃)'].mean():.1f}℃  ·  일평균수요 {y['일평균수요(MW)'].mean() / 1000:.1f}GW  ·  "
            f"최대 {y['일최대수요(MW)'].max() / 1000:.1f}GW  ·  쉬는 날 {int(y['쉬는날'].sum())}일 (회색 띠)",
            transform=ax.transAxes, fontsize=9, color=C_MUTED, va="bottom")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)

    ax = axes[1]
    ax.bar(y.index, y["난방도일HDD"], width=0.7, color=C_BLUE, label="난방도일 HDD")
    ax.bar(y.index, y["냉방도일CDD"], width=0.7, bottom=y["난방도일HDD"], color=C_RED, label="냉방도일 CDD")
    ax.set_ylim(*lim["degree"])
    ax.set_ylabel("도일 (℃)", color=C_MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)

    ax = axes[2]
    off = y[y["쉬는날"] == 1]
    ax.bar(off.index, off["연휴길이"], width=0.7, color=np.where(off["공휴일"] == 1, C_ORANGE, C_GRAY))
    # 연휴마다 첫날에만 길이 표시
    first = off[off["연휴며칠째"] == 1]
    for d, v in first["연휴길이"].items():
        ax.text(d, v + 0.3, f"{int(v)}일", ha="center", va="bottom", fontsize=8.5, color=C_INK)
    ax.set_ylim(*lim["run"])
    ax.set_ylabel("연휴(일)", color=C_MUTED)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_GRAY), plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)],
              labels=["주말", "공휴일"], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)

    for a in axes:
        tidy(a)
    ax.set_xlim(y.index.min() - pd.Timedelta("16h"), y.index.max() + pd.Timedelta("16h"))
    ax.set_xticks(y.index, [f"{d.day}\n{w}" for d, w in zip(y.index, y["요일"])])
    for lbl, is_off in zip(ax.get_xticklabels(), y["쉬는날"]):
        if is_off:
            lbl.set_color(C_INK)
            lbl.set_fontweight("bold")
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
    ap.add_argument("--exp", default=cfg.EXPERIMENT, choices=cfg.EXPERIMENTS,
                    help="그래프 ①의 실험(튜닝 목표) 폴더 (기본 MAPE)")
    ap.add_argument("--model", default="gbm_tuned", choices=list(MODEL_NAMES),
                    help="그래프 ①에 예측값으로 그릴 모델 (기본 gbm_tuned = 튜닝한 LightGBM)")
    args = ap.parse_args()

    plt.switch_backend("Agg")   # 화면 없이 파일로만 저장
    set_korean_font()
    dt, mt = load()
    exp_dir = cfg.exp_dir(args.exp)
    hr = load_hourly(exp_dir)
    year = (hr.index[0] - pd.Timedelta("1h")).year

    month_dir = exp_dir / "그래프1_월별"
    month_dir.mkdir(exist_ok=True)
    lim, dlim = hourly_limits(hr, args.model), daily_limits(dt, year)
    for month in range(1, 13):
        fig = fig_hourly_month(hr, dt, month, lim, dlim, args.model, args.exp)
        fig.savefig(month_dir / f"그래프1_{year}-{month:02d}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"저장: {month_dir} ({year}년 월별 12장, 예측 = {MODEL_NAMES[args.model]}, 실험 {args.exp})")

    figs = {
        "그래프2_월별_수요_도일.png": fig_monthly(mt),
        "그래프3_기온_수요.png": fig_temp(dt),
        "그래프4_연휴_수요.png": fig_holiday(dt),
    }
    for name, fig in figs.items():
        fig.savefig(COMMON / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("저장:", COMMON / name)


if __name__ == "__main__":
    main()
