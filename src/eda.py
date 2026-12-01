# -*- coding: utf-8 -*-
"""탐색적 분석(EDA, 노트북 2장과 같은 계산): 기온·달력·시간대·일사량 효과를 수치(outputs/공통/tables/eda_stats.json)와 그림(outputs/공통/figures)으로 저장."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg
import features as F
from util import set_korean_font


def run():
    set_korean_font()
    C = cfg.C
    m = F.build(F.load_merged(cfg.MERGED))
    daily = m.groupby("date").agg(dmax=("demand", "max"), dmean=("demand", "mean"),
                                  t=("temp", "mean"), off=("offday", "first"),
                                  hol=("holiday", "first"), dow=("dow", "first"))
    daily["year"] = daily.index.year
    stats = {}

    # 1) 기온 민감도 (로그 회귀, 평일 일 최대수요)  → ℃당 %
    wk = daily[daily.off == 0]
    X = np.c_[np.ones(len(wk)), np.maximum(cfg.HDD_BASE - wk.t, 0),
              np.maximum(wk.t - cfg.CDD_BASE, 0), wk.year - 2020]
    b_mw, *_ = np.linalg.lstsq(X, wk.dmax, rcond=None)
    b_log, *_ = np.linalg.lstsq(X, np.log(wk.dmax), rcond=None)
    r2 = 1 - ((np.log(wk.dmax) - X @ b_log) ** 2).sum() / ((np.log(wk.dmax) - np.log(wk.dmax).mean()) ** 2).sum()
    r2_mw = 1 - ((wk.dmax - X @ b_mw) ** 2).sum() / ((wk.dmax - wk.dmax.mean()) ** 2).sum()   # 노트북 2-3 의 R²
    stats["temp_sensitivity"] = dict(
        heat_mw=round(b_mw[1]), cool_mw=round(b_mw[2]), r2_mw=round(float(r2_mw), 3),
        heat_pct=round(b_log[1] * 100, 2), cool_pct=round(b_log[2] * 100, 2),
        r2_log=round(float(r2), 3), hdd_base=cfg.HDD_BASE, cdd_base=cfg.CDD_BASE)
    stats["corr_demand_temp_hourly"] = round(m.demand.corr(m.temp), 3)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for flag, lab, col in [(0, "평일", C["navy"]), (1, "주말·공휴일", C["grey"])]:
        d = daily[daily.off == flag]
        ax.scatter(d.t, d.dmax / 1000, s=6, alpha=0.6, label=lab, color=col)
    ax.set(xlabel="일평균 기온 (℃)", ylabel="일 최대수요 (GW)", title="기온과 일 최대수요 (U자형)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "01_temp_scatter.png"); plt.close(fig)

    # 2) 요일·공휴일 효과 (같은 달 평일 평균 대비)
    daily["ym"] = daily.index.to_period("M")
    base = daily[daily.off == 0].groupby("ym").dmean.mean()
    daily["ratio"] = daily.dmean / daily.ym.map(base)
    dowr = daily[daily.hol == 0].groupby("dow").ratio.mean()
    names = F.kr_holiday_names(range(2020, 2026))
    daily["hname"] = daily.index.map(lambda x: names.get(x, ""))
    stats["dow_ratio_pct"] = {k: round(v * 100, 1) for k, v in dowr.items()}
    stats["seollal_pct"] = round(daily[daily.hname.str.contains("설날")].ratio.mean() * 100, 1)
    stats["chuseok_pct"] = round(daily[daily.hname.str.contains("추석")].ratio.mean() * 100, 1)

    lab = ["월", "화", "수", "목", "금", "토", "일"]
    vals = [dowr[i] * 100 for i in range(7)] + [daily[(daily.hol == 1) & (daily.dow < 5)].ratio.mean() * 100]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(lab + ["평일공휴일"], vals, color=[C["navy"]] * 5 + [C["coral"]] * 3)
    ax.set(ylim=(70, 105), ylabel="같은 달 평일 평균 대비 (%)", title="요일·공휴일별 수요 수준")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "02_dow_bar.png"); plt.close(fig)

    # 3) 계절별 시간대 곡선
    season = m.month.map({12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                          6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"})
    prof = m[m.offday == 0].groupby([season, "hour"]).demand.mean().unstack(0) / 1000
    prof["주말·공휴일"] = m[m.offday == 1].groupby("hour").demand.mean() / 1000
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cs = {"겨울": C["navy"], "여름": C["coral"], "봄": C["teal"], "가을": "#b8860b", "주말·공휴일": C["grey"]}
    for k, col in cs.items():
        ax.plot(prof.index, prof[k], color=col, lw=2, ls="--" if k == "주말·공휴일" else "-",
                label=k if k == "주말·공휴일" else k + " 평일")
    ax.set(xticks=range(1, 25, 2), xlabel="시", ylabel="평균 수요 (GW)", title="계절별 평일 시간대 수요")
    ax.legend(ncol=5, fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "03_hourly_profile.png"); plt.close(fig)

    # 4) 일사량(태양광) 효과 — 봄·가을 평일 정오/오전 비율
    mid = m[m.hour.between(11, 14) & (m.offday == 0) & m.month.isin([3, 4, 5, 9, 10])]
    noon = mid.groupby("date").agg(dem=("demand", "mean"), rad=("rad", "mean"))
    morning = m[m.hour.between(8, 9) & (m.offday == 0)].groupby("date").demand.mean()
    noon["dip"] = noon.dem / noon.index.map(morning)
    stats["solar_corr"] = round(noon.dip.corr(noon.rad), 3)
    stats["solar_dip_by_year"] = noon.groupby(noon.index.year).dip.mean().round(3).to_dict()
    noon["q"] = pd.qcut(noon.rad, 5, labels=["하위20%", "20-40%", "40-60%", "60-80%", "상위20%"])
    q = noon.groupby("q", observed=True).dip.mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(q.index.astype(str), q.values, color=C["teal"])
    ax.set(ylim=(0.9, 1.08), ylabel="정오 수요 ÷ 오전 8-9시", xlabel="정오 일사량 구간", title="일사량과 정오 수요")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "04_solar_quintile.png"); plt.close(fig)

    # 5) 자기상관 / 연도별
    stats["autocorr"] = {L: round(m.demand.autocorr(L), 3) for L in [1, 24, 168]}
    stats["yearly_gw"] = (daily.groupby("year").agg(mean=("dmean", "mean"), peak=("dmax", "max")) / 1000).round(1).to_dict()

    (cfg.TBL / "eda_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[EDA] 그림 4장 →", cfg.FIG)
    ts = stats["temp_sensitivity"]
    print("[EDA] 기온 민감도(평일 일 최대수요): 1℃당 냉방 +%d MW, 난방 +%d MW (R²=%.3f) / 로그 기준 냉방 +%.2f%%, 난방 +%.2f%%" % (
        ts["cool_mw"], ts["heat_mw"], ts["r2_mw"], ts["cool_pct"], ts["heat_pct"]))
    return stats


if __name__ == "__main__":
    run()
