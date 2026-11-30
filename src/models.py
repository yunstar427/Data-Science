# -*- coding: utf-8 -*-
"""
회귀모델 비교.
학습: TEST_YEAR 이전 / 검증: TEST_YEAR.  종속변수는 로그(권장) 또는 원단위.
모델: 기준선(naive), 선형회귀(±로그, ±과거수요), LightGBM(±연휴변수).
결과표·그림을 outputs/ 에 저장.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

import config as cfg
import features as F
from util import set_korean_font, mape


def _fit_linear(Xtr, ytr, Xte, log=False):
    y = np.log(ytr) if log else ytr
    p = LinearRegression().fit(Xtr, y).predict(Xte)
    return np.exp(p) if log else p


def _fit_gbm(tr, te, feats, log=True):
    y = np.log(tr.demand) if log else tr.demand
    g = lgb.LGBMRegressor(**cfg.LGBM_PARAMS).fit(tr[feats], y)
    p = g.predict(te[feats])
    return (np.exp(p) if log else p), g


def run(log_target=True):
    set_korean_font()
    C = cfg.C
    m = F.build(F.load_merged(cfg.MERGED)).dropna(subset=["lag168", "t_prev"])
    tr, te = m[m.year < cfg.TEST_YEAR], m[m.year == cfg.TEST_YEAR].copy()
    y = te.demand.values

    # 설계행렬(선형)
    Xtr = F.linear_design(tr); Xte = F.linear_design(te).reindex(columns=Xtr.columns, fill_value=0)
    Xtr2 = Xtr.assign(lag24=tr.lag24.values, lag168=tr.lag168.values)
    Xte2 = Xte.assign(lag24=te.lag24.values, lag168=te.lag168.values)

    preds = {"naive": te.lag168.values}
    preds["ols"] = _fit_linear(Xtr, tr.demand, Xte)
    preds["ols_log"] = _fit_linear(Xtr, tr.demand, Xte, log=True)
    preds["ols_lag"] = _fit_linear(Xtr2, tr.demand, Xte2)
    preds["ols_lag_log"] = _fit_linear(Xtr2, tr.demand, Xte2, log=True)
    preds["gbm_nolag"], _ = _fit_gbm(tr, te, F.GBM_NOLAG, log=log_target)
    preds["gbm"], gbm = _fit_gbm(tr, te, F.GBM_FULL, log=log_target)

    for k, v in preds.items():
        te[k] = v

    # ---- 결과표 ----
    masks = {"평일": (te.offday == 0).values, "주말·휴일": (te.offday == 1).values,
             "공휴일만": (te.holiday == 1).values, "여름7-8월": te.month.isin([7, 8]).values}
    rows = {}
    for k in preds:
        p = te[k].values
        peak = te.groupby("date").agg(a=("demand", "max"), q=(k, "max"))
        rows[k] = dict(시간별=mape(p, y), 일최대=float((abs(peak.q - peak.a) / peak.a).mean() * 100),
                       **{n: mape(p[mk], y[mk]) for n, mk in masks.items()})
    result = pd.DataFrame(rows).T.round(3)
    result.to_csv(cfg.TBL / "model_comparison.csv", encoding="utf-8-sig")

    # ---- 로그 전후(ols_lag) ----
    log_cmp = result.loc[["ols_lag", "ols_lag_log"]]
    log_cmp.to_csv(cfg.TBL / "log_comparison.csv", encoding="utf-8-sig")

    # ---- 연휴 변수 전/후 (gbm) ----
    base_feats = [f for f in F.GBM_FULL if f not in F.STREAK]
    pred_base, _ = _fit_gbm(tr, te, base_feats, log=log_target)
    hol = masks["공휴일만"]
    chk = (te.date == f"{cfg.TEST_YEAR}-10-06").values
    streak_cmp = pd.DataFrame({
        "연휴변수_전": {"시간별": mape(pred_base, y), "공휴일": mape(pred_base[hol], y[hol]),
                    "추석당일": mape(pred_base[chk], y[chk])},
        "연휴변수_후": {"시간별": mape(te.gbm.values, y), "공휴일": mape(te.gbm.values[hol], y[hol]),
                    "추석당일": mape(te.gbm.values[chk], y[chk])}}).T.round(3)
    streak_cmp.to_csv(cfg.TBL / "streak_comparison.csv", encoding="utf-8-sig")

    # ---- 월별 / 가장 틀린 날 ----
    monthly = te.groupby("month").apply(
        lambda d: pd.Series({k: mape(d[k].values, d.demand.values) for k in ["ols_lag_log", "gbm"]})).round(2)
    monthly.to_csv(cfg.TBL / "monthly_mape.csv", encoding="utf-8-sig")
    te["ape"] = abs(te.gbm - te.demand) / te.demand * 100
    worst = te.groupby("date").ape.mean().nlargest(8).round(2)
    worst.to_csv(cfg.TBL / "worst_days.csv", encoding="utf-8-sig")

    # ---- 변수 중요도 ----
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=F.GBM_FULL)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
    imp.to_csv(cfg.TBL / "feature_importance.csv", encoding="utf-8-sig")

    # ================= 그림 =================
    # 결과 막대
    names = {"naive": "기준선", "ols": "선형회귀", "ols_log": "선형회귀(로그)",
             "ols_lag": "선형+과거수요", "ols_lag_log": "선형+과거수요(로그)",
             "gbm_nolag": "LightGBM(과거수요X)", "gbm": "LightGBM"}
    order = ["naive", "ols", "ols_lag", "gbm_nolag", "gbm"]
    fig, ax = plt.subplots(figsize=(8, 4))
    rl = [names[k] for k in order][::-1]; rv = [result.loc[k, "시간별"] for k in order][::-1]
    ax.barh(rl, rv, color=[C["amber"] if k == "gbm" else C["teal"] if "ols" in k else C["grey"] for k in order][::-1])
    for i, v in enumerate(rv):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set(xlim=(0, 8), xlabel="시간별 MAPE (%)", title=f"{cfg.TEST_YEAR}년 모델별 오차 (낮을수록 정확)")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "05_model_comparison.png"); plt.close(fig)

    # 변수 중요도
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color=[C["slate"] if "lag" in k else C["amber"] for k in top.index])
    ax.set(xlabel="중요도 (gain, %)", title="LightGBM 변수 중요도 상위 10"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(cfg.FIG / "06_feature_importance.png"); plt.close(fig)

    # 추석 주간
    wk = te[(te.date >= f"{cfg.TEST_YEAR}-10-01") & (te.date <= f"{cfg.TEST_YEAR}-10-12")].sort_values(["date", "hour"])
    x = np.arange(len(wk))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(x, wk.demand / 1000, color=C["ink"], lw=1.6, label="실제")
    ax.plot(x, wk.gbm / 1000, color=C["amber"], lw=1.6, label="LightGBM")
    ax.plot(x, wk.ols_lag_log / 1000, color=C["blue"], lw=1.1, ls="--", label="선형회귀(로그)")
    ax.set(ylabel="수요 (GW)", title=f"{cfg.TEST_YEAR}년 10월 1-12일(추석 연휴) 실제 vs 예측")
    ax.set_xticks(x[::24]); ax.set_xticklabels([f"10/{d.day}" for d in wk.date[::24]])
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.FIG / "07_chuseok_week.png"); plt.close(fig)

    print("\n[모델] 2025년 시간별 MAPE")
    print(result["시간별"].to_string())
    print(f"\n[모델] 로그 전후(ols_lag): {log_cmp.loc['ols_lag','시간별']:.2f}% → {log_cmp.loc['ols_lag_log','시간별']:.2f}%")
    print(f"[모델] 연휴변수 전후(gbm) 공휴일: {streak_cmp.loc['연휴변수_전','공휴일']:.2f}% → {streak_cmp.loc['연휴변수_후','공휴일']:.2f}%")
    print(f"[모델] 추석당일: {streak_cmp.loc['연휴변수_전','추석당일']:.2f}% → {streak_cmp.loc['연휴변수_후','추석당일']:.2f}%")
    print("[모델] 표 6개 →", cfg.TBL, "| 그림 3장 →", cfg.FIG)
    return result


if __name__ == "__main__":
    run()
