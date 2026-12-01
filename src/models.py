# -*- coding: utf-8 -*-
"""
회귀모델 비교 (노트북 3장과 같은 설정·같은 결과).
학습: TEST_YEAR 이전 / 검증: TEST_YEAR.
모델: 기준선(naive), 선형회귀(±로그, ±과거수요), LightGBM(±과거수요, 기본/튜닝 파라미터).

저장:
  outputs/MAPE/모델비교_결과.csv          모델별 MAPE (시간별·일 최대·평일·주말·공휴일·여름)
  outputs/MAPE/2025_시간별_실제_예측.csv   검증 연도 시간별 실제 수요와 모델별 예측값
  outputs/MAPE/tables/*.csv              로그 전후, 연휴 변수 전후, 월별 MAPE, 오차 큰 날, 변수 중요도
  outputs/MAPE/figures/05~07_*.png       모델 비교, 변수 중요도, 추석 주간
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

import config as cfg
import features as F
from util import set_korean_font, mape

PRED_COLS = ["naive", "ols", "ols_log", "ols_lag", "ols_lag_log", "gbm_nolag", "gbm", "gbm_tuned"]
NAMES = {"naive": "기준선", "ols": "선형회귀", "ols_log": "선형회귀(로그)",
         "ols_lag": "선형+과거수요", "ols_lag_log": "선형+과거수요(로그)",
         "gbm_nolag": "LightGBM(과거수요X)", "gbm": "LightGBM", "gbm_tuned": "LightGBM(튜닝)"}


def _fit_linear(Xtr, ytr, Xte, log=False):
    """log=True 이면 종속변수(수요)에 로그를 씌워 학습하고 exp 로 되돌림"""
    y = np.log(ytr) if log else ytr
    p = LinearRegression().fit(Xtr, y).predict(Xte)
    return np.exp(p) if log else p


def _fit_gbm(tr, te, feats, params=None):
    g = lgb.LGBMRegressor(**(params or cfg.LGBM_PARAMS)).fit(tr[feats], tr.demand)
    return g.predict(te[feats]), g


def split(m):
    """노트북과 같은 학습/검증 분할 (검증 연도 다음 해는 제외, 과거수요·전날기온 없는 첫 주는 제외)"""
    m = m[m.date < f"{cfg.TEST_YEAR + 1}-01-01"].dropna(subset=["lag168", "t_prev"])
    return m[m.year < cfg.TEST_YEAR], m[m.year == cfg.TEST_YEAR].copy()


def run():
    set_korean_font()
    C = cfg.C
    tr, te = split(F.build(F.load_merged(cfg.MERGED)))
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
    preds["gbm_nolag"], _ = _fit_gbm(tr, te, F.GBM_NOLAG)
    preds["gbm"], gbm = _fit_gbm(tr, te, F.GBM_FULL)
    preds["gbm_tuned"], gbm_tuned = _fit_gbm(tr, te, F.GBM_FULL, cfg.LGBM_TUNED)
    for k, v in preds.items():
        te[k] = v

    # ---- 결과표 (노트북 3-3 과 같은 열) ----
    masks = {"시간별": np.ones(len(te), bool), "평일": (te.offday == 0).values,
             "주말·휴일": (te.offday == 1).values, "공휴일만": (te.holiday == 1).values,
             "여름(7–8월)": te.month.isin([7, 8]).values}
    rows = {}
    for k in PRED_COLS:
        p = te[k].values
        r = {name: mape(p[mk], y[mk]) for name, mk in masks.items()}
        peak = te.groupby("date").agg(a=("demand", "max"), q=(k, "max"))
        r["일 최대"] = float((abs(peak.q - peak.a) / peak.a).mean() * 100)
        rows[k] = r
    result = pd.DataFrame(rows).T[["시간별", "일 최대", "평일", "주말·휴일", "공휴일만", "여름(7–8월)"]]
    result.round(3).to_csv(cfg.EXP / "모델비교_결과.csv", encoding="utf-8-sig")
    te[["demand"] + PRED_COLS].round(0).astype(int).rename_axis("datetime").to_csv(
        cfg.EXP / f"{cfg.TEST_YEAR}_시간별_실제_예측.csv", encoding="utf-8-sig")

    # ---- 로그 전후(ols_lag) ----
    log_cmp = result.loc[["ols_lag", "ols_lag_log"]]
    log_cmp.round(3).to_csv(cfg.EXP_TBL / "log_comparison.csv", encoding="utf-8-sig")

    # ---- 연휴 변수 전/후 (기본 파라미터 LightGBM, 노트북 3-7) ----
    base_feats = [f for f in F.GBM_FULL if f not in F.STREAK]
    pred_base, _ = _fit_gbm(tr, te, base_feats)
    hol, off = masks["공휴일만"], masks["주말·휴일"]
    chk = (te.date == f"{cfg.TEST_YEAR}-10-06").values
    streak_cmp = pd.DataFrame({
        "연휴변수_없음": {"시간별": mape(pred_base, y), "공휴일": mape(pred_base[hol], y[hol]),
                     "주말·휴일": mape(pred_base[off], y[off]), "추석 10/6": mape(pred_base[chk], y[chk])},
        "연휴변수_추가": {"시간별": mape(te.gbm.values, y), "공휴일": mape(te.gbm.values[hol], y[hol]),
                     "주말·휴일": mape(te.gbm.values[off], y[off]), "추석 10/6": mape(te.gbm.values[chk], y[chk])},
    }).T.round(3)
    streak_cmp.to_csv(cfg.EXP_TBL / "streak_comparison.csv", encoding="utf-8-sig")

    # ---- 월별 / 가장 틀린 날 (튜닝 LightGBM) ----
    monthly = te.groupby("month").apply(
        lambda d: pd.Series({k: mape(d[k].values, d.demand.values) for k in ["ols_lag_log", "gbm", "gbm_tuned"]})).round(2)
    monthly.to_csv(cfg.EXP_TBL / "monthly_mape.csv", encoding="utf-8-sig")
    te["ape"] = abs(te.gbm_tuned - te.demand) / te.demand * 100
    worst = te.groupby("date").ape.mean().nlargest(8).round(2)
    worst.to_csv(cfg.EXP_TBL / "worst_days.csv", encoding="utf-8-sig")

    # ---- 변수 중요도 (튜닝 LightGBM) ----
    imp = pd.Series(gbm_tuned.booster_.feature_importance("gain"), index=F.GBM_FULL)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
    imp.to_csv(cfg.EXP_TBL / "feature_importance.csv", encoding="utf-8-sig")

    # ================= 그림 =================
    order = ["naive", "ols", "ols_lag_log", "gbm_nolag", "gbm", "gbm_tuned"]
    fig, ax = plt.subplots(figsize=(8, 4))
    rl = [NAMES[k] for k in order][::-1]; rv = [result.loc[k, "시간별"] for k in order][::-1]
    ax.barh(rl, rv, color=[C["amber"] if k == "gbm_tuned" else C["teal"] if "ols" in k else C["grey"] for k in order][::-1])
    for i, v in enumerate(rv):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set(xlim=(0, 8), xlabel="시간별 MAPE (%)", title=f"{cfg.TEST_YEAR}년 모델별 오차 (낮을수록 정확)")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.EXP_FIG / "05_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color=[C["slate"] if "lag" in k else C["amber"] for k in top.index])
    ax.set(xlabel="중요도 (gain, %)", title="튜닝 LightGBM 변수 중요도 상위 10"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(cfg.EXP_FIG / "06_feature_importance.png"); plt.close(fig)

    wk = te[(te.date >= f"{cfg.TEST_YEAR}-10-01") & (te.date <= f"{cfg.TEST_YEAR}-10-12")].sort_values(["date", "hour"])
    x = np.arange(len(wk))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(x, wk.demand / 1000, color=C["ink"], lw=1.6, label="실제")
    ax.plot(x, wk.gbm_tuned / 1000, color=C["amber"], lw=1.6, label="LightGBM(튜닝)")
    ax.plot(x, wk.ols_lag_log / 1000, color=C["blue"], lw=1.1, ls="--", label="선형회귀(과거수요·로그)")
    ax.set(ylabel="수요 (GW)", title=f"{cfg.TEST_YEAR}년 10월 1-12일(추석 연휴) 실제 vs 예측")
    ax.set_xticks(x[::24]); ax.set_xticklabels([f"10/{d.day}" for d in wk.date[::24]])
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(cfg.EXP_FIG / "07_chuseok_week.png"); plt.close(fig)

    print(f"\n[모델] {cfg.TEST_YEAR}년 MAPE(%)")
    print(result.round(3).to_string())
    print(f"\n[모델] 로그 전후(ols_lag): {log_cmp.loc['ols_lag','시간별']:.3f}% → {log_cmp.loc['ols_lag_log','시간별']:.3f}%")
    print(f"[모델] 연휴변수 전후(LightGBM) 공휴일: {streak_cmp.loc['연휴변수_없음','공휴일']:.3f}% → "
          f"{streak_cmp.loc['연휴변수_추가','공휴일']:.3f}%, 추석 10/6: {streak_cmp.loc['연휴변수_없음','추석 10/6']:.2f}% → "
          f"{streak_cmp.loc['연휴변수_추가','추석 10/6']:.2f}%")
    print("[모델] 저장 →", cfg.EXP / "모델비교_결과.csv", "|", cfg.EXP / f"{cfg.TEST_YEAR}_시간별_실제_예측.csv")
    return result


if __name__ == "__main__":
    run()
