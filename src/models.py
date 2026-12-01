# -*- coding: utf-8 -*-
"""
회귀모델 비교 (노트북 3장과 같은 설정·같은 결과).
학습: TEST_YEAR 이전 / 검증: TEST_YEAR.
모델: 기준선(naive), 선형회귀(±로그, ±과거수요), LightGBM(±과거수요, 기본/튜닝 파라미터).

튜닝 LightGBM(gbm_tuned)은 실험(튜닝 목표)에 따라 파라미터가 다르고, 나머지 모델은 같다.
  exp="MAPE"  : 튜닝 목표 MAPE  → src/config.py LGBM_TUNED        → outputs/MAPE/
  exp="RMSPE" : 튜닝 목표 RMSPE → src/config.py LGBM_TUNED_RMSPE  → outputs/RMSPE/

저장 (outputs/<실험>/):
  모델비교_결과.csv          모델별 MAPE (시간별·일 최대·평일·주말·공휴일·여름)
                             RMSPE 실험은 같은 구분의 RMSPE 와 최대 |오차| 열을 더함
  2025_시간별_실제_예측.csv   검증 연도 시간별 실제 수요와 모델별 예측값
  MAPE모델_vs_RMSPE모델.csv  (RMSPE 실험만) 두 튜닝 모델을 같은 지표로 비교
  tables/*.csv              로그 전후, 연휴 변수 전후, 월별 오차, 오차 큰 날, 변수 중요도
  figures/05~07_*.png       모델 비교, 변수 중요도, 추석 주간
사용:  python src/models.py            (MAPE)
       python src/models.py --exp RMSPE
"""
import argparse

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

import config as cfg
import features as F
from util import set_korean_font, mape, rmspe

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


MAPE_COLS = ["시간별", "일 최대", "평일", "주말·휴일", "공휴일만", "여름(7–8월)"]
RMSPE_COLS = ["RMSPE 시간별", "RMSPE 평일", "RMSPE 주말·휴일", "RMSPE 공휴일만", "RMSPE 여름(7–8월)", "최대 |오차|"]


def masks_of(te):
    return {"시간별": np.ones(len(te), bool), "평일": (te.offday == 0).values,
            "주말·휴일": (te.offday == 1).values, "공휴일만": (te.holiday == 1).values,
            "여름(7–8월)": te.month.isin([7, 8]).values}


def metric_row(te, k, masks, with_rmspe=False):
    """모델 k 의 평가지표 한 줄. MAPE 열 + (RMSPE 실험이면) RMSPE 열·최대 |오차|"""
    y, p = te.demand.values, te[k].values
    r = {name: mape(p[mk], y[mk]) for name, mk in masks.items()}
    peak = te.groupby("date").agg(a=("demand", "max"), q=(k, "max"))
    r["일 최대"] = float((abs(peak.q - peak.a) / peak.a).mean() * 100)
    if with_rmspe:
        r.update({f"RMSPE {name}": rmspe(p[mk], y[mk]) for name, mk in masks.items()})
        r["최대 |오차|"] = float(np.max(np.abs(p - y) / y * 100))
    return r


def tuned_params(exp):
    params = getattr(cfg, cfg.TUNED[exp])
    if params is None:
        raise SystemExit(f"src/config.py 의 {cfg.TUNED[exp]} 가 비어 있습니다. 먼저 python src/tune.py --target {exp.lower()}")
    return params


def run(exp=cfg.EXPERIMENT, params=None):
    """exp: 실험(튜닝 목표) 이름. params 를 주면 config 대신 그 튜닝 파라미터를 씀(노트북에서 방금 튜닝한 값)"""
    set_korean_font()
    C = cfg.C
    out = cfg.exp_dir(exp)
    fig_dir, tbl_dir = out / "figures", out / "tables"
    params = params or tuned_params(exp)
    with_rmspe = exp == "RMSPE"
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
    preds["gbm_tuned"], gbm_tuned = _fit_gbm(tr, te, F.GBM_FULL, {**params, "subsample_freq": 1, "random_state": 42, "verbose": -1})
    for k, v in preds.items():
        te[k] = v

    # ---- 결과표 (노트북 3-3 과 같은 열) ----
    masks = masks_of(te)
    cols = MAPE_COLS + (RMSPE_COLS if with_rmspe else [])
    result = pd.DataFrame({k: metric_row(te, k, masks, with_rmspe) for k in PRED_COLS}).T[cols]
    result.round(3).to_csv(out / "모델비교_결과.csv", encoding="utf-8-sig")
    te[["demand"] + PRED_COLS].round(0).astype(int).rename_axis("datetime").to_csv(
        out / f"{cfg.TEST_YEAR}_시간별_실제_예측.csv", encoding="utf-8-sig")

    # ---- (RMSPE 실험) 두 튜닝 모델 비교: 튜닝 목표만 다르고 나머지는 같음 ----
    if with_rmspe:
        te["gbm_tuned_mape"], _ = _fit_gbm(tr, te, F.GBM_FULL, cfg.LGBM_TUNED)
        both = pd.DataFrame({"튜닝 목표 MAPE": metric_row(te, "gbm_tuned_mape", masks, True),
                             "튜닝 목표 RMSPE": metric_row(te, "gbm_tuned", masks, True)}).T[MAPE_COLS + RMSPE_COLS]
        both.round(3).to_csv(out / "MAPE모델_vs_RMSPE모델.csv", encoding="utf-8-sig")
        te = te.drop(columns="gbm_tuned_mape")

    # ---- 로그 전후(ols_lag) ----
    log_cmp = result.loc[["ols_lag", "ols_lag_log"]]
    log_cmp.round(3).to_csv(tbl_dir / "log_comparison.csv", encoding="utf-8-sig")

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
    streak_cmp.to_csv(tbl_dir / "streak_comparison.csv", encoding="utf-8-sig")

    # ---- 월별 / 가장 틀린 날 (튜닝 LightGBM) ----
    monthly = te.groupby("month").apply(
        lambda d: pd.Series({k: (rmspe if with_rmspe else mape)(d[k].values, d.demand.values)
                             for k in ["ols_lag_log", "gbm", "gbm_tuned"]})).round(2)
    monthly.to_csv(tbl_dir / ("monthly_rmspe.csv" if with_rmspe else "monthly_mape.csv"), encoding="utf-8-sig")
    te["ape"] = abs(te.gbm_tuned - te.demand) / te.demand * 100
    worst = te.groupby("date").ape.mean().nlargest(8).round(2)
    worst.to_csv(tbl_dir / "worst_days.csv", encoding="utf-8-sig")

    # ---- 변수 중요도 (튜닝 LightGBM) ----
    imp = pd.Series(gbm_tuned.booster_.feature_importance("gain"), index=F.GBM_FULL)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False).round(2)
    imp.to_csv(tbl_dir / "feature_importance.csv", encoding="utf-8-sig")

    # ================= 그림 =================
    order = ["naive", "ols", "ols_lag_log", "gbm_nolag", "gbm", "gbm_tuned"]
    fig, ax = plt.subplots(figsize=(8, 4))
    rl = [NAMES[k] for k in order][::-1]; rv = [result.loc[k, "시간별"] for k in order][::-1]
    ax.barh(rl, rv, color=[C["amber"] if k == "gbm_tuned" else C["teal"] if "ols" in k else C["grey"] for k in order][::-1])
    for i, v in enumerate(rv):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set(xlim=(0, 8), xlabel="시간별 MAPE (%)", title=f"{cfg.TEST_YEAR}년 모델별 오차 (낮을수록 정확)")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    fig.savefig(fig_dir / "05_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color=[C["slate"] if "lag" in k else C["amber"] for k in top.index])
    ax.set(xlabel="중요도 (gain, %)", title="튜닝 LightGBM 변수 중요도 상위 10"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "06_feature_importance.png"); plt.close(fig)

    wk = te[(te.date >= f"{cfg.TEST_YEAR}-10-01") & (te.date <= f"{cfg.TEST_YEAR}-10-12")].sort_values(["date", "hour"])
    x = np.arange(len(wk))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(x, wk.demand / 1000, color=C["ink"], lw=1.6, label="실제")
    ax.plot(x, wk.gbm_tuned / 1000, color=C["amber"], lw=1.6, label="LightGBM(튜닝)")
    ax.plot(x, wk.ols_lag_log / 1000, color=C["blue"], lw=1.1, ls="--", label="선형회귀(과거수요·로그)")
    ax.set(ylabel="수요 (GW)", title=f"{cfg.TEST_YEAR}년 10월 1-12일(추석 연휴) 실제 vs 예측")
    ax.set_xticks(x[::24]); ax.set_xticklabels([f"10/{d.day}" for d in wk.date[::24]])
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(fig_dir / "07_chuseok_week.png"); plt.close(fig)

    print(f"\n[모델] {cfg.TEST_YEAR}년 MAPE(%)")
    print(result.round(3).to_string())
    print(f"\n[모델] 로그 전후(ols_lag): {log_cmp.loc['ols_lag','시간별']:.3f}% → {log_cmp.loc['ols_lag_log','시간별']:.3f}%")
    print(f"[모델] 연휴변수 전후(LightGBM) 공휴일: {streak_cmp.loc['연휴변수_없음','공휴일']:.3f}% → "
          f"{streak_cmp.loc['연휴변수_추가','공휴일']:.3f}%, 추석 10/6: {streak_cmp.loc['연휴변수_없음','추석 10/6']:.2f}% → "
          f"{streak_cmp.loc['연휴변수_추가','추석 10/6']:.2f}%")
    if with_rmspe:
        print("\n[모델] 튜닝 목표 MAPE vs RMSPE (2025)")
        print(both.round(3).to_string())
    rel = out.relative_to(cfg.ROOT)
    print("[모델] 저장 →", rel / "모델비교_결과.csv", "|", rel / f"{cfg.TEST_YEAR}_시간별_실제_예측.csv")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default=cfg.EXPERIMENT, choices=cfg.EXPERIMENTS, help="실험(튜닝 목표), 기본 MAPE")
    run(ap.parse_args().exp)
