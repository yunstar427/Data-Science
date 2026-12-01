# -*- coding: utf-8 -*-
"""
LightGBM 하이퍼파라미터 튜닝. 튜닝 목표(target)만 MAPE / RMSPE 중에서 고르고 나머지는 같다.
- 2020–2024 안에서 연도별 시계열 교차검증: 2020–2021→2022, 2020–2022→2023, 2020–2023→2024
- Optuna(TPE, seed 42) 50회, 같은 탐색 범위(7개 파라미터, 학습 손실 l2/l1 포함)
- 트리 개수는 early stopping 으로 결정 — 멈추는 기준도 튜닝 목표와 같은 지표
- 검증 연도(2025)는 쓰지 않는다
약 20–25분 걸린다.

  target="mape"  : 노트북 analysis.ipynb 3-8 과 같은 튜닝 → src/config.py 의 LGBM_TUNED
  target="rmspe" : notebooks/analysis_RMSPE.ipynb 와 같은 튜닝 → src/config.py 의 LGBM_TUNED_RMSPE

결과는 outputs/<MAPE|RMSPE>/tables/tuning_result.json 에 저장된다.
사용:  python src/tune.py                  (MAPE)
       python src/tune.py --target rmspe   (RMSPE)
"""
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna

import config as cfg
import features as F
from models import split
from util import METRICS

CV_YEARS = [2022, 2023, 2024]
N_TRIALS = 50


def _lgb_rmspe(y_true, y_pred):
    """LightGBM early stopping 용 RMSPE (낮을수록 좋음)"""
    return "rmspe", METRICS["rmspe"](y_pred, y_true), False


def cv_score(dev, params, target="mape", early_stop=True):
    """연도별 시계열 교차검증: 검증 연도별 점수(target 지표)와 early stopping 으로 정해진 트리 개수"""
    score = METRICS[target]
    scores, iters = [], []
    for y in CV_YEARS:
        tr, va = dev.year < y, dev.year == y
        Xtr, ytr = dev.loc[tr, F.GBM_FULL], dev.loc[tr, "demand"]
        Xva, yva = dev.loc[va, F.GBM_FULL], dev.loc[va, "demand"]
        if early_stop:
            fit_kw = {} if target == "mape" else {"eval_metric": _lgb_rmspe}
            model = lgb.LGBMRegressor(**params).fit(
                Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)], **fit_kw)
            iters.append(model.best_iteration_)
        else:
            model = lgb.LGBMRegressor(**params).fit(Xtr, ytr)
        scores.append(score(model.predict(Xva), yva.values))
    return scores, iters


def run(target="mape", n_trials=N_TRIALS, save=True):
    """튜닝 실행. 반환: dict(기본 파라미터 점수, 최적 점수, 최적 파라미터, 시도 기록 DataFrame)"""
    name = target.upper()
    dev, _ = split(F.build(F.load_merged(cfg.MERGED)))      # 2020–2024 만
    base_scores, _ = cv_score(dev, cfg.LGBM_PARAMS, target, early_stop=False)
    print(f"[튜닝 목표 {name}] 기본 파라미터 교차검증 {name}(%):",
          dict(zip(CV_YEARS, np.round(base_scores, 3))), f"평균 {np.mean(base_scores):.3f}")

    def objective(trial):
        params = dict(
            # 튜닝 목표가 MAPE 면 LightGBM 내장 mape 로, RMSPE 면 _lgb_rmspe 로 early stopping
            n_estimators=5000, metric="mape" if target == "mape" else "None",
            subsample_freq=1, random_state=42, verbose=-1,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            objective=trial.suggest_categorical("objective", ["l2", "l1"]),
        )
        scores, iters = cv_score(dev, params, target)
        trial.set_user_attr("n_estimators", int(np.mean(iters)))
        trial.set_user_attr("fold_score", [round(s, 3) for s in scores])
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = {**study.best_params, "n_estimators": study.best_trial.user_attrs["n_estimators"]}
    trials = study.trials_dataframe(attrs=("number", "value", "params"))
    trials.columns = [c.replace("params_", "") for c in trials.columns]
    out = dict(target=name, cv_years=CV_YEARS, base_cv=[round(s, 3) for s in base_scores],
               best_cv=round(study.best_value, 3), best_fold=study.best_trial.user_attrs["fold_score"],
               best_params=best)
    if save:
        (cfg.exp_dir(name) / "tables" / "tuning_result.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[튜닝 목표 {name}] 튜닝 후 교차검증 {name}: {study.best_value:.3f}%  (연도별 {out['best_fold']})")
    print(f"[튜닝 목표 {name}] 최적 파라미터:", best)
    print(f"→ src/config.py 의 {cfg.TUNED[name]} 와 다르면 그 값을 바꾼 뒤 models.py 를 다시 실행하세요.")
    return {**out, "trials": trials, "base_scores": base_scores}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="mape", choices=list(METRICS), help="튜닝 목표 (기본 mape)")
    run(ap.parse_args().target)
