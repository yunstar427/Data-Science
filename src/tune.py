# -*- coding: utf-8 -*-
"""
LightGBM 하이퍼파라미터 튜닝 (노트북 3-8 과 같은 방법). 약 20–25분 걸린다.
- 2020–2024 안에서 연도별 시계열 교차검증: 2020–2021→2022, 2020–2022→2023, 2020–2023→2024
- Optuna(TPE, seed 42) 50회, 트리 개수는 early stopping 으로 결정
- 검증 연도(2025)는 쓰지 않는다

결과는 outputs/MAPE/tables/tuning_result.json 에 저장된다.
src/config.py 의 LGBM_TUNED 가 이 결과(2025-12 실행)를 담고 있으며, 모델 비교(models.py)는 그 값을 쓴다.
사용:  python src/tune.py
"""
import json

import numpy as np
import lightgbm as lgb
import optuna

import config as cfg
import features as F
from models import split
from util import mape

CV_YEARS = [2022, 2023, 2024]


def cv_score(dev, params, early_stop=True):
    scores, iters = [], []
    for y in CV_YEARS:
        tr, va = dev.year < y, dev.year == y
        Xtr, ytr = dev.loc[tr, F.GBM_FULL], dev.loc[tr, "demand"]
        Xva, yva = dev.loc[va, F.GBM_FULL], dev.loc[va, "demand"]
        if early_stop:
            model = lgb.LGBMRegressor(**params).fit(
                Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
            iters.append(model.best_iteration_)
        else:
            model = lgb.LGBMRegressor(**params).fit(Xtr, ytr)
        scores.append(mape(model.predict(Xva), yva.values))
    return scores, iters


def run(n_trials=50):
    dev, _ = split(F.build(F.load_merged(cfg.MERGED)))      # 2020–2024 만
    base_scores, _ = cv_score(dev, cfg.LGBM_PARAMS, early_stop=False)
    print("기본 파라미터 교차검증 MAPE(%):", dict(zip(CV_YEARS, np.round(base_scores, 3))), f"평균 {np.mean(base_scores):.3f}")

    def objective(trial):
        params = dict(
            n_estimators=5000, metric="mape", subsample_freq=1, random_state=42, verbose=-1,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            objective=trial.suggest_categorical("objective", ["l2", "l1"]),
        )
        scores, iters = cv_score(dev, params)
        trial.set_user_attr("n_estimators", int(np.mean(iters)))
        trial.set_user_attr("fold_mape", [round(s, 3) for s in scores])
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = {**study.best_params, "n_estimators": study.best_trial.user_attrs["n_estimators"]}
    out = dict(cv_years=CV_YEARS, base_cv_mape=[round(s, 3) for s in base_scores],
               best_cv_mape=round(study.best_value, 3), best_fold_mape=study.best_trial.user_attrs["fold_mape"],
               best_params=best)
    (cfg.EXP_TBL / "tuning_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"튜닝 후 교차검증 MAPE: {study.best_value:.3f}%  (연도별 {out['best_fold_mape']})")
    print("최적 파라미터:", best)
    print("→ src/config.py 의 LGBM_TUNED 와 다르면 그 값을 바꾼 뒤 models.py 를 다시 실행하세요.")
    return out


if __name__ == "__main__":
    run()
