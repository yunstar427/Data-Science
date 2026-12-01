# -*- coding: utf-8 -*-
"""프로젝트 전역 설정(경로·상수)."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# 결과 폴더 — 튜닝 목표(실험)별로 나눠 새 실험이 기존 결과를 덮어쓰지 않게 함
#   outputs/공통/   모델과 무관: 설명변수 요약표, 그래프 2~4, EDA (figures/, tables/)
#   outputs/MAPE/   튜닝 목표 = MAPE 인 모델의 결과: 모델 비교, 시간별 예측, 그래프 1, 모델 그림·표
COMMON = OUT / "공통"
FIG = COMMON / "figures"                  # EDA 보조 그림
TBL = COMMON / "tables"                   # EDA 보조 표
#   outputs/RMSPE/  튜닝 목표 = RMSPE 인 모델의 결과 (같은 구성)
EXPERIMENTS = ("MAPE", "RMSPE")           # 튜닝 목표(실험) 이름
EXPERIMENT = "MAPE"                       # 기본 실험 (README 의 최종 결과)


def exp_dir(name=EXPERIMENT):
    """실험(튜닝 목표)별 결과 폴더: outputs/<name>/ (+ figures/, tables/)"""
    d = OUT / name
    for sub in ("figures", "tables"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


EXP = exp_dir(EXPERIMENT)
EXP_FIG = EXP / "figures"                 # 모델 보조 그림
EXP_TBL = EXP / "tables"                  # 모델 보조 표·튜닝 결과
for d in (FIG, TBL):
    d.mkdir(parents=True, exist_ok=True)

MERGED = DATA / "merged.csv"              # 병합 데이터셋(demand+기상+달력)
TEST_YEAR = 2025                          # 검증 연도 (그 이전은 학습)
HDD_BASE, CDD_BASE = 14.0, 19.5           # 난방/냉방 기준온도
BIG_CITIES = ["서울", "인천", "수원", "대전", "대구", "광주", "부산", "울산"]

# LightGBM 기본 파라미터 (노트북 3-2의 GBM_PARAMS 와 같음)
LGBM_PARAMS = dict(n_estimators=1500, learning_rate=0.03, num_leaves=63,
                   min_child_samples=30, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, random_state=42, verbose=-1)

# 튜닝한 LightGBM 파라미터 — 튜닝 목표 MAPE
# (노트북 3-8 / python src/tune.py 의 Optuna 결과, 2020–2024 연도별 교차검증 MAPE 1.668%)
LGBM_TUNED = dict(learning_rate=0.017575981793330003, num_leaves=23, min_child_samples=22,
                  subsample=0.6276117028062483, colsample_bytree=0.5905387557080584,
                  reg_lambda=8.70654258705008, objective="l2", n_estimators=4543,
                  subsample_freq=1, random_state=42, verbose=-1)

# 그래프 색상
C = dict(ink="#1B2333", navy="#14213D", amber="#F5A300", teal="#2A9D8F",
         coral="#E76F51", slate="#5C6B80", grey="#9AA4BA", blue="#1f5ac8", grid="#DDE2E8")

# 튜닝한 LightGBM 파라미터 — 튜닝 목표 RMSPE (notebooks/analysis_RMSPE.ipynb / python src/tune.py --target rmspe)
# (Optuna 결과, 2020–2024 연도별 교차검증 RMSPE 2.395%)
LGBM_TUNED_RMSPE = dict(learning_rate=0.031415833694907955, num_leaves=15, min_child_samples=25,
                        subsample=0.7758628696699379, colsample_bytree=0.6164149787563769,
                        reg_lambda=0.15143450813235682, objective="l2", n_estimators=4781,
                        subsample_freq=1, random_state=42, verbose=-1)

TUNED = {"MAPE": "LGBM_TUNED", "RMSPE": "LGBM_TUNED_RMSPE"}   # 실험 → 파라미터 이름
