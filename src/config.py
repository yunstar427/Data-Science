# -*- coding: utf-8 -*-
"""프로젝트 전역 설정(경로·상수)."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TBL = OUT / "tables"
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

# 튜닝한 LightGBM 파라미터 (노트북 3-8 / src/tune.py 의 Optuna 결과, 2020–2024 연도별 교차검증 MAPE 1.668%)
LGBM_TUNED = dict(learning_rate=0.017575981793330003, num_leaves=23, min_child_samples=22,
                  subsample=0.6276117028062483, colsample_bytree=0.5905387557080584,
                  reg_lambda=8.70654258705008, objective="l2", n_estimators=4543,
                  subsample_freq=1, random_state=42, verbose=-1)

# 그래프 색상
C = dict(ink="#1B2333", navy="#14213D", amber="#F5A300", teal="#2A9D8F",
         coral="#E76F51", slate="#5C6B80", grey="#9AA4BA", blue="#1f5ac8", grid="#DDE2E8")
