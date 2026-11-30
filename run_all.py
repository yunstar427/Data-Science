# -*- coding: utf-8 -*-
"""전체 분석 재현: EDA → 모델 비교.  (프로젝트 루트에서)  python run_all.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

import eda
import models

if __name__ == "__main__":
    print("=" * 60); print(" 1) 탐색적 분석 (EDA)"); print("=" * 60)
    eda.run()
    print("\n" + "=" * 60); print(" 2) 회귀모델 비교"); print("=" * 60)
    models.run(log_target=True)
    print("\n완료: outputs/figures (그림), outputs/tables (표)")
