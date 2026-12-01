# -*- coding: utf-8 -*-
"""
전체 분석 재현 (프로젝트 루트에서):  python run_all.py
  1) 탐색적 분석(EDA)                      → outputs/공통/figures, outputs/공통/tables
  2) 회귀모델 비교 (튜닝 파라미터 포함)      → outputs/<실험>/모델비교_결과.csv, outputs/<실험>/2025_시간별_실제_예측.csv
  3) 설명변수·전력수요 요약표                → outputs/공통/일별_설명변수_전력수요.csv, outputs/공통/월별_요약.csv
  4) 그래프                                  → outputs/<실험>/그래프1_월별/*.png, outputs/공통/그래프2~4_*.png
<실험> = 튜닝 목표: MAPE(기본, notebooks/analysis.ipynb) 또는 RMSPE(notebooks/analysis_RMSPE.ipynb)
노트북(notebooks/analysis.ipynb)과 같은 데이터·같은 설정이라 결과 숫자가 같다. 약 2–3분.

옵션:
  python run_all.py --exp RMSPE       튜닝 목표 RMSPE 실험 (outputs/RMSPE/)
  python run_all.py --tune            하이퍼파라미터 튜닝(src/tune.py, 약 20–25분)부터 다시 실행
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

import eda
import models
import tables
import plot_outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="MAPE", choices=["MAPE", "RMSPE"], help="실험(튜닝 목표), 기본 MAPE")
    ap.add_argument("--tune", action="store_true", help="튜닝부터 다시 실행 (약 20–25분)")
    args = ap.parse_args()

    steps = [("탐색적 분석 (EDA)", eda.run), (f"회귀모델 비교 (실험 {args.exp})", lambda: models.run(args.exp)),
             ("설명변수·전력수요 요약표", tables.run), ("그래프", plot_outputs.main)]
    if args.tune:
        import tune
        steps.insert(1, (f"하이퍼파라미터 튜닝 (목표 {args.exp})", lambda: tune.run(args.exp.lower())))
    for i, (name, fn) in enumerate(steps, 1):
        print("\n" + "=" * 60); print(f" {i}) {name}"); print("=" * 60)
        if fn is plot_outputs.main:
            sys.argv = [sys.argv[0], "--exp", args.exp]   # plot_outputs 에는 실험 이름만 넘김
        fn()
    print(f"\n완료: outputs/공통 (모델과 무관한 표·그래프), outputs/{args.exp} (튜닝 목표 {args.exp} 모델 결과)")


if __name__ == "__main__":
    main()
