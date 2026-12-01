# 일일 전력수요 회귀분석

최근 5년(2020–2025) 국내 **전력수요 + 전국 기상 + 달력** 데이터로
일일/시간별 전력수요를 설명·예측하는 회귀분석 프로젝트입니다.
탐색적 분석(EDA)부터 선형회귀·LightGBM 비교, 종속변수 로그 변환,
연휴 길이 파생변수까지 한 번의 명령으로 재현됩니다.

> 이 저장소는 Claude Code 등에서 열어 바로 실행·수정·확장할 수 있도록 정리한 것입니다.

## 빠른 시작
```bash
pip install -r requirements.txt
python run_all.py          # EDA + 모델 비교 전체 재현
```
결과는 `outputs/figures/`(그림), `outputs/tables/`(표)에 생성됩니다.
개별 실행도 가능합니다:
```bash
python src/eda.py          # 탐색적 분석만
python src/models.py       # 모델 비교만
```

## 폴더 구조
```
├─ run_all.py              # 전체 재현 진입점
├─ src/
│   ├─ config.py           # 경로·상수(검증연도, 기준온도, 색상, LGBM 파라미터)
│   ├─ features.py         # 변수 생성(HDD/CDD, 연휴 길이, 과거수요 등) — EDA·모델 공용
│   ├─ eda.py              # 탐색적 분석(그림 4장 + 통계 JSON)
│   ├─ models.py           # 모델 비교(표 6개 + 그림 3장)
│   └─ prepare_data.py     # (선택) 원자료 ZIP/CSV → data/merged.csv 재생성
├─ data/
│   ├─ merged.csv          # 분석용 병합 데이터셋(바로 사용 가능, 2020–2025 시간별)
│   └─ raw/                # 원자료를 여기에 두면 prepare_data.py 로 재생성
├─ notebooks/analysis.ipynb# 설명이 포함된 노트북(동일 분석)
└─ outputs/                # 생성물(그림·표)
```

## 데이터
- `data/merged.csv` : 시간별(시각끝 기준) `demand`(MW) + 전국 8개 도시 평균 기상
  (`temp, humid, wind, sun, rad, rain, cloud`) + 달력(`date, hour, dow, holiday, offday`).
- 출처: 전력거래소(KPX) 시간별 전국 전력수요량, 기상청 ASOS 시간자료.
- **원본 데이터(ZIP)** 는 `data/raw/` 에 포함돼 있습니다
  (`전국_기상데이터.zip`, `전력수요_자료.zip`). `python src/prepare_data.py` 로 `merged.csv` 를 재생성할 수 있습니다.

## 모델
- **기준선(naive)**: 전주 같은 시각 수요.
- **선형회귀(ols)**: 시간×요일유형 더미 + 시간대별 HDD/CDD + 추세. `_log`는 종속변수 로그.
- **선형회귀+과거수요(ols_lag)**: 위 + 24·168시간 전 수요.
- **LightGBM**: 기상+달력+연휴변수(+과거수요). 종속변수 로그 학습.
검증은 **시간 순서 분할**(2020–2024 학습 / 2025 검증), 지표는 **MAPE(%)**.

## 주요 결과 (2025년 검증)
| 모델 | 시간별 MAPE |
|---|---|
| 기준선 | 6.58% |
| 선형회귀 | 5.23% |
| 선형회귀 + 과거수요 | 3.23% |
| LightGBM (과거수요 제외) | 1.79% |
| **LightGBM** | **1.63%** |

- **기온**: U자형. 로그회귀로 보면 **냉방 +2.9%/℃, 난방 +1.4%/℃**(R²≈0.82).
- **종속변수 로그**: 선형회귀 3.23% → 3.18% (공휴일에서 특히 개선).
- **연휴 길이 변수**: 공휴일 오차 3.31% → 2.87%, **추석 당일 9.82% → 5.89%**.

## 설정 바꾸기
`src/config.py` 에서 검증 연도(`TEST_YEAR`), 기준온도(`HDD_BASE/CDD_BASE`),
LightGBM 파라미터 등을 조정할 수 있습니다. 변수 추가/변경은 `src/features.py` 한 곳에서 합니다
(학습·예측·EDA가 모두 이 모듈을 공유하므로 정의가 어긋나지 않습니다).

## 다음 단계(아이디어)
- ~~LightGBM 하이퍼파라미터 튜닝~~ → 노트북 3-8에서 완료(Optuna + 연도별 시계열 교차검증, 2025 MAPE 1.63% → 1.52%).
  `src/config.py` 의 LightGBM 파라미터에는 아직 반영하지 않았습니다.
- 설·추석 등 특수일 별도 처리.
- 기상청 단기예보 연동, 매일 자동 보고 에이전트(별도 프로젝트).
