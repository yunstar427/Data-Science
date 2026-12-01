# -*- coding: utf-8 -*-
"""
설명변수·전력수요 요약표 (노트북 3-1-1 과 같은 결과).
저장:
  outputs/공통/일별_설명변수_전력수요.csv   하루 한 줄: 달력·연휴·기상·냉/난방도일 + 일평균/일최대 수요
  outputs/공통/월별_요약.csv               월별 평균기온·도일 합계·공휴일/쉬는 날 수·평균/최대 수요
사용:  python src/tables.py
"""
import numpy as np
import pandas as pd
import holidays

import config as cfg
import features as F
from models import split

DOW_KR = np.array(["월", "화", "수", "목", "금", "토", "일"])
UNITS = {"평균기온": "평균기온(℃)", "습도": "습도(%)", "일사량": "일사량(MJ/m²)", "강수량": "강수량(mm)",
         "일평균수요": "일평균수요(MW)", "일최대수요": "일최대수요(MW)"}


def daily_table(m):
    kr = holidays.KR(years=range(m.date.dt.year.min(), m.date.dt.year.max() + 2))
    t = m.groupby("date").agg(
        요일=("dow", "first"), 공휴일=("holiday", "first"), 쉬는날=("offday", "first"),
        연휴길이=("off_run_len", "first"), 연휴며칠째=("off_run_pos", "first"),
        연휴남은일수=("off_run_left", "first"), 연속공휴일수=("hol_run_len", "first"),
        평균기온=("temp", "mean"), 습도=("humid", "mean"), 일사량=("rad", "sum"), 강수량=("rain", "sum"),
        일평균수요=("demand", "mean"), 일최대수요=("demand", "max"))
    t["요일"] = DOW_KR[t["요일"]]
    t.insert(1, "공휴일명", [kr.get(d.date(), "") for d in t.index])
    t.insert(t.columns.get_loc("습도"), "난방도일HDD", np.maximum(cfg.HDD_BASE - t["평균기온"], 0))
    t.insert(t.columns.get_loc("습도"), "냉방도일CDD", np.maximum(t["평균기온"] - cfg.CDD_BASE, 0))
    t.index = t.index.date
    t.index.name = "날짜"
    return t


def monthly_table(t):
    return t.assign(월=pd.to_datetime(t.index).to_period("M")).groupby("월").agg(
        평균기온=("평균기온", "mean"), 난방도일합=("난방도일HDD", "sum"), 냉방도일합=("냉방도일CDD", "sum"),
        공휴일수=("공휴일", "sum"), 쉬는날수=("쉬는날", "sum"), 최장연휴=("연휴길이", "max"),
        일평균수요=("일평균수요", "mean"), 월최대수요=("일최대수요", "max"))


def run():
    tr, te = split(F.build(F.load_merged(cfg.MERGED)))
    m = pd.concat([tr, te])
    t = daily_table(m)
    mt = monthly_table(t)
    t.rename(columns=UNITS).round(1).to_csv(cfg.COMMON / "일별_설명변수_전력수요.csv", encoding="utf-8-sig")
    mt.round(1).to_csv(cfg.COMMON / "월별_요약.csv", encoding="utf-8-sig")
    print(f"[표] 일별 {len(t):,}일, 월별 {len(mt)}개월 →", cfg.COMMON)


if __name__ == "__main__":
    run()
