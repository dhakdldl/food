# app.py
# -*- coding: utf-8 -*-
import os, random, time, math
from pathlib import Path
import pandas as pd
import streamlit as st
import numpy as np
from typing import Dict, Tuple, List

# -------------------- 기본 설정 --------------------
st.set_page_config(page_title="식단 추천 대시보드", layout="wide")
st.title("식단 추천 대시보드")

# -------------------- 유틸리티 --------------------
def bucket_kcal_by_50(eer: float) -> int:
    """EER을 50 기준으로 100단위 반올/반내림 + 최대 2000 상한"""
    if eer >= 2000:
        return 2000
    r = eer % 100
    if r >= 50:
        return int(math.ceil(eer / 100.0) * 100)
    return int(math.floor(eer / 100.0) * 100)

def k_timestamp() -> str:
    t = time.ctime()[11:19]
    return t.replace(":", "시", 1).replace(":", "분", 1) + "초"

def pick_random_excels_with_meta(base_path: Path, out_dir: Path, max_days: int = 10,
                                 select_prefixes: Tuple[str,...] = tuple()) -> tuple[list[Path], list[tuple[Path,str]]]:
    """
    base_path: 성별/에너지/아침먹음|아침안먹음 경로
    각 1차 하위폴더에서 .xlsx 하나 랜덤 선택 → out_dir/day_{n}.xlsx 복사 (최대 max_days개)
    return: (생성된 day 파일 경로 리스트, day 메타[(원본 폴더, 원본 파일명)] 리스트)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not base_path.exists():
        raise FileNotFoundError(f"경로 없음: {base_path}")

    first_level = [d for d in os.listdir(base_path) if not d.startswith('.')]
    random.shuffle(first_level)

    created = []
    day_meta = []
    cnt = 1
    for d in first_level:
        if cnt > max_days:
            break
        p = base_path / d
        if not p.is_dir():
            continue
        files = [f for f in os.listdir(p)
                 if f.lower().endswith('.xlsx')
                 and not f.startswith('.')
                 and (not select_prefixes or f.lower().startswith(select_prefixes))]
        if not files:
            continue
        name = random.choice(files)
        src = p / name
        dst = out_dir / f"day_{cnt}.xlsx"
        with open(src, "rb") as r, open(dst, "wb") as w:
            w.write(r.read())
        created.append(dst)
        day_meta.append((p, name))  # (원본 폴더, 원본 파일명)
        cnt += 1
    return created, day_meta

# ===== 요약 추출 유틸 =====
COL_CANDIDATES = {
    "kcal":    ["에너지", "총에너지", "열량", "kcal", "Energy"],
    "carb":    ["탄수화물", "Carb", "Carbohydrate"],
    "protein": ["단백질", "Protein"],
    "fat":     ["지방", "Fat"],
    "na":      ["나트륨", "Sodium", "Na"],
}

def _find_col(df: pd.DataFrame, candidates: list[str]):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        c = cand.lower()
        if c in lower_map:
            return lower_map[c]
        for k in lower_map:
            if c in k:
                return lower_map[k]
    return None

def summarize_sheet(df: pd.DataFrame) -> dict:
    """엑셀 시트에서 kcal/탄/단/지/Na 요약값 추출"""
    sum_row = None
    if isinstance(df.index, pd.Index):
        idx_str = df.index.astype(str).str.replace(r"\s", "", regex=True)
        mask = idx_str.str.contains("합계|총합", regex=True)
        if mask.any():
            sum_row = df.loc[mask].select_dtypes(include=[np.number]).sum(numeric_only=True)

    if sum_row is None or (hasattr(sum_row, "empty") and sum_row.empty):
        sum_row = df.select_dtypes(include=[np.number]).sum(numeric_only=True)

    out = {}
    for key, cands in COL_CANDIDATES.items():
        col = _find_col(df, cands)
        if col and (hasattr(sum_row, "index") and col in sum_row.index):
            out[key] = float(sum_row[col])
        elif col and col in df.columns:
            out[key] = float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum())
        else:
            out[key] = None
    return out

# ===== vec.txt 기반 유사식단 추천 =====
def parse_vec_file(folder: Path) -> Dict[str, np.ndarray]:
    """folder/vec.txt에서 파일명 -> 벡터(np.ndarray[int]) dict 반환"""
    path = folder / 'vec.txt'
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    lines.sort()

    out: Dict[str, np.ndarray] = {}
    for line in lines:
        if ':' not in line:
            continue
        name, vec_str = line.split(':', 1)
        name = name.strip()
        s = ''.join(ch for ch in vec_str if ch.isdigit())
        if not s:
            continue
        out[name] = np.fromiter((int(ch) for ch in s), dtype=int)
    return out

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an == 0 or bn == 0:
        return 0.0
    return float(np.dot(a, b) / (an * bn))

def nearest_neighbors(folder: Path, target_filename: str, top_k: int = 5,
                      prefixes: Tuple[str, ...] = tuple()) -> List[Tuple[str, float]]:
    """같은 폴더의 vec.txt에서 target과 가장 가까운 파일 top_k 반환"""
    vec_map = parse_vec_file(folder)
    if not vec_map:
        return []

    key = target_filename
    if key not in vec_map:
        base = os.path.basename(key)
        base_noext = os.path.splitext(base)[0]
        cand = [k for k in vec_map.keys() if os.path.splitext(k)[0] == base_noext]
        if cand:
            key = cand[0]
        else:
            return []

    target_vec = vec_map[key]
    items = []
    for fname, v in vec_map.items():
        if fname == key:
            continue
        if prefixes and (not fname.lower().startswith(prefixes)):
            continue
        sim = cosine_sim(target_vec, v)
        items.append((fname, sim))
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:top_k]

def replace_with_random_similar(day_idx: int, out_dir: Path, day_meta: list[tuple[Path,str]],
                                reco_prefixes: Tuple[str,...], top_k: int = 5) -> tuple[bool, str]:
    """
    day_idx(1-based)의 결과 파일을 같은 카테고리 폴더의 vec.txt 기반 유사식단 중 랜덤 1개로 교체
    return (성공여부, 메시지)
    """
    if day_idx < 1 or day_idx > len(day_meta):
        return False, f"day_{day_idx} 범위 오류"
    folder, orig_name = day_meta[day_idx-1]
    sugg = nearest_neighbors(folder, orig_name, top_k=top_k, prefixes=reco_prefixes)
    if not sugg:
        return False, f"추천 후보가 없습니다. (vec.txt 유무/프리픽스 확인)"

    new_name, sim = random.choice(sugg)
    src = folder / new_name
    dst = out_dir / f"day_{day_idx}.xlsx"
    try:
        with open(src, "rb") as r, open(dst, "wb") as w:
            w.write(r.read())
        day_meta[day_idx-1] = (folder, new_name)  # 메타 업데이트
        return True, f"day_{day_idx} 교체 완료 → {new_name} (유사도={sim:.3f})"
    except Exception as e:
        return False, f"교체 실패: {e}"

# -------------------- 사이드바: 입력 --------------------
st.sidebar.header("입력값")

sex = st.sidebar.radio("성별", ["남성", "여성"], horizontal=True)
age = st.sidebar.number_input("나이(만)", min_value=19, max_value=100, value=30, step=1)
height = st.sidebar.number_input("신장(cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.1)
weight = st.sidebar.number_input("체중(kg)", min_value=30.0, max_value=200.0, value=65.0, step=0.1)

st.sidebar.markdown("### 활동수준(PA) 가이드")
st.sidebar.write("- **비활동적**: 입원환자나 활동 제한")
st.sidebar.write("- **저활동적**: 규칙적으로 운동하지 않고 사무직")
st.sidebar.write("- **활동적**: 매일 규칙적으로 운동")
st.sidebar.write("- **매우활동적**: 특수노동자/운동선수")

if sex == "남성":
    pa_options = {"비활동적 (1.00)": 1.00, "저활동적 (1.11)": 1.11, "활동적 (1.25)": 1.25, "매우활동적 (1.48)": 1.48}
else:
    pa_options = {"비활동적 (1.00)": 1.00, "저활동적 (1.12)": 1.12, "활동적 (1.27)": 1.27, "매우활동적 (1.45)": 1.45}
pa_label = st.sidebar.selectbox("활동수준 선택", list(pa_options.keys()))
pa = pa_options[pa_label]

# 아침 결식 질문
morning_q = st.sidebar.radio("아침 결식이 주 5일 이상인가요?", ["예", "아니요"], horizontal=True)
bf_folder = "아침안먹음" if morning_q == "예" else "아침먹음"

# 생성 개수, prefix 제어
max_days = st.sidebar.slider("생성할 일수 (day_1~N)", 1, 10, 10, 1)

# -------------------- 본문: EER/BMI 계산 --------------------
st.subheader("EER/BMI 계산")

height_m = height / 100.0
bmi = weight / (height_m**2)

if sex == "남성":
    eer = 662 - 9.53*age + pa*(15.91*weight + 539.6*height_m)
else:
    eer = 354 - 6.91*age + pa*(9.36*weight + 726.0*height_m)

eer = float(f"{eer:.1f}")
eer_bucket = bucket_kcal_by_50(eer)
kcal_folder = f"{eer_bucket} Kcal"

c1, c2, c3 = st.columns(3)
c1.metric("BMI", f"{bmi:.2f}")
c2.metric("EER (kcal/day)", f"{eer:.1f}")
c3.metric("PA", pa_label)

st.markdown("---")

# -------------------- 상태 초기화 --------------------
if "out_dir" not in st.session_state:
    st.session_state["out_dir"] = None
if "files" not in st.session_state:
    st.session_state["files"] = []
if "day_meta" not in st.session_state:
    st.session_state["day_meta"] = []

# -------------------- 본문: 생성/표시/교체 --------------------
st.subheader("식단")

# 고정 경로(입력/출력 경로 UI 제거)
ROOT_IN  = Path("성별 연령별 식단-DB")
ROOT_OUT = Path("output")

base_path = ROOT_IN / sex / kcal_folder / bf_folder
ts = k_timestamp()
out_dir_default = ROOT_OUT / ts

# 생성 버튼 (단일 컬럼)
if st.button("식단 생성하기", type="primary"):
    try:
        files, day_meta = pick_random_excels_with_meta(
            base_path, out_dir_default, max_days=max_days
        )
        if not files:
            st.warning("선택한 조건에서 .xlsx 파일을 찾지 못했습니다. (폴더/확장자/prefix 확인)")
        else:
            st.success(f"{len(files)}개 파일 생성 완료")
            st.session_state["out_dir"]  = out_dir_default
            st.session_state["files"]    = files
            st.session_state["day_meta"] = day_meta
    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"오류: {e}")

files = st.session_state.get("files", [])
day_meta = st.session_state.get("day_meta", [])
out_dir = st.session_state.get("out_dir", None)

if not files:
    st.info("먼저 식단을 생성해 주세요.")
else:
    overall = []
    for idx, p in enumerate(files, start=1):
        with st.expander(f"📄 day_{idx}: {p.name}", expanded=False):
            # 표시
            try:
                xls = pd.ExcelFile(p)
                first_sheet = xls.sheet_names[0] if xls.sheet_names else 0
                df = pd.read_excel(p, sheet_name=first_sheet, engine="openpyxl")
                try:
                    df1 = pd.read_excel(p, sheet_name=first_sheet, engine="openpyxl", usecols=["소분류명"])
                    st.dataframe(df1, use_container_width=True, height=450)
                except Exception:
                    st.dataframe(df, use_container_width=True, height=450)

                # 요약
                try:
                    summary = summarize_sheet(df)
                except Exception:
                    summary = {"kcal": None, "carb": None, "protein": None, "fat": None, "na": None}

                overall.append({
                    "파일": p.name,
                    "kcal": summary["kcal"],
                    "탄수화물(g)": summary["carb"],
                    "단백질(g)": summary["protein"],
                    "지방(g)": summary["fat"],
                    "나트륨(mg)": summary["na"],
                })
            except Exception as e:
                st.error(f"엑셀 표시 실패: {e}")

            # 유사식단 랜덤 교체 버튼 (단일 컬럼)
            if st.button(f"🔁 랜덤 유사 식단으로 교체 (day_{idx})", key=f"repl_{idx}"):
                if out_dir is None or not day_meta:
                    st.warning("세션 상태가 없습니다. 다시 생성해 주세요.")
                else:
                    ok, msg = replace_with_random_similar(idx, out_dir, day_meta, reco_prefixes=tuple(), top_k=5)
                    if ok:
                        st.session_state["day_meta"] = day_meta
                        st.session_state["files"][idx-1] = out_dir / f"day_{idx}.xlsx"
                        st.success(msg)
                        st.rerun()
                    else:
                        st.warning(msg)

    # 전체 요약표
    if overall:
        st.markdown("### Day별 영양소 합계")
        df_overall = pd.DataFrame(overall).replace({None: pd.NA})
        st.dataframe(df_overall, use_container_width=True)

        nutrient_cols = ["kcal", "탄수화물(g)", "단백질(g)", "지방(g)", "나트륨(mg)"]
        tot = df_overall[nutrient_cols].sum(numeric_only=True).to_frame(name="총합")
        avg = df_overall[nutrient_cols].mean(numeric_only=True).round(1).to_frame(name="평균")
        agg = pd.concat([tot, avg], axis=1)
        st.markdown("#### 총합 · 평균")
        st.table(agg)

st.caption("폴더 구조 예) 성별 연령별 식단-DB/남성/2000 Kcal/아침먹음/카테고리/*.xlsx")
