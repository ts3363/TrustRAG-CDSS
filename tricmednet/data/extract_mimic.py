"""MIMIC-IV hourly ICU extractor with adult cohort filtering and <=48h leakage guard."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from tricmednet.data.harmonize import MIMIC_NAME_MAP, harmonize_dataframe


# Reference SQL query for PhysioNet MIMIC-IV PostgreSQL / BigQuery extraction
MIMIC_COHORT_SQL = """
SELECT
    icu.subject_id AS patient_id,
    icu.hadm_id,
    icu.stay_id,
    icu.intime AS admit_time,
    icu.los * 24.0 AS los_hours,
    pat.anchor_age AS age,
    CASE WHEN pat.gender = 'F' THEN 1 ELSE 0 END AS is_female,
    CASE WHEN adm.admission_type IN ('EW EMER.', 'URGENT', 'DIRECT EMER.') THEN 1 ELSE 0 END AS emergency_admit,
    adm.hospital_expire_flag AS y
FROM mimiciv_icu.icustays icu
JOIN mimiciv_hosp.patients pat ON icu.subject_id = pat.subject_id
JOIN mimiciv_hosp.admissions adm ON icu.hadm_id = adm.hadm_id
WHERE pat.anchor_age >= 18
  AND icu.los * 24.0 >= 24.0;
"""


def _find_table(root: Path, relative_candidates: List[str]) -> Optional[Path]:
    for rel in relative_candidates:
        for suffix in (".csv.gz", ".csv"):
            p = root / f"{rel}{suffix}"
            if p.exists():
                return p
    return None


def extract_mimic_from_tables(
    stays_df: pd.DataFrame,
    events_df: pd.DataFrame,
    meds_df: pd.DataFrame | None = None,
    min_age: int = 18,
    min_los_hours: float = 24.0,
    horizon_hours: int = 48,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """
    Extract adult ICU stays (>= min_los_hours) and bin vitals/labs into 1-hour bins [0, horizon_hours).
    Strictly prohibits post-horizon data, discharge summaries, or discharge diagnoses.
    """
    cohort = stays_df.copy()
    cohort["stay_id"] = cohort["stay_id"].astype(str)
    cohort["patient_id"] = cohort["patient_id"].astype(str)
    cohort = cohort[(cohort["age"] >= min_age) & (cohort["los_hours"] >= min_los_hours)].copy()
    valid_stays = set(cohort["stay_id"].tolist())

    if events_df.empty:
        hourly = pd.DataFrame(columns=["stay_id", "hour", "feature", "value"])
    else:
        ev = events_df.copy()
        ev["stay_id"] = ev["stay_id"].astype(str)
        ev = ev[ev["stay_id"].isin(valid_stays)].copy()
        # Leakage guard: strip events outside [0, horizon_hours)
        ev = ev[(ev["hour"] >= 0) & (ev["hour"] < horizon_hours)].copy()
        ev["hour"] = ev["hour"].astype(int)

        hourly = harmonize_dataframe(ev, source="mimic")
        # Aggregate multiple measurements within the same 1-hour bin by median
        hourly = hourly.groupby(["stay_id", "hour", "feature"], as_index=False)["value"].median()

    medications: Dict[str, list] = {sid: [] for sid in valid_stays}
    if meds_df is not None and not meds_df.empty:
        m = meds_df.copy()
        m["stay_id"] = m["stay_id"].astype(str)
        m = m[m["stay_id"].isin(valid_stays)].copy()
        if "hour" in m.columns:
            m = m[(m["hour"] >= 0) & (m["hour"] < horizon_hours)]
        for sid, grp in m.groupby("stay_id"):
            medications[sid] = sorted(grp["medication"].astype(str).str.lower().unique().tolist())

    return cohort.reset_index(drop=True), hourly, medications


def extract_mimic_from_dir(raw_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """Load pre-exported MIMIC-IV Parquet extracts from raw_dir."""
    raw_path = Path(raw_dir)
    stays_file = raw_path / "mimic_stays.parquet"
    events_file = raw_path / "mimic_events.parquet"
    meds_file = raw_path / "mimic_meds.parquet"
    if not stays_file.exists() or not events_file.exists():
        raise FileNotFoundError(
            f"Expected mimic_stays.parquet and mimic_events.parquet in {raw_path}. "
            "Export PhysioNet MIMIC-IV tables or run extract_mimic_from_physionet for raw CSV/GZ files."
        )
    stays = pd.read_parquet(stays_file)
    events = pd.read_parquet(events_file)
    meds = pd.read_parquet(meds_file) if meds_file.exists() else None
    return extract_mimic_from_tables(stays, events, meds)


def extract_mimic_from_physionet(
    mimic_dir: str | Path,
    max_stays: Optional[int] = None,
    chunksize: int = 250_000,
    min_age: int = 18,
    min_los_hours: float = 24.0,
    horizon_hours: int = 48,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """
    Stream raw PhysioNet MIMIC-IV CSV/CSV.GZ tables (`icu/icustays`, `hosp/patients`,
    `hosp/admissions`, `icu/d_items`, `hosp/d_labitems`, `icu/chartevents`, `hosp/labevents`,
    and optional `hosp/prescriptions`) into harmonized <=48h hourly tables with zero leakage.
    """
    root = Path(mimic_dir)
    icustays_p = _find_table(root, ["icu/icustays", "icustays"])
    patients_p = _find_table(root, ["hosp/patients", "patients"])
    admissions_p = _find_table(root, ["hosp/admissions", "admissions"])
    d_items_p = _find_table(root, ["icu/d_items", "d_items"])
    d_labitems_p = _find_table(root, ["hosp/d_labitems", "d_labitems"])
    chartevents_p = _find_table(root, ["icu/chartevents", "chartevents"])
    labevents_p = _find_table(root, ["hosp/labevents", "labevents"])
    prescriptions_p = _find_table(root, ["hosp/prescriptions", "prescriptions"])

    for req_name, req_path in [
        ("icustays", icustays_p),
        ("patients", patients_p),
        ("admissions", admissions_p),
    ]:
        if req_path is None:
            raise FileNotFoundError(f"Could not find required MIMIC-IV table '{req_name}.csv[.gz]' under {root}")

    icu = pd.read_csv(icustays_p, usecols=["subject_id", "hadm_id", "stay_id", "intime", "los"])
    pat = pd.read_csv(patients_p, usecols=["subject_id", "gender", "anchor_age"])
    adm = pd.read_csv(admissions_p, usecols=["subject_id", "hadm_id", "admission_type", "hospital_expire_flag"])

    cohort = icu.merge(pat, on="subject_id", how="inner").merge(adm, on=["subject_id", "hadm_id"], how="inner")
    cohort["los_hours"] = pd.to_numeric(cohort["los"], errors="coerce") * 24.0
    cohort["age"] = pd.to_numeric(cohort["anchor_age"], errors="coerce")
    cohort = cohort[(cohort["age"] >= min_age) & (cohort["los_hours"] >= min_los_hours)].copy()

    if max_stays is not None and len(cohort) > max_stays:
        cohort = cohort.iloc[:max_stays].copy()

    cohort["intime_dt"] = pd.to_datetime(cohort["intime"], errors="coerce")
    cohort = cohort.dropna(subset=["intime_dt", "hospital_expire_flag"]).copy()

    cohort_out = pd.DataFrame({
        "patient_id": cohort["subject_id"].astype(str),
        "hadm_id": cohort["hadm_id"].astype(str),
        "stay_id": cohort["stay_id"].astype(str),
        "admit_time": cohort["intime_dt"],
        "los_hours": cohort["los_hours"].astype(float),
        "age": cohort["age"].astype(float),
        "is_female": (cohort["gender"].astype(str).str.upper() == "F").astype(int),
        "emergency_admit": cohort["admission_type"].astype(str).str.upper().isin(
            {"EW EMER.", "URGENT", "DIRECT EMER."}
        ).astype(int),
        "y": pd.to_numeric(cohort["hospital_expire_flag"], errors="coerce").fillna(0).astype(int),
    })

    # Lookup dictionaries keyed cleanly by string stay_id / hadm_id
    stay_intime: Dict[str, pd.Timestamp] = dict(zip(cohort_out["stay_id"], cohort_out["admit_time"]))
    # Map hadm_id -> list of (stay_id, admit_time) for labevents which link on hadm_id
    hadm_to_stays: Dict[str, List[Tuple[str, pd.Timestamp]]] = {}
    for sid, hid, itime in zip(cohort_out["stay_id"], cohort_out["hadm_id"], cohort_out["admit_time"]):
        hadm_to_stays.setdefault(hid, []).append((sid, itime))

    # Pre-filter itemids matching MIMIC_NAME_MAP before streaming huge event tables
    item_to_label: Dict[int, str] = {}
    for dict_path in (d_items_p, d_labitems_p):
        if dict_path is None:
            continue
        d_df = pd.read_csv(dict_path, usecols=["itemid", "label"])
        d_df["label_lower"] = d_df["label"].astype(str).str.strip().str.lower()
        d_df = d_df[d_df["label_lower"].isin(MIMIC_NAME_MAP)]
        for itemid, lbl in zip(d_df["itemid"], d_df["label_lower"]):
            item_to_label[int(itemid)] = lbl

    event_chunks: List[pd.DataFrame] = []

    # Stream chartevents (linked by stay_id)
    if chartevents_p is not None and item_to_label:
        valid_itemids = set(item_to_label.keys())
        use_cols = lambda c: c in {"stay_id", "itemid", "charttime", "valuenum", "valueuom"}
        for chunk in pd.read_csv(chartevents_p, usecols=use_cols, chunksize=chunksize):
            chunk = chunk.dropna(subset=["stay_id", "itemid", "charttime", "valuenum"])
            chunk["itemid"] = pd.to_numeric(chunk["itemid"], errors="coerce")
            chunk = chunk[chunk["itemid"].isin(valid_itemids)]
            if chunk.empty:
                continue
            chunk["stay_id"] = chunk["stay_id"].astype(int).astype(str) if pd.api.types.is_float_dtype(chunk["stay_id"]) else chunk["stay_id"].astype(str)
            chunk = chunk[chunk["stay_id"].isin(stay_intime)]
            if chunk.empty:
                continue
            ct = pd.to_datetime(chunk["charttime"], errors="coerce")
            it = chunk["stay_id"].map(stay_intime)
            hours = ((ct - it).dt.total_seconds() // 3600.0)
            valid_mask = (hours >= 0) & (hours < horizon_hours)
            chunk = chunk[valid_mask].copy()
            if chunk.empty:
                continue
            out_c = pd.DataFrame({
                "stay_id": chunk["stay_id"].values,
                "hour": hours[valid_mask].astype(int).values,
                "raw_name": chunk["itemid"].astype(int).map(item_to_label).values,
                "value": pd.to_numeric(chunk["valuenum"], errors="coerce").values,
                "unit": chunk["valueuom"].values if "valueuom" in chunk.columns else None,
            })
            event_chunks.append(out_c.dropna(subset=["value"]))

    # Stream labevents (linked by hadm_id -> mapped to matching stay_id within [0, 48h))
    if labevents_p is not None and item_to_label:
        valid_itemids = set(item_to_label.keys())
        use_cols = lambda c: c in {"hadm_id", "itemid", "charttime", "valuenum", "valueuom"}
        for chunk in pd.read_csv(labevents_p, usecols=use_cols, chunksize=chunksize):
            chunk = chunk.dropna(subset=["hadm_id", "itemid", "charttime", "valuenum"])
            chunk["itemid"] = pd.to_numeric(chunk["itemid"], errors="coerce")
            chunk = chunk[chunk["itemid"].isin(valid_itemids)]
            if chunk.empty:
                continue
            chunk["hadm_id"] = chunk["hadm_id"].astype(int).astype(str) if pd.api.types.is_float_dtype(chunk["hadm_id"]) else chunk["hadm_id"].astype(str)
            chunk = chunk[chunk["hadm_id"].isin(hadm_to_stays)]
            if chunk.empty:
                continue
            chunk["charttime_dt"] = pd.to_datetime(chunk["charttime"], errors="coerce")
            chunk = chunk.dropna(subset=["charttime_dt"])
            rows_out = []
            for row in chunk.itertuples(index=False):
                for sid, itime in hadm_to_stays[row.hadm_id]:
                    hr = int((row.charttime_dt - itime).total_seconds() // 3600.0)
                    if 0 <= hr < horizon_hours:
                        rows_out.append({
                            "stay_id": sid,
                            "hour": hr,
                            "raw_name": item_to_label[int(row.itemid)],
                            "value": float(row.valuenum),
                            "unit": getattr(row, "valueuom", None),
                        })
            if rows_out:
                event_chunks.append(pd.DataFrame(rows_out))

    events_df = pd.concat(event_chunks, ignore_index=True) if event_chunks else pd.DataFrame(
        columns=["stay_id", "hour", "raw_name", "value", "unit"]
    )

    # Stream optional prescriptions filtered strictly to 0 <= hour < horizon_hours
    med_rows: List[pd.DataFrame] = []
    if prescriptions_p is not None:
        use_cols = lambda c: c in {"hadm_id", "starttime", "drug"}
        for chunk in pd.read_csv(prescriptions_p, usecols=use_cols, chunksize=chunksize):
            chunk = chunk.dropna(subset=["hadm_id", "starttime", "drug"])
            chunk["hadm_id"] = chunk["hadm_id"].astype(int).astype(str) if pd.api.types.is_float_dtype(chunk["hadm_id"]) else chunk["hadm_id"].astype(str)
            chunk = chunk[chunk["hadm_id"].isin(hadm_to_stays)]
            if chunk.empty:
                continue
            chunk["start_dt"] = pd.to_datetime(chunk["starttime"], errors="coerce")
            chunk = chunk.dropna(subset=["start_dt"])
            m_list = []
            for row in chunk.itertuples(index=False):
                for sid, itime in hadm_to_stays[row.hadm_id]:
                    hr = int((row.start_dt - itime).total_seconds() // 3600.0)
                    if 0 <= hr < horizon_hours:
                        m_list.append({"stay_id": sid, "hour": hr, "medication": str(row.drug)})
            if m_list:
                med_rows.append(pd.DataFrame(m_list))

    meds_df = pd.concat(med_rows, ignore_index=True) if med_rows else None
    return extract_mimic_from_tables(
        cohort_out, events_df, meds_df, min_age=min_age, min_los_hours=min_los_hours, horizon_hours=horizon_hours
    )
