"""eICU external cohort extractor with shared harmonization and <=48h leakage guard."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from tricmednet.data.harmonize import EICU_NAME_MAP, harmonize_dataframe


def _find_eicu_table(root: Path, name: str) -> Optional[Path]:
    for suffix in (".csv.gz", ".csv"):
        p = root / f"{name}{suffix}"
        if p.exists():
            return p
    return None


def _parse_eicu_age(val) -> Optional[float]:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s.startswith(">"):
        return 90.0
    try:
        return float(s)
    except ValueError:
        return None


def extract_eicu_from_tables(
    patient_df: pd.DataFrame,
    events_df: pd.DataFrame,
    meds_df: pd.DataFrame | None = None,
    min_age: int = 18,
    min_los_hours: float = 24.0,
    horizon_hours: int = 48,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """
    Extract external eICU adult stays (>= min_los_hours) for cross-hospital validation.
    """
    cohort = patient_df.copy()
    if "patientunitstayid" in cohort.columns and "stay_id" not in cohort.columns:
        cohort = cohort.rename(columns={"patientunitstayid": "stay_id"})
    if "uniquepid" in cohort.columns and "patient_id" not in cohort.columns:
        cohort = cohort.rename(columns={"uniquepid": "patient_id"})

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
        ev = ev[(ev["hour"] >= 0) & (ev["hour"] < horizon_hours)].copy()
        ev["hour"] = ev["hour"].astype(int)

        hourly = harmonize_dataframe(ev, source="eicu")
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


def extract_eicu_from_dir(raw_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    raw_path = Path(raw_dir)
    stays_file = raw_path / "eicu_stays.parquet"
    events_file = raw_path / "eicu_events.parquet"
    meds_file = raw_path / "eicu_meds.parquet"
    if not stays_file.exists() or not events_file.exists():
        raise FileNotFoundError(
            f"Expected eicu_stays.parquet and eicu_events.parquet in {raw_path}."
        )
    stays = pd.read_parquet(stays_file)
    events = pd.read_parquet(events_file)
    meds = pd.read_parquet(meds_file) if meds_file.exists() else None
    return extract_eicu_from_tables(stays, events, meds)


def extract_eicu_from_physionet(
    eicu_dir: str | Path,
    max_stays: Optional[int] = None,
    chunksize: int = 250_000,
    min_age: int = 18,
    min_los_hours: float = 24.0,
    horizon_hours: int = 48,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """
    Stream raw PhysioNet eICU CSV/CSV.GZ tables (`patient`, `vitalPeriodic`, `lab`,
    and optional `medication`) into harmonized <=48h hourly tables.
    """
    root = Path(eicu_dir)
    patient_p = _find_eicu_table(root, "patient")
    vital_p = _find_eicu_table(root, "vitalPeriodic")
    lab_p = _find_eicu_table(root, "lab")
    med_p = _find_eicu_table(root, "medication")

    if patient_p is None:
        raise FileNotFoundError(f"Could not find required eICU table 'patient.csv[.gz]' under {root}")

    pat = pd.read_csv(
        patient_p,
        usecols=lambda c: c in {
            "patientunitstayid",
            "uniquepid",
            "gender",
            "age",
            "unitdischargeoffset",
            "hospitaldischargestatus",
            "hospitaladmitsource",
        },
    )
    pat["age_num"] = pat["age"].map(_parse_eicu_age)
    pat["los_hours"] = pd.to_numeric(pat["unitdischargeoffset"], errors="coerce") / 60.0
    pat = pat.dropna(subset=["age_num", "los_hours", "hospitaldischargestatus"]).copy()
    pat = pat[(pat["age_num"] >= min_age) & (pat["los_hours"] >= min_los_hours)].copy()

    if max_stays is not None and len(pat) > max_stays:
        pat = pat.iloc[:max_stays].copy()

    cohort_out = pd.DataFrame({
        "patient_id": pat["uniquepid"].astype(str),
        "stay_id": pat["patientunitstayid"].astype(str),
        "admit_time": pd.Timestamp("2023-01-01") + pd.to_timedelta(range(len(pat)), unit="h"),
        "los_hours": pat["los_hours"].astype(float),
        "age": pat["age_num"].astype(float),
        "is_female": (pat["gender"].astype(str).str.strip().str.lower() == "female").astype(int),
        "emergency_admit": pat["hospitaladmitsource"].astype(str).str.lower().str.contains("emerg", na=False).astype(int)
        if "hospitaladmitsource" in pat.columns
        else 1,
        "y": (pat["hospitaldischargestatus"].astype(str).str.strip().str.lower() == "expired").astype(int),
    })
    valid_stays = set(cohort_out["stay_id"].tolist())

    event_chunks: List[pd.DataFrame] = []

    # 1. Stream vitalPeriodic
    vital_cols = ["heartrate", "systemicmean", "systemicsystolic", "systemicdiastolic", "respiration", "sao2", "temperature"]
    if vital_p is not None:
        keep = {"patientunitstayid", "observationoffset"} | set(vital_cols)
        for chunk in pd.read_csv(vital_p, usecols=lambda c: c in keep, chunksize=chunksize):
            chunk["stay_id"] = chunk["patientunitstayid"].astype(str)
            chunk = chunk[chunk["stay_id"].isin(valid_stays)].copy()
            if chunk.empty:
                continue
            chunk["hour"] = pd.to_numeric(chunk["observationoffset"], errors="coerce") // 60.0
            chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < horizon_hours)].copy()
            if chunk.empty:
                continue
            present_vcols = [c for c in vital_cols if c in chunk.columns]
            if not present_vcols:
                continue
            melted = chunk.melt(
                id_vars=["stay_id", "hour"],
                value_vars=present_vcols,
                var_name="raw_name",
                value_name="value",
            ).dropna(subset=["value"])
            melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
            melted = melted.dropna(subset=["value"])
            if not melted.empty:
                event_chunks.append(melted[["stay_id", "hour", "raw_name", "value"]])

    # 2. Stream lab
    if lab_p is not None:
        keep = {"patientunitstayid", "labresultoffset", "labname", "labresult"}
        for chunk in pd.read_csv(lab_p, usecols=lambda c: c in keep, chunksize=chunksize):
            chunk = chunk.dropna(subset=["patientunitstayid", "labresultoffset", "labname", "labresult"])
            chunk["stay_id"] = chunk["patientunitstayid"].astype(str)
            chunk = chunk[chunk["stay_id"].isin(valid_stays)].copy()
            if chunk.empty:
                continue
            chunk["hour"] = pd.to_numeric(chunk["labresultoffset"], errors="coerce") // 60.0
            chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < horizon_hours)].copy()
            if chunk.empty:
                continue
            chunk["raw_name"] = chunk["labname"].astype(str).str.strip().str.lower()
            chunk = chunk[chunk["raw_name"].isin(EICU_NAME_MAP)]
            if chunk.empty:
                continue
            chunk["value"] = pd.to_numeric(chunk["labresult"], errors="coerce")
            chunk = chunk.dropna(subset=["value"])
            if not chunk.empty:
                event_chunks.append(chunk[["stay_id", "hour", "raw_name", "value"]])

    events_df = pd.concat(event_chunks, ignore_index=True) if event_chunks else pd.DataFrame(
        columns=["stay_id", "hour", "raw_name", "value"]
    )

    # 3. Stream optional medication
    med_rows: List[pd.DataFrame] = []
    if med_p is not None:
        keep = {"patientunitstayid", "drugstartoffset", "drugname"}
        for chunk in pd.read_csv(med_p, usecols=lambda c: c in keep, chunksize=chunksize):
            chunk = chunk.dropna(subset=["patientunitstayid", "drugname"])
            chunk["stay_id"] = chunk["patientunitstayid"].astype(str)
            chunk = chunk[chunk["stay_id"].isin(valid_stays)].copy()
            if chunk.empty:
                continue
            if "drugstartoffset" in chunk.columns:
                chunk["hour"] = pd.to_numeric(chunk["drugstartoffset"], errors="coerce") // 60.0
                chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < horizon_hours)]
            else:
                chunk["hour"] = 0
            if not chunk.empty:
                med_rows.append(
                    pd.DataFrame({
                        "stay_id": chunk["stay_id"].values,
                        "hour": chunk["hour"].astype(int).values,
                        "medication": chunk["drugname"].astype(str).values,
                    })
                )

    meds_df = pd.concat(med_rows, ignore_index=True) if med_rows else None
    return extract_eicu_from_tables(
        cohort_out, events_df, meds_df, min_age=min_age, min_los_hours=min_los_hours, horizon_hours=horizon_hours
    )
