"""The two input tables: what columns they hold, and checking a file against that.

COLUMNS is the single description of the schema. The templates and the data
dictionary in templates/ are written from it, and the loaders check against it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dtic.config import Config
from dtic.errors import PipelineError


class SchemaError(PipelineError):
    """An input table does not match its schema. The message lists every problem."""


@dataclass(frozen=True)
class Column:
    table: str            # clinical | fc
    name: str
    kind: str             # id | number | binary | choice | text
    description: str
    needed_for: str = ""  # analyses that need it, comma separated. empty: always
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()

    @property
    def allowed(self) -> str:
        if self.kind == "binary":
            return "0 or 1"
        if self.choices:
            return " | ".join(self.choices)
        if self.low is not None and self.high is not None:
            return f"{self.low:g} to {self.high:g}"
        if self.low is not None:
            return f">= {self.low:g}"
        return ""


FC_STATES = ("full", "empty", "change")
# roi: ROI-to-ROI. sbc: seed-based, a seed to a target cluster or region. yeo7: the
# Yeo 2011 seven-network parcellation, between two networks or within one
FC_ANALYSES = ("roi", "sbc", "yeo7")
ANALYSIS_LABELS = {"roi": "ROI-to-ROI", "sbc": "seed-based", "yeo7": "Yeo7 network"}
# the networks in the atlas's own order, which is also the order a pair is written in
YEO7_NETWORKS = ("Visual", "Somatomotor", "DorsalAttention", "VentralAttention", "Limbic",
                 "Frontoparietal", "Default")
# other names the same networks go by (Schaefer labels, common shorthand). matched after
# lowercasing and dropping everything but letters and digits
_YEO7_ALIASES = {
    "Visual": ("visual", "vis"),
    "Somatomotor": ("somatomotor", "sommot", "smn", "sensorimotor"),
    "DorsalAttention": ("dorsalattention", "dorsattn", "dan"),
    "VentralAttention": ("ventralattention", "salventattn", "salienceventralattention",
                         "salience", "van"),
    "Limbic": ("limbic",),
    "Frontoparietal": ("frontoparietal", "frontoparietalcontrol", "cont", "control", "fpn", "fpcn"),
    "Default": ("default", "defaultmode", "dmn"),
}
_YEO7_LOOKUP = {alias: name for name, aliases in _YEO7_ALIASES.items() for alias in aliases}
_YEO7_LOOKUP.update({f"7networks{i + 1}": name for i, name in enumerate(YEO7_NETWORKS)})


def yeo7_network(label) -> str | None:
    """The canonical Yeo7 network name for a label, or None when it is not one."""
    return _YEO7_LOOKUP.get(re.sub(r"[^a-z0-9]", "", str(label).lower()))

COHORTS = ("msbladder", "ioab")
MS, IOAB = COHORTS

COLUMNS = [
    Column("clinical", "subject_id", "id",
           "Coded subject ID. Must match the scan's file or folder name. No names, dates or record numbers."),
    Column("clinical", "cohort", "choice",
           "Which study the subject is from. Every question except q2 uses the msbladder rows only.",
           choices=COHORTS),
    Column("clinical", "sex", "choice",
           "Sex. The MS against iOAB comparison is made in women only.",
           needed_for="q2_ms_vs_ioab", choices=("female", "male")),
    Column("clinical", "age", "number",
           "Age in years at the baseline scan. The MS against iOAB comparison is adjusted for it.",
           needed_for="q2_ms_vs_ioab", low=18, high=120),
    Column("clinical", "do_present", "binary",
           "Detrusor overactivity on urodynamics: 1 present, 0 absent.",
           needed_for="q3_detrusor_overactivity"),
    Column("clinical", "nbss_total", "number",
           "Neurogenic Bladder Symptom Score, total, at baseline.",
           needed_for="q4_symptom_severity, q5_treatment_response", low=0, high=74),
    Column("clinical", "diary_voids_per_day", "number",
           "Bladder diary: mean voids per day at baseline.",
           needed_for="q4_symptom_severity", low=0),
    Column("clinical", "diary_urgency_per_day", "number",
           "Bladder diary: mean urgency episodes per day at baseline.",
           needed_for="q4_symptom_severity", low=0),
    Column("clinical", "diary_incontinence_per_day", "number",
           "Bladder diary: mean incontinence episodes per day at baseline.",
           needed_for="q4_symptom_severity", low=0),
    Column("clinical", "arm", "choice",
           "Treatment arm. Only read when q5 is on.",
           needed_for="q5_treatment_response", choices=("active", "sham")),
    Column("clinical", "nbss_total_post", "number",
           "NBSS total right after treatment. Only read when q5 is on.",
           needed_for="q5_treatment_response", low=0, high=74),
    Column("fc", "subject_id", "id", "Coded subject ID, as in the clinical table."),
    Column("fc", "state", "choice",
           "Bladder state of the scan. 'change' rows are optional: without them the "
           "pipeline computes full minus empty itself.",
           choices=FC_STATES),
    Column("fc", "analysis", "choice",
           "Which FC analysis the row comes from: roi (ROI-to-ROI), sbc (seed-based, a seed to "
           "a target cluster or region) or yeo7 (Yeo 7-network, between two networks or within one).",
           choices=FC_ANALYSES),
    Column("fc", "source", "text",
           "roi: one ROI of the pair. sbc: the seed. yeo7: a network, one of "
           + ", ".join(YEO7_NETWORKS) + " (Schaefer names such as SomMot or SalVentAttn also work). "
           "Use the same name for every subject and state."),
    Column("fc", "target", "text",
           "roi: the other ROI of the pair. sbc: the target cluster or region. yeo7: the other "
           "network, or the same network again for within-network FC. ROI and Yeo7 pairs have "
           "no direction, so A to B and B to A are the same connection and may appear only once."),
    Column("fc", "fc_z", "number", "Functional connectivity value, Fisher z."),
]


def columns(table: str) -> list[Column]:
    return [c for c in COLUMNS if c.table == table]


def template(table: str) -> pd.DataFrame:
    """An empty table with the right header."""
    return pd.DataFrame(columns=[c.name for c in columns(table)])


def data_dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        [{"table": c.table, "column": c.name, "type": c.kind, "allowed": c.allowed,
          "needed_for": c.needed_for or "always", "description": c.description}
         for c in COLUMNS]
    )


def write_templates(folder: Path) -> list[Path]:
    """Write the two empty templates and the data dictionary."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, frame in [("clinical_template.csv", template("clinical")),
                        ("fc_template.csv", template("fc")),
                        ("data_dictionary.csv", data_dictionary())]:
        frame.to_csv(folder / name, index=False, lineterminator="\n")
        out.append(folder / name)
    return out


def _read(path: Path) -> pd.DataFrame:
    try:
        # everything as text first, so ids like 001 keep their zeros and bad cells can be named
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001  pandas raises several unrelated types here
        raise SchemaError(f"{path}: cannot be read as csv ({exc})") from exc
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame.apply(lambda col: col.str.strip())


def _check_values(frame: pd.DataFrame, spec: Column, problems: list[str], label: str) -> pd.Series:
    """Convert one column to its type. Blank cells become missing. Bad cells are reported."""
    raw = frame[spec.name]
    blank = raw.eq("") | raw.str.lower().isin(["na", "nan", "n/a", "null"])

    def report(bad: pd.Series, why: str) -> None:
        if bad.any():
            rows = ", ".join(str(i + 2) for i in np.flatnonzero(bad.to_numpy())[:5])
            more = f" and {int(bad.sum()) - 5} more" if bad.sum() > 5 else ""
            problems.append(f"{label}: column {spec.name} {why} (file row {rows}{more})")

    if spec.kind in ("id", "text"):
        report(blank, "is empty")
        return raw
    if spec.kind == "choice":
        lowered = raw.str.lower()
        report(~blank & ~lowered.isin(spec.choices), f"must be one of {spec.allowed}")
        return lowered.where(~blank, other=pd.NA)
    values = pd.to_numeric(raw.where(~blank), errors="coerce")
    report(~blank & (values.isna() | ~np.isfinite(values)), "must be a number")
    if spec.kind == "binary":
        report(values.notna() & ~values.isin([0, 1]), "must be 0 or 1")
    if spec.low is not None:
        report(values < spec.low, f"is below {spec.low:g}")
    if spec.high is not None:
        report(values > spec.high, f"is above {spec.high:g}")
    return values


def _load(path: Path, table: str, required: set[str]) -> pd.DataFrame:
    path = Path(path)
    label = path.name
    frame = _read(path)
    specs = {c.name: c for c in columns(table)}
    problems = []
    missing = [c for c in specs if c in required and c not in frame.columns]
    if missing:
        problems.append(f"{label}: missing column(s) {', '.join(missing)}")
    dupes = sorted({c for c in frame.columns if list(frame.columns).count(c) > 1})
    if dupes:
        problems.append(f"{label}: column(s) appear twice: {', '.join(dupes)}")
    if problems:
        raise SchemaError("\n".join(problems))
    out = pd.DataFrame(index=frame.index)
    for name, spec in specs.items():
        if name in frame.columns:
            out[name] = _check_values(frame, spec, problems, label)
    # columns the schema does not know are carried along untouched, never tested
    for name in frame.columns:
        if name not in specs:
            out[name] = frame[name]
    if problems:
        raise SchemaError("\n".join(problems))
    return out


def clinical_required(cfg: Config) -> set[str]:
    """Columns the enabled analyses need. A column for a disabled analysis may be absent."""
    on = set(cfg.enabled_analyses())
    need = {"subject_id", "cohort"}
    for c in columns("clinical"):
        wanted = {a.strip() for a in c.needed_for.split(",") if a.strip()}
        if wanted & on:
            need.add(c.name)
    return need


def load_clinical(path: Path, cfg: Config) -> pd.DataFrame:
    frame = _load(path, "clinical", clinical_required(cfg))
    dup = frame["subject_id"][frame["subject_id"].duplicated()].unique()
    if len(dup):
        raise SchemaError(f"{Path(path).name}: subject_id appears more than once: {', '.join(dup[:5])}")
    return frame.reset_index(drop=True)


def connection_label(analysis: str, source: str, target: str) -> str:
    """How a connection is named in the results. Within-network Yeo7 FC is the network alone."""
    return source if analysis == "yeo7" and source == target else f"{source}__{target}"


def _fc_pairs(frame: pd.DataFrame, problems: list[str], label: str) -> pd.DataFrame:
    """Checks source and target for each analysis, writes undirected pairs in one fixed
    order and adds the connection label."""
    frame = frame.copy()

    def report(bad: np.ndarray, why: str) -> None:
        if bad.any():
            rows = ", ".join(str(i + 2) for i in np.flatnonzero(bad)[:5])
            more = f" and {int(bad.sum()) - 5} more" if bad.sum() > 5 else ""
            problems.append(f"{label}: {why} (file row {rows}{more})")

    analysis = frame["analysis"].astype("string").fillna("")
    yeo = analysis.eq("yeo7").to_numpy()
    roi = analysis.eq("roi").to_numpy()
    for col in ("source", "target"):
        canon = frame[col].map(yeo7_network)
        report(yeo & canon.isna().to_numpy(), f"yeo7 {col} must be one of {', '.join(YEO7_NETWORKS)}")
        ok = yeo & canon.notna().to_numpy()
        frame.loc[ok, col] = canon[ok]
    report(roi & frame["source"].eq(frame["target"]).to_numpy(),
           "roi source and target are the same ROI")

    rank = {name: i for i, name in enumerate(YEO7_NETWORKS)}
    source, target = frame["source"].to_numpy(copy=True), frame["target"].to_numpy(copy=True)
    for i in np.flatnonzero(roi | yeo):
        a, b = source[i], target[i]
        flip = rank.get(b, 99) < rank.get(a, 99) if yeo[i] else b < a
        if flip:
            source[i], target[i] = b, a
    frame["source"], frame["target"] = source, target
    frame["connection"] = [connection_label(an, so, ta)
                           for an, so, ta in zip(analysis, source, target)]
    return frame


def load_fc(path: Path) -> pd.DataFrame:
    path = Path(path)
    try:
        frame = _load(path, "fc", {c.name for c in columns("fc")})
    except SchemaError as exc:
        if "missing column" in str(exc) and "connection" in _read(path).columns:
            raise SchemaError(
                f"{exc}\n{path.name}: this is the old layout with a single connection column. "
                "Each row now needs analysis (roi, sbc or yeo7), source and target instead. "
                "See templates/fc_template.csv and templates/data_dictionary.csv."
            ) from exc
        raise
    problems: list[str] = []
    frame = _fc_pairs(frame, problems, path.name)
    if problems:
        raise SchemaError("\n".join(problems))
    key = ["subject_id", "state", "analysis", "connection"]
    dup = frame[frame.duplicated(key, keep=False)]
    if len(dup):
        first = dup.iloc[0]
        raise SchemaError(
            f"{path.name}: {len(dup)} rows repeat a subject, state and connection "
            f"(first: {first.subject_id}, {first.state}, {first.analysis} {first.connection}). "
            "ROI and Yeo7 pairs have no direction: A to B and B to A are the same connection."
        )
    return frame.reset_index(drop=True)


def fc_column(state: str, analysis: str, connection: str) -> str:
    return f"fc__{state}__{analysis}__{connection}"


def parse_fc_column(col: str) -> tuple[str, str, str]:
    """(state, analysis, connection) from a column name made by fc_column."""
    _, state, analysis, connection = col.split("__", 3)
    return state, analysis, connection


def fc_wide(fc: pd.DataFrame) -> pd.DataFrame:
    """One row per subject, one column per state, analysis and connection.

    change = full minus empty, computed wherever both exist. A supplied change row
    wins over the computed value, so values exported as differences can be used as is.
    """
    if "connection" not in fc.columns:  # a table built in code rather than read by load_fc
        fc = fc.assign(connection=[connection_label(a, s, t) for a, s, t in
                                   zip(fc["analysis"], fc["source"], fc["target"])])
    wide = fc.pivot(index="subject_id", columns=["state", "analysis", "connection"], values="fc_z")
    outcomes = sorted(set(zip(fc["analysis"], fc["connection"])),
                      key=lambda ac: (FC_ANALYSES.index(ac[0]), ac[1]))

    def get(state: str, analysis: str, conn: str) -> pd.Series:
        if (state, analysis, conn) in wide.columns:
            return wide[(state, analysis, conn)]
        return pd.Series(np.nan, index=wide.index)

    cols = {}
    for analysis, conn in outcomes:
        full, empty = get("full", analysis, conn), get("empty", analysis, conn)
        given = get("change", analysis, conn)
        cols[fc_column("full", analysis, conn)] = full
        cols[fc_column("empty", analysis, conn)] = empty
        cols[fc_column("change", analysis, conn)] = given.where(given.notna(), full - empty)
    out = pd.DataFrame(cols, index=wide.index)
    return out.dropna(axis=1, how="all").reset_index()
