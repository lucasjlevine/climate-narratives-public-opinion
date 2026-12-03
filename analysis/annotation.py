"""Human annotation sample design and agreement helpers.

IMPORTANT: The codebook must be written *before* inspecting automated model
outputs. Annotation fields are exported empty — never pre-filled with model
predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.paths import RANDOM_SEED

N_ANNOTATORS = 3

# Empty fields for human coders (three independent annotators + adjudication)
ANNOTATION_FIELDS = [
    *(
        field
        for i in range(1, N_ANNOTATORS + 1)
        for field in (
            f"annotator{i}_primary_frame",
            f"annotator{i}_secondary_frame",
            f"annotator{i}_emotional_language",  # codebook scheme, not NRC
            f"annotator{i}_tone",  # negative / neutral / positive
            f"annotator{i}_risk_opportunity_neutral",  # optional; skipped in this round
            f"annotator{i}_notes",
        )
    ),
    "adjudicated_primary_frame",
    "adjudicated_secondary_frame",
    "adjudicated_emotional_language",
    "adjudicated_tone",
    "adjudicated_risk_opportunity_neutral",
    "adjudication_notes",
]

PRIMARY_FRAME_LABELS = [
    "science",
    "scientific_uncertainty",
    "skepticism_denial",
    "politics",
    "economics",
    "solutions",
    "impacts",  # climate impacts/disaster consequences without being "negative tone"
    "other",
    "none_unclear",
]

AGREEMENT_FIELDS = (
    "primary_frame",
    "tone",
    "emotional_language",
)


@dataclass
class SampleDesign:
    n_target: int
    seed: int
    n_years: int
    base_per_year: int
    remainder_years: list[int]
    n_drawn: int
    n_outlets_in_sample: int
    year_allocation: dict[int, int]


def stratified_headline_sample(
    corpus: pd.DataFrame,
    *,
    n: int = 200,
    seed: int = RANDOM_SEED,
    year_min: int | None = None,
    year_max: int | None = None,
) -> tuple[pd.DataFrame, SampleDesign, pd.DataFrame]:
    """Year-stratified random sample with outlet diversity constraints.

    Allocation
    ----------
    - Equal base allocation across years in the study window.
    - Remainder years receive +1 by deterministic round-robin from seed order.
    - Within each year, sample without replacement.
    - Soft outlet diversity: within-year sampling uses probability weights
      inversely related to outlet frequency that year (capped), so large wires
      do not dominate while small outlets remain includable.

    Inclusion probability for unit i in year y with within-year weight w_i:
        P(i selected | year y) ≈ (n_y * w_i) / sum_j w_j
    for sampling without replacement this is approximate; we record the
    design weights used for transparency.
    """
    df = corpus.copy()
    if year_min is not None:
        df = df[df["year"] >= year_min]
    if year_max is not None:
        df = df[df["year"] <= year_max]
    df = df.sort_values(["year", "id"]).reset_index(drop=True)

    years = sorted(df["year"].unique().tolist())
    n_years = len(years)
    if n_years == 0:
        raise ValueError("No rows available for sampling")
    if n < n_years:
        raise ValueError(f"n={n} smaller than number of years={n_years}")

    base = n // n_years
    rem = n % n_years
    rng = np.random.default_rng(seed)
    # Remainder distributed to a random permutation of years (reproducible)
    rem_years = rng.permutation(years)[:rem].tolist() if rem else []
    allocation = {y: base + (1 if y in rem_years else 0) for y in years}

    parts: list[pd.DataFrame] = []
    weight_rows: list[dict] = []
    for y in years:
        g = df[df["year"] == y].copy()
        n_y = allocation[y]
        n_y = min(n_y, len(g))
        # Inverse-frequency weights (sqrt dampening); floor so rare outlets aren't extreme
        outlet_counts = g["outlet"].value_counts()
        g["outlet_n_year"] = g["outlet"].map(outlet_counts)
        g["design_weight"] = 1.0 / np.sqrt(g["outlet_n_year"].clip(lower=1))
        # Convert to sampling probabilities
        p = g["design_weight"].to_numpy(dtype=float)
        p = p / p.sum()
        idx = rng.choice(g.index.to_numpy(), size=n_y, replace=False, p=p)
        take = g.loc[idx].copy()
        take["sample_year_allocation"] = allocation[y]
        take["inclusion_prob_approx"] = take["design_weight"] * n_y / g["design_weight"].sum()
        parts.append(take)
        for _, row in take.iterrows():
            weight_rows.append(
                {
                    "id": row["id"],
                    "year": y,
                    "outlet": row["outlet"],
                    "design_weight": row["design_weight"],
                    "inclusion_prob_approx": row["inclusion_prob_approx"],
                    "n_year_population": len(g),
                    "n_year_sample": n_y,
                }
            )

    sample = pd.concat(parts, ignore_index=True)
    sample = sample.sort_values(["year", "outlet", "id"]).reset_index(drop=True)
    sample.insert(0, "annotation_id", [f"ANN-{i:04d}" for i in range(1, len(sample) + 1)])

    design = SampleDesign(
        n_target=n,
        seed=seed,
        n_years=n_years,
        base_per_year=base,
        remainder_years=sorted(rem_years),
        n_drawn=len(sample),
        n_outlets_in_sample=int(sample["outlet"].nunique()),
        year_allocation=allocation,
    )
    weights = pd.DataFrame(weight_rows)
    return sample, design, weights


def export_labeling_spreadsheet(sample: pd.DataFrame, path) -> pd.DataFrame:
    """Export titles + empty annotation fields (no model predictions)."""
    cols = [
        "annotation_id",
        "id",
        "publish_date",
        "year",
        "outlet",
        "title_original",
        "url",
        "inclusion_prob_approx",
    ]
    out = sample[cols].copy()
    for field in ANNOTATION_FIELDS:
        out[field] = ""
    out.to_csv(path, index=False)
    return out


def _filled(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("") & series.astype(str).ne("nan")


def annotator_columns(field: str, n_annotators: int = N_ANNOTATORS) -> list[str]:
    return [f"annotator{i}_{field}" for i in range(1, n_annotators + 1)]


def cohens_kappa(y1: pd.Series, y2: pd.Series) -> float:
    """Cohen's kappa for two annotators (nominal labels)."""
    mask = _filled(y1) & _filled(y2)
    a = y1[mask].astype(str).str.strip().to_numpy()
    b = y2[mask].astype(str).str.strip().to_numpy()
    if len(a) == 0:
        return float("nan")
    labels = sorted(set(a) | set(b))
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=float)
    for x, y in zip(a, b):
        mat[idx[x], idx[y]] += 1
    n = mat.sum()
    po = np.trace(mat) / n
    pe = (mat.sum(axis=0) * mat.sum(axis=1)).sum() / (n**2)
    if pe == 1:
        return 1.0
    return float((po - pe) / (1 - pe))


def fleiss_kappa(ratings: pd.DataFrame) -> float:
    """Fleiss' kappa for ≥3 annotators; columns are annotators, rows are items."""
    # Convert to category counts per item
    cats = sorted(
        {
            str(v).strip()
            for col in ratings.columns
            for v in ratings[col]
            if _filled(pd.Series([v])).iloc[0]
        }
    )
    if not cats:
        return float("nan")
    n_items = len(ratings)
    n_raters = ratings.shape[1]
    counts = np.zeros((n_items, len(cats)), dtype=float)
    cat_idx = {c: i for i, c in enumerate(cats)}
    for i, (_, row) in enumerate(ratings.iterrows()):
        for v in row:
            key = str(v).strip()
            if key in cat_idx:
                counts[i, cat_idx[key]] += 1
    # Agreement
    P_i = ((counts**2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = P_i.mean()
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    P_e = (p_j**2).sum()
    if P_e == 1:
        return 1.0
    return float((P_bar - P_e) / (1 - P_e))


def percent_agreement(ratings: pd.DataFrame) -> float:
    """Share of items where all filled annotator columns are identical."""
    if ratings.empty:
        return float("nan")
    vals = ratings.astype(str).apply(lambda s: s.str.strip())
    return float((vals.nunique(axis=1) == 1).mean())


def annotation_fill_summary(df: pd.DataFrame, n_annotators: int = N_ANNOTATORS) -> pd.DataFrame:
    rows = []
    for i in range(1, n_annotators + 1):
        for field in (
            "primary_frame",
            "secondary_frame",
            "emotional_language",
            "tone",
            "risk_opportunity_neutral",
            "notes",
        ):
            col = f"annotator{i}_{field}"
            if col not in df.columns:
                continue
            rows.append(
                {
                    "annotator": i,
                    "field": field,
                    "n_filled": int(_filled(df[col]).sum()),
                    "n_rows": len(df),
                }
            )
    for field in (
        "primary_frame",
        "secondary_frame",
        "emotional_language",
        "tone",
        "risk_opportunity_neutral",
    ):
        col = f"adjudicated_{field}"
        if col not in df.columns:
            continue
        rows.append(
            {
                "annotator": "adjudicated",
                "field": field,
                "n_filled": int(_filled(df[col]).sum()),
                "n_rows": len(df),
            }
        )
    return pd.DataFrame(rows)


def annotation_agreement_report(
    df: pd.DataFrame,
    *,
    fields: tuple[str, ...] = AGREEMENT_FIELDS,
    n_annotators: int = N_ANNOTATORS,
) -> dict[str, dict]:
    """Fleiss' κ plus pairwise Cohen's κ for each coded field.

    Only rows where *all* annotators filled the field enter Fleiss / unanimous
    stats. Pairwise Cohen uses the pairwise-complete subset.
    """
    out: dict[str, dict] = {}
    for field in fields:
        cols = [c for c in annotator_columns(field, n_annotators) if c in df.columns]
        if len(cols) < 2:
            continue
        ratings = df[cols].copy()
        all_filled = pd.concat([_filled(ratings[c]) for c in cols], axis=1).all(axis=1)
        sub = ratings.loc[all_filled]
        pairwise = {}
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                pairwise[f"{a}_vs_{b}"] = {
                    "n": int((_filled(df[a]) & _filled(df[b])).sum()),
                    "kappa": cohens_kappa(df[a], df[b]),
                }
        out[field] = {
            "n_all_annotators_filled": int(all_filled.sum()),
            "n_rows": len(df),
            "fleiss_kappa": fleiss_kappa(sub) if len(sub) else float("nan"),
            "percent_unanimous": percent_agreement(sub) if len(sub) else float("nan"),
            "pairwise_cohens_kappa": pairwise,
            "fill_by_annotator": {c: int(_filled(df[c]).sum()) for c in cols},
        }
    return out


def confusion_against_consensus(
    human: pd.Series,
    auto: pd.Series,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Confusion matrix: rows = human consensus, cols = automated label."""
    mask = _filled(human) & _filled(auto)
    h = human[mask].astype(str).str.strip()
    a = auto[mask].astype(str).str.strip()
    if labels is None:
        labels = sorted(set(h) | set(a))
    return pd.crosstab(h, a, rownames=["human"], colnames=["auto"]).reindex(
        index=labels, columns=labels, fill_value=0
    )


# ---------------------------------------------------------------------------
# Automated majority-vote adjudication
# ---------------------------------------------------------------------------

ADJUDICATION_FIELDS = (
    "primary_frame",
    "secondary_frame",
    "emotional_language",
    "tone",
)

# Optional field skipped by annotators in this round — never imputed.
SKIPPED_ADJUDICATION_FIELDS = ("risk_opportunity_neutral",)


def normalize_label(value: object, *, field: str) -> str:
    """Strip / lightly normalize a single annotator label for comparison."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    if field == "emotional_language":
        # "fear,urgency" / "fear, urgency" / token order variants → canonical
        parts = [p.strip().lower() for p in text.split(",") if p.strip()]
        if not parts:
            return ""
        if parts == ["none"]:
            return "none"
        # keep first spelling of other:<word> but sort multi-label sets
        return ", ".join(sorted(parts))
    if field == "tone":
        return text.lower()
    return text


def majority_vote(labels: list[str], *, min_votes: int = 2) -> tuple[str, str]:
    """Return (winner_or_empty, status).

    status ∈ {unanimous, majority, tie, insufficient, empty}
    """
    vals = [v for v in labels if v]
    if not vals:
        return "", "empty"
    counts: dict[str, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_label, top_n = ranked[0]
    # Explicit tie among leading labels (e.g. 1-1-1 or 1-1 with one missing)
    if len(ranked) > 1 and ranked[1][1] == top_n:
        return "", "tie"
    if top_n < min_votes:
        return "", "insufficient"
    if top_n == len(vals):
        return top_label, "unanimous"
    return top_label, "majority"


def adjudicate_row(
    row: pd.Series,
    *,
    fields: tuple[str, ...] = ADJUDICATION_FIELDS,
    n_annotators: int = N_ANNOTATORS,
    min_votes: int = 2,
) -> dict[str, str]:
    """Majority-vote one spreadsheet row into adjudicated_* columns."""
    out: dict[str, str] = {
        "adjudicated_primary_frame": "",
        "adjudicated_secondary_frame": "",
        "adjudicated_emotional_language": "",
        "adjudicated_tone": "",
        "adjudicated_risk_opportunity_neutral": "",  # intentionally never filled
        "adjudication_notes": "",
    }
    note_parts: list[str] = ["method=majority_vote"]
    for field in fields:
        raw = [
            row.get(f"annotator{i}_{field}", "")
            for i in range(1, n_annotators + 1)
        ]
        norms = [normalize_label(v, field=field) for v in raw]
        # Prefer a raw spelling that matches the winning normalized form
        winner_norm, status = majority_vote(norms, min_votes=min_votes)
        if winner_norm:
            # map back to a display form from an annotator who cast that vote
            display = winner_norm
            for raw_v, norm_v in zip(raw, norms):
                if norm_v == winner_norm and str(raw_v).strip():
                    display = str(raw_v).strip()
                    break
            if field == "emotional_language":
                display = winner_norm  # use canonical multi-label form
            out[f"adjudicated_{field}"] = display
        note_parts.append(f"{field}={status}" + (f":{winner_norm}" if winner_norm else ""))
    for field in SKIPPED_ADJUDICATION_FIELDS:
        note_parts.append(f"{field}=skipped")
    out["adjudication_notes"] = "; ".join(note_parts)
    return out


def apply_majority_adjudication(
    df: pd.DataFrame,
    *,
    fields: tuple[str, ...] = ADJUDICATION_FIELDS,
    n_annotators: int = N_ANNOTATORS,
    min_votes: int = 2,
    overwrite: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill adjudicated_* via majority vote; return (df, summary).

    True ties and single-annotator-only labels are left blank and flagged in
    ``adjudication_notes``. ``risk_opportunity_neutral`` is never imputed.
    """
    out = df.copy()
    summaries: list[dict] = []
    for idx, row in out.iterrows():
        if not overwrite:
            existing = str(row.get("adjudicated_primary_frame", "")).strip()
            if existing:
                continue
        decision = adjudicate_row(
            row, fields=fields, n_annotators=n_annotators, min_votes=min_votes
        )
        for k, v in decision.items():
            out.at[idx, k] = v
        # parse statuses for summary table
        note = decision["adjudication_notes"]
        status_map = {}
        for part in note.split("; ")[1:]:
            if "=" not in part:
                continue
            k, rest = part.split("=", 1)
            status_map[k] = rest.split(":", 1)[0]
        summaries.append({"annotation_id": row.get("annotation_id", idx), **status_map})
    summary = pd.DataFrame(summaries)
    return out, summary
