# Remaining data requirements and manual tasks

## Required manual work

1. **Human annotation** of `outputs/annotation_sample_200.csv` using `docs/annotation_codebook.md`.
   - **Status:** three independent annotators finished the 200 headlines.
   - `risk_opportunity_neutral` was **skipped** by design in this round.
   - **Adjudication:** automated majority vote applied (`adjudicated_*`); true ties left blank (20 primary-frame ties). Optional human review of ties remains.
2. **Compute inter-annotator agreement** — Fleiss’ κ (3 coders) plus pairwise Cohen’s κ on primary frame and tone (**done** in notebook Section 4).
3. **Compare consensus labels** to automated `frame_*` indicators (and optional exploratory models) — notebook Section 4/9 cells can use `adjudicated_primary_frame` where filled.
4. **Close reading** of years/quarters with large framing shifts (especially where full corpus and fixed panel diverge).

## Data gaps / unavailable comparisons

| Desired item | Status |
|---|---|
| Broader vs primary MediaCloud query corpora | **Unavailable.** All yearly exports use the same query: `"climate change" OR "global warming" OR "climate disaster" OR "climate crisis"` (collection `34412234`). Robustness item deferred unless a second export is obtained. |
| Clean CCAM personal/collective efficacy items | **Unavailable** in `CCAM_SPSS_Data_2008-2025.csv`. Use documented proxies only (`discuss_GW`, `when_harm_US`) without calling them efficacy. |
| Article body text for primary analysis | Intentionally out of scope (titles only). Scraped text under `inputs/mediacloud/scraped/` remains available for optional sensitivity work. |
| Complete 2026 calendar year | Export ends 2026-11-04; exclude from primary 2008–2025 trends. |
| Second MediaCloud collection / outlet universe documentation beyond counts | Collection ID known; deeper inventory change logs not in-repo. |
| Title-only subset restricted to climate-keyword headlines | Optional sensitivity: repeat framing trends on the ~17% of titles with explicit climate keywords (or re-export MediaCloud with title-only matching if available). |
| Risk / opportunity human labels | **Skipped** in the completed annotation round. |

## Optional follow-ups (not required for minimum defensible paper)

- After adjudication, exploratory ClimateBERT checks remain optional; do **not** promote ClimateBERT to primary RQ1 evidence if agreement with human labels is weak, and do not require risk/opportunity columns that were skipped.
- Obtain an alternate MediaCloud query (e.g., adding `greenhouse gas` / `carbon emissions`) for query-sensitivity analysis.
- Adjudication meeting notes for the paper appendix.
