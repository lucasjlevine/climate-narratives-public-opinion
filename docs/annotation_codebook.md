# Human Annotation Codebook
## Project: How Climate Change Narratives Shape Public Opinion

**Status:** Codebook frozen *before* inspection of automated model outputs for the annotation sample.  
**Unit of analysis:** MediaCloud **article title / headline only** (not full text).  
**Sample:** 200 headlines, year-stratified with within-year outlet-diversity weights (`outputs/annotation_sample_200.csv`).  
**Seed:** 42  
**Annotators:** three independent coders (`annotator1_*` … `annotator3_*`), each labeling the full sample.

---

## 1. Purpose

Human labels provide the construct-validity benchmark for dictionary framing scores and (optionally) for exploratory emotion classifications. Automated scores must **never** pre-fill annotation cells.

Annotators work **independently**. Adjudication happens only after all annotators finish.

---

## 2. General coding rules

1. Code what the **headline is mainly about**, not what a reader might feel.
2. A keyword appearing in a title is **not** sufficient by itself if the headline’s topic is clearly something else (irony, quotation of an opponent, sports metaphor, etc.).
3. **Impacts ≠ negative tone.** A headline about wildfires, floods, or extinctions can be an *impacts* frame and still be journalistically neutral.
4. **Debate / skeptical ≠ denial.** Do not code denial unless the headline asserts falsehood, hoax, scam, or that warming is not happening.
5. If two frames are present, choose the **primary** (dominant topic) and optionally a **secondary**.
6. If unclear, use `none_unclear` and explain in notes.
7. Do not use knowledge of later full-text articles; titles only.

---

## 3. Primary / secondary framing

Allowed labels:

| Label | Definition | Examples (illustrative) | Non-examples |
|---|---|---|---|
| `science` | Headline centers climate research, findings, scientific institutions, physical climate processes as knowledge claims | “NOAA: 2023 hottest year on record”; “IPCC warns…” | Political fight *about* a science report (often `politics`) |
| `scientific_uncertainty` | Incomplete knowledge, open questions, contested evidence **without** claiming climate change is fake | “Scientists still uncertain about cloud feedbacks”; “Skeptical of new study’s methods” | “Climate change is a hoax” → `skepticism_denial` |
| `skepticism_denial` | Asserts climate change / warming is fake, a hoax/scam, or that scientists are lying | “Global warming hoax exposed” | “Debate heats up in Senate” → usually `politics` |
| `politics` | Elections, parties, presidents, Congress, legislation fights, partisan conflict | “Biden climate bill faces GOP opposition” | Clean-energy *policy solution* without partisan conflict may be `solutions` |
| `economics` | Costs, jobs, markets, prices, industry profits, fossil-fuel business framing | “Climate rules could cost manufacturing jobs” | Carbon tax as a *policy instrument* may be `solutions` or `politics`—use judgment |
| `solutions` | Mitigation, adaptation, renewables, net-zero, named climate policies as actions | “Solar boom cuts emissions”; “Cities adapt to rising seas” | Pure disaster story with no response → `impacts` |
| `impacts` | Physical/social consequences (extremes, health, migration, ecosystems) without being primarily science-methods or politics | “Floods displace thousands amid warming” | “Fear grips coastal towns” alone is tone, not automatically impacts |
| `other` | Clearly on-topic climate headline that fits none of the above | Lifestyle, arts, sports metaphors tied to climate | — |
| `none_unclear` | Cannot tell from the title | Extremely vague or truncated titles | — |

**Secondary frame:** optional; use the same label set or leave blank.

---

## 4. Emotional language

`annotatorK_emotional_language` — free text using this scheme:

- `none` — no clear emotion lexicon beyond ordinary news wording
- one or more of: `fear`, `anger`, `hope`, `sadness`, `urgency`, `other:<word>`

Mark emotional **language in the headline**, not inferred audience feelings.

This human scheme is **not** identical to the NRC emotion lexicon used in exploratory corpus scoring (NRC: anger, anticipation, disgust, fear, joy, sadness, surprise, trust). Overlap is partial (`fear` / `anger` / `sadness`); `hope` and `urgency` are climate-headline constructs without direct NRC labels.

---

## 5. Tone (about climate issue presentation)

`negative` / `neutral` / `positive`

- Tone is about how climate change / response is **evaluated** in the headline wording.
- Describing a disaster impact can still be `neutral` journalism.
- Mockery of climate science → often `negative` *and* possibly `skepticism_denial`.
- Celebrating a climate solution → often `positive` *and* `solutions`.

---

## 6. Risk / opportunity / neutral

Optional field in the spreadsheet. **In the completed 200-headline round, annotators skipped `risk_opportunity_neutral`.** Do not treat empty risk/opportunity cells as `neutral`.

If coded in a future round, use:

| Label | Meaning in this project |
|---|---|
| `risk` | Headline emphasizes climate hazards, damages, threats, dangers |
| `opportunity` | Headline emphasizes benefits, gains, upside of climate action or transition |
| `neutral` | Neither; descriptive, procedural, or mixed without clear valence of risk/opportunity |

Corporate ClimateBERT “risk/opportunity” labels are **not** the coding target here.

---

## 7. Workflow

1. Annotator 1 completes `annotator1_*` fields (except skipped risk/opportunity).
2. Annotators 2 and 3 complete their columns independently without seeing other annotators.
3. Compute agreement: **Fleiss’ κ** across three annotators (plus pairwise Cohen’s κ) on primary frame and tone.
4. Adjudicate into `adjudicated_*`. **This round used automated majority vote** (see §8a); true ties are left blank for optional human review.
5. Only then compare consensus labels to automated dictionaries / optional models.

---

## 8. Agreement statistics

- **Three annotators (this study):** Fleiss’ kappa on primary frame; report pairwise Cohen’s kappa and percent unanimous as well.
- **Two annotators only:** Cohen’s kappa.
- Interpret κ cautiously on imbalanced label distributions; show confusion / crosstabs.
- Multi-label `emotional_language` strings make nominal κ harder to interpret; treat as exploratory.

### 8a. Automated majority-vote adjudication (this round)

Consensus labels were filled programmatically (`analysis.annotation.apply_majority_adjudication`), not in a live adjudication meeting:

| Rule | Behavior |
|---|---|
| Unanimous or 2+ agreeing non-empty labels | Write that label to `adjudicated_*` |
| Tie (no unique majority among filled labels) | Leave `adjudicated_*` blank; status `tie` in notes |
| Only one annotator filled the field | Leave blank; status `insufficient` |
| `risk_opportunity_neutral` | Never imputed (`skipped`) |
| `emotional_language` | Labels normalized (case, comma spacing, token sort) before voting |

`adjudication_notes` records `method=majority_vote` plus per-field status. Row-level summary: `outputs/annotation_adjudication_summary.csv`.

---

## 9. What not to do

- Do not paste model predictions into annotation columns.
- Do not treat MediaCloud missing years/outlets as “no coverage.”
- Do not code `skepticism_denial` from the words “debate” or “skeptical” alone.
- Do not equate impact coverage with anti-climate sentiment.
- Do not impute skipped `risk_opportunity_neutral` values.
