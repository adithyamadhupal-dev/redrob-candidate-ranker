# Redrob Intelligent Candidate Discovery Ranker

This repository contains a complete, offline, CPU-only ranking system for the Redrob Intelligent Candidate Discovery and Ranking Hackathon.

The goal is to rank the top 100 candidates from `candidates.jsonl` for the released Senior AI Engineer job description and produce a validator-compliant CSV with:

```text
candidate_id,rank,score,reasoning
```

## Setup

```bash
pip install -r requirements.txt
```

The ranker never calls hosted LLMs or external APIs during ranking. For the strongest semantic scores, place a local copy of `all-MiniLM-L6-v2` at:

```text
models/all-MiniLM-L6-v2
```

If the local model is not present, the code uses a deterministic offline hashing semantic backend. To require the transformer model and fail if it is missing, pass:

```bash
--semantic-backend sentence-transformer
```

## Folder Structure


```text
project/
  config.py
  rank.py
  precompute_embeddings.py
  src/
  demo/
  evaluation/
  sample_output/
  docs/
  data/
  artifacts/
  models/
```

Place the official candidates.jsonl file from the Redrob Hackathon bundle into the data/ directory before running the project.

The large dataset (data/candidates.jsonl) and precomputed artifact (artifacts/candidate_features.jsonl) are intentionally excluded from the repository because of GitHub size limits. Place the official dataset in data/ and regenerate artifacts by running precompute_embeddings.py.

The `data/` folder contains the extracted hackathon bundle files, including `candidates.jsonl`, `job_description.docx`, `candidate_schema.json`, `validate_submission.py`, and the submission templates.

## Run the Ranker

Precompute reusable features and semantic scores:

```bash
python precompute_embeddings.py --candidates ./data/candidates.jsonl --jd ./data/job_description.docx --artifacts ./artifacts --model ./models/all-MiniLM-L6-v2
```

Raw `.npy` embedding arrays are not required by `rank.py`. To export them for analysis, add `--save-embeddings`.

Produce the final CSV:

```bash
python rank.py --candidates ./data/candidates.jsonl --jd ./data/job_description.docx --out ./submission.csv --artifacts ./artifacts --top-k 100
```

Validate format:

```bash
python data/validate_submission.py submission.csv
```

## Streamlit Demo

```bash
streamlit run demo/streamlit_app.py
```

The demo accepts a job description and a small candidate JSON/JSONL sample, ranks the sample, displays the results, and allows CSV download.

## Methodology

The system combines:

- offline semantic similarity over JD and candidate text
- career/title relevance for ranking, retrieval, recommendation, NLP, and production ML
- trusted skill scoring using proficiency, duration, endorsements, and assessment scores
- experience fit for the JD's 5-9 year target
- product-company and non-service-career signals
- location and relocation fit
- behavioral availability signals such as open-to-work, last activity, response rate, GitHub activity, notice period, and interview completion
- explicit penalties for honeypots and JD disqualifiers

All final weights are in `config.py`.

## Reasoning

Reasoning is deterministic and grounded only in candidate fields. It references actual years of experience, title, matched skills, career evidence, location, recruiter response rate, notice period, and concerns when present.

## Tests

Run a quick sample smoke test:

```bash
python evaluation/local_test.py
```

Run the full candidate ranking and validator check:

```bash
python evaluation/local_test.py --full
```

## Reproducibility

The intended Stage 3 command is:

```bash
python rank.py --candidates ./data/candidates.jsonl --jd ./data/job_description.docx --out ./submission.csv --artifacts ./artifacts --top-k 100
```

If `artifacts/candidate_features.jsonl` exists, `rank.py` loads it directly. Otherwise it streams candidates and computes deterministic offline features and hashing semantic scores on CPU.
