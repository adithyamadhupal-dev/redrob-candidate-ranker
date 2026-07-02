# Presentation Notes

## Problem
Rank the top 100 candidates for a Senior AI Engineer founding-team role from a 100,000-candidate pool.

## Solution
A simple hybrid ranker combining local semantic similarity with structured scoring and explicit trap penalties.

## Pipeline
DOCX JD parsing -> candidate JSONL streaming -> text/features -> offline semantic score -> weighted score -> deterministic ranking -> grounded reasoning -> CSV validation.

## Feature Engineering
Career evidence, trusted AI skills, production language, experience band, product-company exposure, location, availability, recruiter response, GitHub activity, interview completion, and profile quality.

## Advantages
Fast on CPU, offline, reproducible, explainable, and aligned with the hidden evaluation emphasis on top-10/top-50 quality and honeypot avoidance.

## Limitations
No supervised labels are available, so weights are heuristic. The local hashing backend is weaker than MiniLM but keeps the project runnable without network.

## Future Work
Tune weights with labeled recruiter feedback, add calibrated learning-to-rank, improve company classification, and run online A/B tests.

