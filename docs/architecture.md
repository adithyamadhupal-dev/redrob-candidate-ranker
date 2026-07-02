# Architecture

The ranker is a compact hybrid system built for the Redrob CPU-only, no-network constraint.

1. Parse the fixed job description from DOCX.
2. Stream candidate JSONL records.
3. Build candidate text from headline, summary, title, career descriptions, and skills.
4. Compute offline semantic similarity with either a local SentenceTransformer model or deterministic hashing embeddings.
5. Extract structured features for skills, career relevance, experience, product-company history, location, behavior, and tie signals.
6. Apply explicit penalties for JD disqualifiers and dataset traps.
7. Sort deterministically and write the required CSV.

The implementation favors explainable scoring over black-box complexity. Each score component is available in the feature artifact and each final reasoning sentence is generated only from profile facts.

