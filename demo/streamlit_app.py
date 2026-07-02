"""Small Streamlit demo for ranking uploaded Redrob candidate samples."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loader import write_submission  # noqa: E402
from src.ranker import rank_from_candidates  # noqa: E402


st.set_page_config(page_title="Redrob Candidate Ranker", layout="wide")
st.title("Redrob Candidate Ranker")

jd_file = st.file_uploader("Job description (.docx or .txt)", type=["docx", "txt"])
candidate_file = st.file_uploader("Candidates (.jsonl or .json array)", type=["jsonl", "json"])
top_k = st.slider("Candidates to rank", min_value=5, max_value=100, value=20, step=5)

if st.button("Rank Candidates", type="primary", disabled=not jd_file or not candidate_file):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        jd_path = tmp_dir / jd_file.name
        candidates_path = tmp_dir / candidate_file.name
        output_path = tmp_dir / "submission.csv"
        jd_path.write_bytes(jd_file.getvalue())

        raw = candidate_file.getvalue()
        if candidate_file.name.endswith(".json"):
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, list):
                with candidates_path.with_suffix(".jsonl").open("w", encoding="utf-8", newline="\n") as f:
                    for row in data:
                        f.write(json.dumps(row, ensure_ascii=True) + "\n")
                candidates_path = candidates_path.with_suffix(".jsonl")
            else:
                candidates_path.write_bytes(raw)
        else:
            candidates_path.write_bytes(raw)

        with st.spinner("Ranking candidate sample on CPU..."):
            rows = rank_from_candidates(
                candidate_path=candidates_path,
                jd_path=jd_path,
                artifacts_dir=None,
                top_k=top_k,
                semantic_backend="hashing",
            )
            write_submission(output_path, rows)

        st.dataframe(rows, use_container_width=True)
        st.download_button(
            "Download CSV",
            output_path.read_bytes(),
            file_name="submission.csv",
            mime="text/csv",
        )

