"""
Check the real data artifacts: ids join, histories only use known papers, fields are present.
Run directly (needs the data folder); the fast tests live in tests/.
"""

import os

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.environ.get("RPR_DATA_DIR", os.path.join(REPO_ROOT, "data", "training_data"))

corpus = pq.read_table(os.path.join(BASE, "cleaned_corpus.parquet"),
                       columns=["paperId", "abstract", "s2FieldsOfStudy"]).combine_chunks()
hist = pq.read_table(os.path.join(BASE, "histories.parquet"),
                     columns=["positive_id", "history_ids", "positive_primary_field"]).combine_chunks()
ids = corpus["paperId"].combine_chunks()
paper_ids = np.load(os.path.join(BASE, "paper_ids.npy"), allow_pickle=True).astype(str)

assert pc.count_distinct(ids).as_py() == len(ids), "duplicate paperIds in the corpus"
assert set(ids.to_pylist()) == set(paper_ids), "corpus and paper_ids.npy hold different papers"
assert corpus["abstract"].null_count == 0, "papers without an abstract"
assert corpus["s2FieldsOfStudy"].null_count == 0, "papers without fields of study"
assert pc.all(pc.is_in(hist["positive_id"], ids)).as_py(), "targets missing from the corpus"
assert pc.all(pc.is_in(hist["history_ids"].combine_chunks().flatten(), ids)).as_py(), \
    "history papers missing from the corpus"
print(f"PASS: {len(ids):,} papers, {len(hist):,} examples, every id joins")

nulls = hist["positive_primary_field"].null_count
if nulls == len(hist):
    print("NOTE: positive_primary_field is 100% null in this file. It was built before the parser fix; "
          "the next build_histories.py run fills it. Nothing reads the column.")
