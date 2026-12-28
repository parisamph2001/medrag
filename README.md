# medrag: medical question answering that knows when not to answer

A retrieval-augmented generation (RAG) system for consumer health questions, built on
NIH content (MedQuAD), with two things most RAG demos skip:

1. **Evaluation on real questions with human judgments.** Retrievers are benchmarked on the
   103 consumer health questions of TREC 2017 LiveQA-Med, against 1,935 NIH answers that
   were manually judged for them.
2. **Calibrated abstention.** The system answers only when its retrieval confidence clears a
   threshold chosen so that answered questions meet a target precision (Clopper-Pearson
   lower bound). Otherwise it says it does not know and points to a clinician.

Every answer comes with numbered citations and a grounding check that flags sentences not
supported by the retrieved passages.

## Results

### LiveQA-Med (78 answerable questions, 1,935 judged answers)

Relevant = judged "Incomplete" or "Excellent". "original" is the question as the patient wrote
it; "paraphrase" is the NIST rewrite.

| Retriever | Query | Hit@1 | Hit@5 | Hit@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| **BM25** | original | **0.54** | **0.82** | 0.90 | **0.66** | 0.54 |
| BM25 | paraphrase | 0.49 | 0.82 | **0.92** | 0.63 | **0.56** |
| Hybrid (BM25 + LSA, RRF) | original | 0.42 | 0.77 | 0.83 | 0.56 | 0.51 |
| TF-IDF (1-2 grams) | original | 0.23 | 0.73 | 0.83 | 0.42 | 0.39 |
| LSA (256 dims) | original | 0.31 | 0.64 | 0.81 | 0.46 | 0.42 |

BM25 wins. Part of this may be pool bias: only answers returned by the original systems were
judged, so retrievers that behave like them are favoured, and unjudged answers count as wrong. A dense retriever (`medrag[dense]`) is
included but was not benchmarked here.

### Abstention (BM25, all 103 questions, 200 random 50/50 calibration/test splits)

| | Value |
|---|---|
| Top-1 precision when answering everything | 0.41 |
| Precision when answering the 25% / 50% most confident | 0.58 / 0.56 |
| AUROC of the confidence score for "top-1 is correct" | 0.69 |
| Target precision with the calibrated threshold | 0.50 |
| Achieved precision on held-out questions | 0.47 ± 0.11 |
| Coverage on held-out questions | 26% ± 28% |
| Splits where the threshold refused every question | 82 / 200 |

**What this shows.** Confidence is informative but weak, and with ~51 calibration questions the
threshold is unstable: it misses the target on average and often refuses everything. Reliable
selective answering in medicine needs a larger labelled calibration set, which is the main
limitation of this project and the first thing to improve.

### MedQuAD known-item retrieval (sanity check)

A MedQuAD question must retrieve its own answer among 16,407 answers (31,899 chunks), with
the questions themselves not indexed. 2,000 random questions.

| Retriever | Hit@1 | Hit@10 | MRR | ms / query |
|---|---|---|---|---|
| BM25 | 0.25 | 0.78 | 0.42 | 0.7 |
| TF-IDF | 0.27 | 0.77 | 0.43 | 18 |
| Hybrid | 0.14 | 0.45 | 0.24 | 23 |
| LSA | 0.06 | 0.24 | 0.12 | 20 |

Hit@1 is low, probably because many MedQuAD answers about the same condition are very similar.

### Error analysis example

"can I take ibuprofen with my blood pressure pills" retrieves a birth-control-pill article with
high confidence, because "pill" and "blood pressure" match lexically. This is the kind of
confident mistake that motivates dense retrieval and a stronger confidence model.

## How it works

```
question -> retriever (BM25 | TF-IDF | LSA | dense | hybrid RRF)
         -> confidence (top-1 BM25 score per query term)
         -> below threshold? -> abstain, refer to a clinician
         -> generator (extractive | Ollama | OpenAI), cited passages [1]..[n]
         -> grounding check (share of sentences supported by the sources)
```

| Module | Role |
|---|---|
| `data.py` | MedQuAD and LiveQA loaders, judged pool, qrels |
| `chunking.py` | overlapping word windows |
| `retrievers.py` | BM25 (sparse, from scratch), TF-IDF, LSA, dense, hybrid |
| `metrics.py` | Hit@k, Recall@k, MRR, nDCG@k |
| `abstain.py` | Clopper-Pearson threshold calibration, risk-coverage |
| `generate.py` | prompt with citations, extractive / Ollama / OpenAI backends, grounding |
| `pipeline.py` | end-to-end ask(), save and load |
| `api.py` | FastAPI `POST /ask` |

## Quick start

```bash
pip install -e ".[api,dev]"
./scripts/download_data.sh     # MedQuAD + LiveQA from GitHub
medrag eval-liveqa             # benchmark retrievers, writes reports/
medrag eval-medquad -n 2000
medrag build                   # index + calibrate the threshold
medrag ask "What are the treatments for Noonan syndrome?"
medrag ask "..." --backend ollama   # local LLM, e.g. `ollama pull mistral`
uvicorn medrag.api:app         # POST /ask {"question": "..."}
```

Docker (not yet tested): `docker build -t medrag . && docker run -p 8000:8000 medrag`.
CI runs ruff and pytest on every push.

## Limitations

- The LLM backends (Ollama, OpenAI) are implemented but their answer quality was not
  evaluated; reported numbers are for retrieval and abstention.
- 103 judged questions is small; confidence intervals are wide.
- The served index uses the judged pool so that the calibrated threshold is valid for it; a
  broader index (`medrag build --corpus medquad`) answers more topics but is not calibrated.
- This is a research prototype, not a medical device. It must not be used for clinical advice.

## Data and licences

- MedQuAD: Ben Abacha and Demner-Fushman, *A question-entailment approach to question
  answering*, BMC Bioinformatics 2019. CC BY 4.0. https://github.com/abachaa/MedQuAD
- TREC 2017 LiveQA medical test set: https://github.com/abachaa/LiveQA_MedicalTask_TREC2017

Data are downloaded by the script and not stored in this repository.
