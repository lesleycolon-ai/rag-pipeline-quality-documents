# RAG Pipeline for Quality Documents

Ask questions about a PDF: PyMuPDF and LlamaIndex, vector plus BM25 keyword search, a cross-encoder reranker, and a language model for the answer. I built this as an extern in the Pfizer externship through Extern.

All results below come from a **made-up sample document** (a fictional company with invented values), created by `make_sample.py`. The test set is small (6 questions, 3 pages), so treat the scores as a demonstration, not a benchmark.

"Complete" means the retrieved text or answer contained the expected values. It's a keyword check and doesn't catch extra or invented text.

## Embedding models (64-token chunks, top 2)

| Model | Complete | Missed |
|---|---|---|
| MiniLM | 5/6 | Which visual and package checks does the MicroDose Kit pass? |
| BGE-small | 5/6 | What is the gamma irradiation range for the MixPath Manifold? |
| E5-small | 5/6 | What is the gamma irradiation range for the MixPath Manifold? |

## Similarity threshold (E5-small, top 8)

| Threshold | Complete | Avg. chunks |
|---|---|---|
| 0.0 | 6/6 | 8.0 |
| 0.75 | 6/6 | 8.0 |
| 0.78 | 6/6 | 7.3 |
| 0.8 | 6/6 | 5.5 |
| 0.82 | 4/6 | 2.8 |
| 0.85 | 3/6 | 1.0 |

## Retrieval setups

| Setup | Complete | Avg. chunks |
|---|---|---|
| A: top 5 | 6/6 | 5.0 |
| B: top 8 + threshold 0.781 | 6/6 | 7.3 |
| C: B + rerank to top 3 | 6/6 | 3.0 |
| Hybrid top 8 + rerank to top 3 | 6/6 | 3.0 |

## Answer models (256-token chunks, BGE-small, top 3)

| Model | Complete (of 6) | Avg. seconds |
|---|---|---|
| TinyLlama-1.1B | 4 | 9.2 |
| Phi-2 | 5 | 40.2 |
| Mistral-7B | 6 | 41.8 |
| Gemini (gemini-3.5-flash-lite) | 6 | 3.4 |

Reading the [full answers](results/model_answers.csv): Mistral-7B answered directly. Phi-2 often started right, then kept writing made-up follow-up questions and answers, some of them wrong. TinyLlama drifted off topic on the autoclave question and listed unrelated tests for the visual and package question.

The three open-source models ran together on a CPU-only machine. Gemini is a hosted API and was run from Google Colab, so don't compare its time directly with the others. In a separate Colab GPU run, Phi-2 scored 3 of 6 instead of 5, with two answers cut short, so results can change with the environment.

`compare_models.py` includes Gemini when `GEMINI_API_KEY` is set.

## Original runs

I first built this on a document I can't share. From those runs: E5-small did best in the embedding comparison (4 of 5, against 3 for BGE-small and 2 for MiniLM). Gemini and Mistral-7B got single facts right, but both mixed up two products in summaries because a chunk lost the product name.

## Run it

```bash
pip install -r requirements.txt
python make_sample.py
python experiments.py
python compare_models.py
```

No API keys are stored in this repo. Set `GEMINI_API_KEY` in your environment (or Colab Secrets) to include Gemini.
