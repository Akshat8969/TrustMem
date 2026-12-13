# TrustMem

A memory assistant that shows its sources and declines when it cannot find an answer.

## Run
Activate the virtual environment, set up `.env`, then:

    python app.py                                   # web UI at http://127.0.0.1:8000
    python chat.py --file demo\facts.txt --reset    # terminal chat
    python -m pytest tests                          # tests
    python evaluate_v3.py --users 20 --qa-per-user 10 --lam 1   # benchmark

## Main files
| File | Purpose |
|---|---|
| app.py, chat.py | Web and terminal interfaces |
| trustmem_v3.py, improved_pipeline.py | Retrieve, re-rank, answer, trust gate |
| retriever.py, llm_utils.py, logger.py | Memory store, model calls, audit log |
| trustmem.py, main.py, provenance*.py | Earlier leave-one-out provenance version |
| evaluate*.py, trust_metrics.py, matched_coverage.py | Benchmarks and metrics |

## Limitations
The trust gate often declines questions that could be answered.
See results/v3 for the measured numbers.
