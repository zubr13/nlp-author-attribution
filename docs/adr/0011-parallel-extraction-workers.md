# 0011. Parallel extraction workers and automatic device choice

- **Status:** Accepted (2026-10-30)
- **Source:** NOTES.md §19; `authorship/cache.py`
- **Quality attributes:** performance efficiency, reliability (resumability)

## Context
Re-extracting normalized texts took about 25 minutes per language. Profiling
20 Ukrainian 1,000-word chunks: 14.4 s total, of which the spaCy parse took
13.2 s (the transformer 8.9 s) and StyloMetrix metrics 1.9 s.

## Decision
A run first collects the chunks of every length, then extracts the missing
ones in batches across `--workers` processes (default 2) on `--device`
(default `auto`: CUDA or Apple MPS when available). The store is saved about
once a minute, so an interrupted run resumes.

## Alternatives considered
- Batching with `nlp.pipe`: no gain on CPU, slower on GPU (12.8 s vs. 10.4 s).

## Consequences
- Each worker loads its own model (about 3 GB on CPU).
- Vectors are identical on CPU and GPU (max difference 0.0), so the cache is
  shared across devices.

## Measured effect
160 Ukrainian 1,000-word chunks: 123.8 s (1 CPU process) → 85.0 s (2 CPU
processes, 1.5×) → 61.0 s (2 GPU processes, 2.0×).
