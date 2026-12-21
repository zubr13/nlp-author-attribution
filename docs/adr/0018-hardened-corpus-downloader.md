# 0018. A hardened corpus downloader

- **Status:** Accepted (2025-04)
- **Source:** NOTES.md §6; `authorship/corpus/download.py`
- **Quality attributes:** security, reliability

## Context
The corpus is fetched from Project Gutenberg and Ukrainian Wikisource. All
network input is untrusted, and the Wikisource walk follows page lists
returned by the API.

## Decision
HTTPS only; hosts allow-listed (`www.gutenberg.org`, `uk.wikisource.org`);
20 MB response cap; 30 s timeout; UTF-8 decoding with `errors="replace"`.
Downloads are idempotent (present files are skipped), and the manifest
(ADR 0004) records what was fetched.

## Alternatives considered
- Plain `requests.get` on any URL from the book list or the API.

## Consequences
- A new source host needs an explicit change to the allow-list.

## Measured effect
Covered by ruff's bandit rules (clean). No incident to measure; this is a
preventive control.
