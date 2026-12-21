"""Authorship attribution by text length: the layers of the experiment.

Each layer imports only from the layers above it in this list (enforced by
``tests/test_architecture.py``); ``cli`` parses the command line of each
command and calls ``runs``.

1. ``paths``, ``seed``, ``logs``: folder locations, the random seed, the log format.
2. ``corpus``: the book list, downloads and ``corpus_manifest.json``.
3. ``preprocessing``: text normalization and chunks of L words.
4. ``extractors``: feature extractors (StyloMetrix) behind one interface.
5. ``cache``: feature vectors keyed by chunk text and extractor version.
6. ``selection``: feature groups or codes chosen after the cache.
7. ``splits``: the saved within_book and cross_book train/test assignments.
8. ``fusion``: late fusion of block models, with swappable strategies.
9. ``models``: every classifier, in one registry.
10. ``evaluation``: scores and predictions on a saved split.
11. ``interpretation``, ``stats``: feature-group importance; tests on saved predictions.
12. ``plotting``: the figures.
13. ``config``, ``run_record``, ``tracking``: validated configs, what produced
    each output, and the MLflow index of those records.
14. ``runs``: one module per command, from the config to the files in ``results/``.
15. ``cli``: the ``authorship`` command; the scripts in the project folder call it.
"""
