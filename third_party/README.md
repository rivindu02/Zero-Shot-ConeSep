# Upstream checkout

The current environment cannot resolve github.com from the terminal. Complete
upstream clones therefore are **not present**. Browser snapshots under
`docs/upstream_snapshots/` support the source audit, not model execution.

On Colab or another network-enabled host run:

```bash
python scripts/fetch_upstream.py --name ConeSep
python scripts/fetch_upstream.py --name ZS-CIR
python scripts/fetch_upstream.py --name LAVIS
```

ConeSep uses an observed commit pin; other repositories resolve once and write
their exact commits to `results/upstream_lock.json`. Preserve this lock in your
experiment archive and pass `--commit SHA` for every subsequent checkout.
