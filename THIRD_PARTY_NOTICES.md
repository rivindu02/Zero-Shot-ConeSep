# Attribution and license audit

- ConeSep: Li et al., 2026, [official repository](https://github.com/iLearn-Lab/CVPR26-ConeSep).
  GitHub advertises Apache-2.0; fetching the complete LICENSE locally is pending
  because terminal DNS/network access failed. Preserve its LICENSE on checkout.
- The browser-retrieved `docs/upstream_snapshots/*.txt` files are audit material,
  not a complete checkout. `ConeSep.py.txt` retains Salesforce's BSD-3-Clause
  header. Other root files have no individual header in the inspected contents.
- [Salesforce LAVIS](https://github.com/salesforce/LAVIS) provides BLIP-2 and
  Q-Former code, with BSD-3-Clause notices. A PyPI LAVIS installation must not
  shadow ConeSep's customized local `lavis` package.
- [ZS-CIR](https://github.com/Code-kunkun/ZS-CIR): Liu et al., BMVC 2023,
  consulted for dataset loaders only. No TransAgg code or weights are imported.
  No repository-wide license was visible in the listing; no code is vendored.
- [Previous project](https://github.com/rivindu02/Zero-shot-CIR-EN3160-project)
  consulted for context only; its target-validation checkpoint selection must
  not be copied into this project's strict zero-shot protocol.
- LAION images, annotations, BLIP-2 weights, FashionIQ and CIRR require separate
  upstream terms verification. Public download links do not establish a license.

Do not publish this repository as entirely Apache/BSD licensed without reviewing
all upstream notices and choosing a license for original work.
