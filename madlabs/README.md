# Mad Labs production branch: v0.27.1 + 7 correctness patches

Branch `madlabs/v0.27.1-prod` = upstream `v0.27.1` plus the seven vendored
patches we run in production for Qwen3.8-27B serving (RadixArk NVFP4,
MTP-3, fp8 KV). One commit per patch, in `madlabs/patches/series` order.

`madlabs/patches/` carries the canonical .diff files (generated against the
released wheel — the deploy installer applies THESE to a pip-installed
wheel rather than building from source) plus the two CPU-only acceptance
suites the installer runs post-patch.

Rationale, defect history and validation for every patch:
run-server repo, `deploy/README.md`.
