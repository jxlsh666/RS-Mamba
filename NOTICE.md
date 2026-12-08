# Attribution and license notices

## Original RS-Mamba code

The authors have not selected a project-wide license for their original contributions. Publishing this repository does not place all its files under MIT or Apache-2.0. Third-party terms below remain applicable to their components.

## Mamba

`rsmamba/selective_scan.py` follows the Mamba-1 block layout, initialization, and scan interface, with RS-Mamba's gated context projections and a reference scan.

- Upstream: https://github.com/state-spaces/mamba
- Related module: `mamba_ssm/modules/mamba_simple.py`
- Upstream copyright: Copyright (c) 2023, Tri Dao, Albert Gu.
- Upstream license: Apache License 2.0, preserved at `third_party/licenses/Apache-2.0.txt`.
- The optional fused scan kernel is imported from `mamba-ssm` and is not redistributed here.

## VUS

`rsmamba/metrics.py` adapts VUS range-aware routines, retaining the submitted threshold-sampling and tolerance-averaging algorithm and removing unused experiment utilities.

- Upstream: https://github.com/TheDatumOrg/VUS
- Related module: `vus/utils/metrics.py`
- Authors/maintainers: The DATUM Lab and VUS contributors.
- VUS declares Apache-2.0 in its `setup.py` and PyPI metadata. Its repository did not expose a standalone license file when inspected for this release. The Apache 2.0 text is included at `third_party/licenses/Apache-2.0.txt`.

Please cite: John Paparrizos et al., *Volume under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection*, PVLDB, 2022, https://doi.org/10.14778/3551793.3551830.

## TAB and datasets

Benchmark data versions are based on https://github.com/decisionintelligence/TAB. This repository includes only small fixed-split metadata files from the submitted artifact, not TAB code, raw datasets, or other baseline repositories. Data users must follow the original dataset terms.

Please cite: Xiangfei Qiu et al., *TAB: Unified Benchmarking of Time Series Anomaly Detection Methods*, PVLDB, 2025, https://doi.org/10.14778/3746405.3746407.
