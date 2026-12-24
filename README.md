# RS-Mamba

**Code coming soon.**

Regime-selective state-space modeling for multivariate time-series anomaly detection.

[Data benchmark: TAB](https://github.com/decisionintelligence/TAB)

RS-Mamba reconstructs multivariate time series with a bidirectional regime encoder and a sparse subset selector. Time-aligned context tokens condition selected Delta, B, and C operations within one shared Mamba scan. The encoder uses the full input window to construct the context tokens.
