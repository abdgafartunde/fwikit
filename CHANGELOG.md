# Changelog

## 0.2.0

- Train mixed-family OpenFWI predictors and run the acquisition-aware models through the same inference command used for compact checkpoints. The prediction record identifies the architecture and observation window.
- Compare learned initialization and waveform refinement on held-out OpenFWI models. The software companion and reproduction supplement document the methods and rebuild the reported tables from case scores.

- Adopt FWIKit in the repository and installation metadata. Existing scripts continue to import the `seismic_inversion_ml` Python module.

## 0.1.0

Version 0.1.0 was released as Seismic Inversion ML.

- Reconstruct two-dimensional acoustic velocity models with a finite-difference solver, a discrete adjoint and multiscale full-waveform inversion. The CPU tutorial generates its own recordings and compares single-band and multiscale reconstructions. [CPU tutorial](examples/README.md)
- Train a convolutional velocity predictor on a fixed OpenFWI sample split, apply its saved normalization to new gathers and use its prediction to initialize waveform inversion. [Training and refinement](scripts/README.md)
- The OpenFWI forward solver uses calibrated source and receiver positions. It reproduced the full recordings within the 0.1% waveform error threshold on 44 flat and six curved models. On four held-out curved models, hybrid refinement reduced the late waveform error while increasing the velocity error at depth. [Benchmarks](docs/BENCHMARKS.md)
