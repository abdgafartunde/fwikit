# FWIKit documentation

- **Run the tutorial.** Generate synthetic seismic recordings, recover a velocity model on a CPU and inspect the reconstruction alongside the known subsurface. [Examples](../examples/README.md)
- **Run learned or hybrid inversion.** Train the network on a fixed split, predict velocity from a single gather and pass that map to the acoustic solver for refinement. [Training, inference and refinement](../scripts/README.md)
- **Understand the methods.** Explore the acoustic forward model, the gradient used by classical full-waveform inversion, the learned predictor and how the hybrid refines a network prediction. [Methods](METHODS.md)
- **Interpret the results.** Compare waveform fit with velocity error, including errors at depth when a network trained on flat layers is applied to curved geology. [Benchmarks](BENCHMARKS.md)
- **Work with OpenFWI.** Identify the source data and the attribution for experiments that use the benchmark. [Data and attribution](DATA.md)
- **Read the software companion.** Follow the formulation, reconstruction comparisons and assessment on 64 held-out models. [Manuscript (PDF)](https://github.com/abdgafartunde/fwikit/releases/download/v0.2.0/fwikit-software-companion.pdf) · [Reproduction supplement (ZIP)](companion/fwikit-evidence.zip)
