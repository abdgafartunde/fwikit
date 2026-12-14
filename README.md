# FWIKit

FWIKit is a Python toolkit for reconstructing two-dimensional subsurface velocity from acoustic wave recordings. It compares three approaches on the same observations. Classical full-waveform inversion updates a velocity model to fit the recorded waves. A neural network predicts velocity directly from the recordings. The hybrid uses that prediction as the starting model for full-waveform inversion. The original release was archived as Seismic Inversion ML.

## Run a reconstruction on a CPU

With Python 3.11 or newer, run the following commands on macOS or Linux. The example generates its own synthetic recordings and needs only the example dependencies.

```sh
git clone https://github.com/abdgafartunde/fwikit.git
cd fwikit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
python examples/classical_fwi.py --config configs/classical_independent.json --output results/first-run
```

Open `results/first-run/comparison.png` to compare the known velocity model with two reconstructions. The example simulates noisy observations on a finer grid, with receivers near the top and bottom of the model. Fitting progressively higher frequencies reduced the mean absolute velocity error from 172.91 to 20.11 m/s in the reference run. Use a new output directory for each run. [Example guide](examples/README.md)

![Two-dimensional velocity maps compare the known layered model and a localized fast anomaly with the initial estimate, a single-band reconstruction and a multiscale reconstruction. The lower panels show velocity errors, a seismic trace and convergence.](figures/classical-reconstruction.png)

## Train a network or refine its prediction

The learned workflow trains a velocity predictor on the fixed OpenFWI split and applies it to a held-out gather. The hybrid workflow takes that prediction and the same gather as inputs to acoustic inversion. [Training, prediction and hybrid refinement](scripts/README.md)

## What the benchmarks show

- **Forward modelling.** The solver reproduced 1,000-sample OpenFWI recordings on 44 flat-layer and six curved-layer models. The largest relative waveform error was 0.00506%, within the 0.1% verification threshold.
- **Learned inversion.** When only the first 700 samples were available at inference, training on that same window reduced mean absolute velocity error from 77.90 to 74.13 m/s across 64 held-out flat-layer models and three training seeds.
- **Hybrid inversion.** On four held-out curved-layer models, refining the neural predictions reduced relative late-waveform error from 75.15% to 37.95%, while mean absolute velocity error in the deepest third increased from 360.11 to 399.41 m/s. A closer fit to the recordings can still give a poorer estimate at depth.

The benchmarks use synthetic geology with known velocities, which makes it possible to evaluate waveform fit and subsurface recovery separately. [Benchmark results](docs/BENCHMARKS.md) · [Methods](docs/METHODS.md) · [Data and attribution](docs/DATA.md)

The software companion explains the wave solver and its adjoint, compares the two hybrid orders, and evaluates learned initialization on held-out OpenFWI models. [Companion paper (PDF)](docs/companion/fwikit-software-companion.pdf) · [Reproduction supplement (ZIP)](docs/companion/fwikit-evidence.zip)

## License and citation

For the current repository, cite FWIKit and give the version or commit you used. The first archived release has the following citation.

Abd'gafar Tunde Tiamiyu (2026). *Seismic Inversion ML* (v0.1.0). Zenodo. [DOI 10.5281/zenodo.24755914](https://doi.org/10.5281/zenodo.24755914)

The toolkit is available under the MIT license. Cite OpenFWI as well when using its data. [Project page](https://abdgafartunde.github.io/research/seismic-inversion-ml/) · [License](LICENSE) · [Software citation metadata](CITATION.cff) · [Data citation](docs/DATA.md)
