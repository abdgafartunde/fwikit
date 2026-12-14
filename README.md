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

## Methods and benchmarks

The software companion derives the forward and adjoint equations and compares direct prediction with two ways of combining neural correction and FWI. On 32 held-out curved models at the same solver budget, FWI initialized by the wider predictor reduced mean velocity error by 7.70% compared with compact-network initialization. The evaluation uses synthetic OpenFWI data.

- [Software companion (PDF)](https://github.com/abdgafartunde/fwikit/releases/download/v0.2.0/fwikit-software-companion.pdf) · [LaTeX source and figures](docs/companion/) · [reproduction supplement (ZIP)](docs/companion/fwikit-evidence.zip)
- [Benchmark results](docs/BENCHMARKS.md), [numerical methods](docs/METHODS.md), and [OpenFWI data and attribution](docs/DATA.md)

## License and citation

Cite the version you used and give the commit if you worked from a development checkout.

Abd'gafar Tunde Tiamiyu (2026). *FWIKit* (v0.2.0). Zenodo. [DOI 10.5281/zenodo.25182105](https://doi.org/10.5281/zenodo.25182105)

The first release was archived as *Seismic Inversion ML* (v0.1.0). [Earlier release DOI](https://doi.org/10.5281/zenodo.24755914)

The toolkit is available under the MIT license. Cite OpenFWI as well when using its data. [Project page](https://abdgafartunde.github.io/research/seismic-inversion-ml/) · [License](LICENSE) · [Software citation metadata](CITATION.cff) · [Data citation](docs/DATA.md)
