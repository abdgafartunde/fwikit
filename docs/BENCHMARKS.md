# Benchmark results

Each inversion can be checked in two ways. Velocity mean absolute error (MAE) measures the average cellwise difference from the known synthetic subsurface, in m/s. Waveform error measures the norm of the difference between predicted and observed traces divided by the norm of the observations over the same recording window. A velocity model can fit the observations closely while still being inaccurate at depth.

## Controlled CPU example

The tutorial generates observations on a refined grid, adds 1% relative noise, and inverts on a coarser grid using receivers near the top and bottom of the model. Starting from a uniform 2,000 m/s model, velocity MAE was 172.91 m/s. Using the highest frequency band alone reduced it to 35.03 m/s. Progressing through 6, 11 and 18 Hz reduced it to 20.11 m/s under the same total forward-evaluation allowance. The second receiver line gives this example better depth coverage than a surface-only survey. [Run the CPU example](../examples/README.md)

## Learned initialization on held-out models

The software companion compares both orders of learned correction and FWI, then evaluates direct initialization separately on 32 flat and 32 curved OpenFWI models. On curved models, FWI initialized by the wider predictor reduced mean MAE by 7.70% relative to compact-network initialization (paired 95% interval 0.52%–14.28%) and by 7.20% relative to the wider prediction alone (5.53%–8.95%). The flat-layer comparison and all measures are in the [software companion](https://github.com/abdgafartunde/fwikit/releases/download/v0.2.0/fwikit-software-companion.pdf). Recompute the tables from the saved case scores in the [reproduction supplement](companion/fwikit-evidence.zip).

## Flat layers

On 64 unseen FlatVel-A models, two sets of predictors received exactly the first 700 samples. Both used the same 2,000 training and 250 validation examples and three training seeds. Matching the training input window to the available observations reduced mean MAE from 77.90 to 74.13 m/s. Over the bottom 23 grid rows the error fell from 125.44 to 114.20 m/s. The change improved the seed-averaged result on 38 of the 64 models.

For a separate comparison on four flat models, constraining classical inversion to one unknown per depth reduced mean MAE from 255.53 to 152.74 m/s under the practical stopping policy. All four cases improved. One accounted for about 85% of the total reduction, so the mean is sensitive to the particular models in this comparison. [Benchmark evidence](../benchmarks/README.md)

## Transfer to curved layers

Four held-out CurveVel-A models supplied an independent geology for the flat-trained networks. All methods received the first 700 samples. Each refinement had an allowance of 12 forward/adjoint evaluations at each of 8, 12 and 18 Hz. The classical method started from a training-mean model adjusted using near-surface observations. The hybrid started from the corresponding learned prediction.

| Method | Velocity MAE (m/s) | Deep MAE (m/s) | Late waveform error |
| --- | ---: | ---: | ---: |
| Classical full-waveform inversion | 478.87 | 631.96 | 48.67% |
| Learned prediction | 241.05 | 360.11 | 75.15% |
| Hybrid refinement | 240.28 | 399.41 | 37.95% |

Deep MAE covers depths 470–690 m. Late waveform error uses samples 400 through 699 inclusive. Learned and hybrid results are means over four models and three training seeds. The four models are the independent geological examples. Refinement improved velocity MAE in six of the twelve seed–model comparisons. It nearly halved mean late waveform error while increasing deep velocity error by about 39 m/s.

The forward solver was independently checked using the recorded traces at the true velocities. All 44 flat and six curved examples met the 0.1% relative waveform error criterion for the full 1,000-sample recording. The largest discrepancy was 0.00506%. The inversion comparisons above concern subsets of synthetic acoustic models. Performance on field recordings remains unmeasured. [Benchmark evidence](../benchmarks/README.md) · [OpenFWI data and splits](DATA.md)

The figure below shows a separate pair of synthetic curved and faulted models. Each row compares the known velocity with classical inversion, the neural prediction and hybrid refinement. The neural prediction tends to retain horizontal layering in both examples.

![Velocity maps for a synthetic curved model and a faulted model, displayed alongside their classical, learned and hybrid reconstructions.](../figures/synthetic-transfer.png)
