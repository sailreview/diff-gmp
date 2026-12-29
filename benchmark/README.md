# Barrel vault benchmark

Run from the repository root. The four implementations use the same vault, loads and numerical stopping criteria. The comparison covers the vault portion of §A.11. The main examples run without the graph libraries.

## First run

The reference environment used Python 3.9, PyTorch 2.3.1, DGL 2.3.0 and PyG 2.6.0 on macOS arm64. The benchmark needs a DGL wheel compatible with the platform and PyTorch version.

```sh
python -m pip install -r requirements-benchmark.txt
python verify.py --backends
python -m benchmark.run --out results
```

The default run compares FDM and iFDM at refinement 4 and batch size 1. Each run needs a new output directory. Inspect `summary.csv` for median timings and memory, `trials.jsonl` for individual trials and `environment.json` for the machine and software versions.

## Choosing a comparison

For the largest vault configuration discussed in Figure 22, run

```sh
python -m benchmark.run --methods FDM TNA --sizes 32 --batches 128 --out vault32
```

For the full set of refinements and batches with FDM and iFDM, run

```sh
python -m benchmark.run --sizes 4 8 16 32 --batches 1 2 4 8 16 32 64 128 --out sweep
```

Use `python -m benchmark.check_numbers` to compare the tolerance study with Table 19 and count the model parameters reached by the force-density readout in Table 21.

## Reading the results

Each vault has nine bays across its span and n bays along its length. Design j uses the pressure multiplier 1 + 0.12 sin(1.3j), starting with j = 0. Reference construction and batch preparation precede timing.

The benchmark uses one CPU thread and records process CPU duty and host CPU utilisation per trial. It checks equilibrium and compares gradients with CSR before three timed trials. Forward time includes assembly, operator preparation, the solve and the sum of the mean squared free elevations over designs. The reported total is the median of the three paired forward and backward times. Throughput divides the batch size by that time in seconds.

CG uses a relative tolerance of 1e-7 and at most 5,000 iterations per solve. The iterative methods allow 100 outer load updates and run without a cap. FDM, iFDM and iTNA use implicit differentiation. TNA differentiates through the CG iterations.

A separate process measures resident memory before the solve and peak resident memory through the forward and backward passes. The peak includes the interpreter and loaded libraries. Pass `--timing-only` to skip memory measurement.
