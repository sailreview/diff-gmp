"""Compare four backends on the same batch of barrel vaults."""

import argparse
import csv
import json
import platform
import sys
import time
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import psutil
import torch
from threadpoolctl import threadpool_limits

from structural.numerics.validation import validate
from structural.solve import CODES, solve
from structural.vault import family, fixture


def prepare(n, b):
    G = fixture(n)
    return G, family(G, b)


def peak():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    scale = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def trial(G, d, method, backend, memory=False):
    q = d["q"].clone().requires_grad_()
    if memory:
        rss = psutil.Process().memory_info().rss / 2**20
        prior = peak()
    psutil.cpu_percent()  # Sample host activity over the same interval.
    cpu = time.process_time()
    start = time.perf_counter()
    fields, stats = solve(
        G, d["seed"], q, d["p"], method, backend, w=d["intensity"], reference=d["x"]
    )
    loss = fields[0][~G.fixed, :, 2].square().mean(0).sum()
    middle = time.perf_counter()
    if memory:
        forward = peak()
    loss.backward()
    end = time.perf_counter()
    if memory:
        return dict(
            peak_growth_mib=peak() - rss,
            baseline_rss_mib=rss,
            prior_peak_mib=prior,
            forward_peak_mib=forward,
            forward_backward_peak_mib=peak(),
            memory_iterations=stats["iterations"],
        )
    return (
        dict(
            setup_ms=stats["setup_ms"],
            forward_ms=1000 * (middle - start),
            backward_ms=1000 * (end - middle),
            total_ms=1000 * (end - start),
            cpu_duty=(time.process_time() - cpu) / (end - start),
            host_cpu_percent=psutil.cpu_percent(),
            iterations=stats["iterations"],
            outer=stats["outer"],
        ),
        tuple(x.detach() for x in fields),
        q.grad,
    )


def profile(args):
    n, b, m, k = args
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        return trial(*prepare(n, b), m, k, True)


def measure(n, b, m):
    G, d = prepare(n, b)
    # One untimed solve and gradient check per backend before rotating trial order.
    checks = {}
    for k in CODES:
        t, fields, grad = trial(G, d, m, k)
        if k == "CSR":
            ref = grad
        checks[k] = validate(G, d, *fields, m)
        error = float((grad - ref).norm() / ref.norm().clamp_min(1e-15))
        if not checks[k]["converged"] or not error <= 1e-6:
            raise ValueError((k, checks[k], error))
        checks[k].update(gradient_error=error, iterations=t["iterations"])
    timings = {k: [] for k in CODES}
    names = list(CODES)
    for i in range(3):
        for k in names[i:] + names[:i]:
            t = trial(G, d, m, k)[0]
            if t["iterations"] != checks[k]["iterations"]:
                raise ValueError("Iteration mismatch")
            timings[k].append(t)
    for k, records in timings.items():
        row = dict(
            refinement=n,
            batch=b,
            method=m,
            backend=k,
            members=len(G.edges),
            **checks[k],
        )
        row.update({key: median(t[key] for t in records) for key in records[0]})
        row["designs_per_second"] = 1000 * b / row["total_ms"]
        yield row, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4])
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["FDM", "iFDM", "TNA", "iTNA"],
        default=["FDM", "iFDM"],
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    # Import optional libraries before taking any measurements.
    import dgl
    import torch_geometric

    environment = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        processor=platform.processor(),
        ram=psutil.virtual_memory().total,
        threads=1,
        arguments=vars(args),
        packages={
            "torch": version("torch"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "dgl": dgl.__version__,
            "torch-geometric": torch_geometric.__version__,
        },
    )
    (args.out / "environment.json").write_text(
        json.dumps(environment, default=str, indent=2)
    )
    with threadpool_limits(1), (args.out / "trials.jsonl").open("w") as log, (
        args.out / "summary.csv"
    ).open("w", newline="") as table:
        writer = None
        for b in args.batches:
            for n in args.sizes:
                for method in args.methods:
                    for row, trials in measure(n, b, method):
                        if not args.timing_only:
                            context = get_context(
                                "fork"
                                if sys.platform in ("darwin", "linux")
                                else "spawn"
                            )
                            with context.Pool(1) as pool:
                                memory = pool.apply(
                                    profile, ((n, b, method, row["backend"]),)
                                )
                            if memory["memory_iterations"] != row["iterations"]:
                                raise ValueError("Memory pass mismatch")
                            row.update(memory)
                        if writer is None:
                            writer = csv.DictWriter(table, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        table.flush()
                        print(
                            json.dumps(dict(**row, trials=trials)), file=log, flush=True
                        )
                        print(
                            n,
                            b,
                            method,
                            row["backend"],
                            round(row["total_ms"], 3),
                            "ms",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
