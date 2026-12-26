#!/usr/bin/env python3
"""Reads logs/*.log and writes report/figures/*.pdf, report/results.tex and report/summary.md.
Every number is the median of the repetitions in the logs; nothing is typed in by hand.
Usage: python3 scripts/analyze.py [logdir] [reportdir]"""
import glob, math, os, sys
from collections import defaultdict
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
logdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "logs")
repdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "report")
figdir = os.path.join(repdir, "figures")
os.makedirs(figdir, exist_ok=True)

rows = []
for f in sorted(glob.glob(os.path.join(logdir, "*.log"))):
    for line in open(f, encoding="utf-8-sig"):
        if "FAILED" in line:
            sys.exit(f"Failed run in {f}: {line.strip()}")
        d = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if "exp" in d and ("time" in d or "kB" in d):
            for k, v in d.items():
                if k not in ("exp", "version"):
                    d[k] = float(v) if k in ("time",) else int(v)
            rows.append(d)

def med(exp, *keys):
    """{key values: median time} of one experiment (plain value if keys is empty)"""
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == exp: g[tuple(r[k] for k in keys)].append(r["time"])
    out = {(k[0] if len(k) == 1 else k): median(v) for k, v in g.items()}
    return out if keys else (out.get(()) if out else None)
def cells(exp):
    return next((r["N"] * r["M"] for r in rows if r["exp"] == exp), None)

# --- consistency: the same problem must give the same answer in every version ---
ans = defaultdict(set)
for r in rows:
    if "best" in r:
        ans[(r["exp"].startswith("d3"), r["id"], r["N"], r["M"])].add((r["best"], r["i"], r["j"], r["checksum"]))
for k, v in ans.items():
    print(("OK      " if len(v) == 1 else "MISMATCH"), "d3" if k[0] else "std", "ID=%d N=%d M=%d" % k[1:], *v)
if not ans:
    sys.exit("No alignment measurements found. Existing results preserved.")
if any(len(v) > 1 for v in ans.values()):
    sys.exit("Inconsistent results. Existing report preserved.")
sizes = {(r["id"],r["N"],r["M"]) for r in rows if "best" in r and r["exp"] != "mpi_weak"}
if len(sizes) > 1:
    sys.exit("Separate logs by ID and problem size before comparing times.")
if any(r.get("time",1) <= 0 for r in rows):
    sys.exit("Nonpositive timing. Increase the problem size or timer precision.")

macros, figs = {}, []
def fig(name, title, xlabel, ylabel, logx=2, logy=None):
    f, ax = plt.subplots(figsize=(4.6, 3.1), constrained_layout=True)
    ax.set_title(title, fontsize=10); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if logx: ax.set_xscale("log", base=logx)
    if logy: ax.set_yscale("log", base=logy)
    ax.grid(alpha=.3); figs.append(name)
    return f, ax
def save(f, ax, name):
    ax.legend(fontsize=8, frameon=False); f.savefig(os.path.join(figdir, name + ".pdf")); plt.close(f)
def ticks(ax, xs):
    ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.minorticks_off()

summary = []                                    # (version, setting, time, cells, baseline time)
seq = med("seq")
if seq:
    macros["tc"] = "%.4g" % (seq / cells("seq") * 1e9)
    summary.append(("Sequential", "--", seq, cells("seq"), seq))

# (1) OpenMP speedup
diag, tiled = med("omp_diag", "threads"), med("omp_tiled", "threads")
if seq and diag and tiled:
    f, ax = fig("omp_speedup", "OpenMP speedup over sequential", "threads", "speedup")
    xs = sorted(diag); ax.plot(xs, xs, "k:", label="ideal")
    ax.plot(xs, [seq / diag[x] for x in xs], "o-", label="anti-diagonal")
    ax.plot(sorted(tiled), [seq / tiled[x] for x in sorted(tiled)], "s-", label="tiled")
    ticks(ax, xs); save(f, ax, "omp_speedup")
    for nm, d in (("OpenMP anti-diagonal", diag), ("OpenMP tiled", tiled)):
        b = min(d, key=d.get); summary.append((nm, ("%d thread%s" % (b, "" if b == 1 else "s")), d[b], cells("omp_diag"), seq))
ts = med("omp_tilesize", "T")
if ts:
    f, ax = fig("omp_tilesize", "OpenMP tile size", "T", "time (s)")
    ax.plot(sorted(ts), [ts[t] for t in sorted(ts)], "o-", label="tiled, %d threads" % next(r["threads"] for r in rows if r["exp"] == "omp_tilesize")); ticks(ax, sorted(ts)); save(f, ax, "omp_tilesize")
    macros["bestT"] = str(min(ts, key=ts.get))

# (2) ping-pong; least squares on RELATIVE errors, otherwise only the MB messages would count
pp = med("pingpong", "n"); alpha = beta = None
if pp:
    ns = sorted(pp); w = [1 / pp[n] ** 2 for n in ns]
    S, Sx, Sxx = sum(w), sum(a * n for a, n in zip(w, ns)), sum(a * n * n for a, n in zip(w, ns))
    Sy, Sxy = sum(a * pp[n] for a, n in zip(w, ns)), sum(a * n * pp[n] for a, n in zip(w, ns))
    beta = (S * Sxy - Sx * Sy) / (S * Sxx - Sx * Sx); alpha = (Sy - beta * Sx) / S
    macros["alphaus"], macros["betans"] = "%.3g" % (alpha * 1e6), "%.3g" % (beta * 1e9)
    macros["bwGB"] = "%.3g" % (1e-9 / beta)
    f, ax = fig("pingpong", "Ping-pong", "message size n (bytes)", "T(n) (s)", logy=10)
    ax.plot(ns, [pp[n] for n in ns], "o", ms=4, label="measured")
    ax.plot(ns, [alpha + beta * n for n in ns], "-", label="fit: %.2f us + n / %.1f GB/s" % (alpha * 1e6, 1e-9 / beta))
    save(f, ax, "pingpong")

# (3) model:  T(Bh) = (N/Bh + P-1) * (Bh*(M/P)*tc + alpha + 4*beta*(Bh+1))
bh = med("mpi_bh", "Bh")
if bh and seq and pp:
    r0 = next(r for r in rows if r["exp"] == "mpi_bh"); N, M, P = r0["N"], r0["M"], r0["P"]
    tc = seq / cells("seq")
    comm = P > 1
    model = lambda b: (N / b + P - 1) * (b * M / P * tc + (alpha + 4 * beta * (b + 1) if comm else 0))
    xs = sorted(bh)
    if comm:
        opt = math.sqrt(N * (alpha + 4 * beta) / ((P - 1) * (M / P * tc + 4 * beta)))
        macros["Bhopt"], macros["TBhopt"] = "%.0f" % opt, "%.3g" % model(opt)
    macros["Bhbest"], macros["PBh"] = str(min(bh, key=bh.get)), str(P)
    f, ax = fig("model", "MPI block height, P = %d" % P, "block height Bh", "time (s)")
    ax.plot(xs, [bh[x] for x in xs], "o", label="measured")
    ax.plot(xs, [model(x) for x in xs], "-", label="predicted")
    if comm: ax.axvline(opt, color="gray", ls=":", label="predicted optimum %.0f" % opt)
    ticks(ax, xs); ax.tick_params(axis="x", labelsize=7); save(f, ax, "model")
    print("Bh  measured  predicted"); [print("%5d %.4f %.4f" % (x, bh[x], model(x))) for x in xs]

# (4) MPI scaling; the baseline is the sequential program, efficiency uses P = 1 for weak scaling
st, wk = med("mpi_strong", "P"), med("mpi_weak", "P")
if st and seq:
    xs = sorted(st)
    f, ax = fig("mpi_strong", "MPI strong scaling", "ranks P", "speedup")
    ax.plot(xs, xs, "k:", label="ideal"); ax.plot(xs, [seq / st[x] for x in xs], "o-", label="speedup over sequential")
    ticks(ax, xs); save(f, ax, "mpi_strong")
    b = min(st, key=st.get); summary.append(("MPI pipeline", "%d ranks" % b, st[b], cells("mpi_strong"), seq))
if wk and 1 in wk:
    xs = sorted(wk)
    f, ax = fig("mpi_weak", "MPI weak scaling", "ranks P", "efficiency T(1)/T(P)")
    ax.plot(xs, [1] * len(xs), "k:", label="ideal"); ax.plot(xs, [wk[1] / wk[x] for x in xs], "o-", label="measured")
    ax.set_ylim(0, 1.15); ticks(ax, xs); save(f, ax, "mpi_weak")
tab = []
if st and wk and seq and 1 in wk:
    for x in sorted(st):
        tab.append("%d & %.3f & %.2f & %.2f & %.3f & %.2f \\\\" % (x, st[x], seq / st[x], seq / st[x] / x, wk[x], wk[1] / wk[x]))

# (5) CUDA
nv, ti, op = med("cuda_naive"), med("cuda_tiled", "T"), med("cuda_opt", "T", "K")
gb = med("seq_gpuhost") or seq
if ti and op:
    C = cells("cuda_tiled")
    f, ax = fig("cuda", "CUDA throughput", "tile height T", "GCUPS")
    xs = sorted(ti)
    if nv: ax.axhline(C / nv / 1e9, color="k", ls=":", label="naive")
    ax.plot(xs, [C / ti[x] / 1e9 for x in xs], "o-", label="tiled")
    for K in sorted({k for _, k in op}):
        q = sorted(t for t, k in op if k == K); ax.plot(q, [C / op[(t, K)] / 1e9 for t in q], "s-", ms=4, label="optimized, W = %dT" % K)
    ticks(ax, xs); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.set_ylim(0, None)
    f.savefig(os.path.join(figdir, "cuda.pdf")); plt.close(f)
if nv: summary.append(("CUDA naive", "--", nv, cells("cuda_naive"), gb))
if ti: b = min(ti, key=ti.get); summary.append(("CUDA tiled", "$T=%d$" % b, ti[b], cells("cuda_tiled"), gb))
if op: b = min(op, key=op.get); summary.append(("CUDA optimized", "$T=%d, K=%d$" % b, op[b], cells("cuda_opt"), gb))

# D3 (speedup over its own sequential version)
ds = med("d3_seq")
dg = med("d3_seq_gpuhost") or ds                # CUDA speedups use the CPU of the GPU machine
if ds:
    summary.append(("D3 sequential", "--", ds, cells("d3_seq"), ds))
    for e, nm, k in (("d3_omp_wave", "D3 OpenMP wave", "threads"), ("d3_omp_tiled", "D3 OpenMP tiled", "threads"),
                     ("d3_cuda_wave", "D3 CUDA wave", None), ("d3_cuda_tiled", "D3 CUDA tiled", "T")):
        d = med(e, k) if k else med(e)
        if not d: continue
        base = dg if "cuda" in e else ds
        if k: b = min(d, key=d.get); summary.append((nm, (("%d thread%s" % (b, "" if b == 1 else "s"))) if k == "threads" else "$T=%d$" % b, d[b], cells(e), base))
        else: summary.append((nm, "--", d, cells(e), base))

mem = {r["version"]: r["kB"] for r in rows if r["exp"] == "memory"}
names = ["tc", "alphaus", "betans", "bwGB", "Bhopt", "TBhopt", "Bhbest", "PBh", "bestT"]
with open(os.path.join(repdir, "results.tex"), "w") as f:
    f.write("% generated by scripts/analyze.py - do not edit\n")
    for n in names: f.write("\\newcommand{\\res%s}{%s}\n" % (n, macros.get(n, "\\TODO{run}")))
    f.write("\\newcommand{\\ressummary}{%\n" + "\n".join("%s & %s & %.5f & %.2f & %.1f \\\\" % (a, b, t, c / t / 1e9, s / t) for a, b, t, c, s in summary) + "}\n")
    f.write("\\newcommand{\\resscaling}{%\n" + "\n".join(tab) + "}\n")
    labels = [("seq", "Sequential"), ("omp_diag", "OpenMP anti-diagonal, 12 threads"), ("omp_tiled", "OpenMP tiled, 12 threads"),
              ("mpi_sw_largest_rank_of_8", "MPI, largest of 8 ranks"), ("mpi_sw_all_8_ranks", "MPI, sum of 8 ranks"),
              ("cuda_opt_host", "CUDA optimized, host process"), ("cuda_opt_device", "CUDA optimized, device allocations")]
    f.write("\\newcommand{\\resmemtable}{%\n" + "\n".join("%s & %.1f \\\\" % (t, mem[k] / 1024) for k, t in labels if k in mem) + "}\n")
    f.write("\\newcommand{\\resmemory}{%s}\n" % (", ".join("%s %.1f MiB" % (k.replace("_", "\\_"), v / 1024) for k, v in mem.items()) or "\\TODO{run}"))
with open(os.path.join(repdir, "summary.md"), "w") as f:
    f.write("| Version | Setting | Time (s) | GCUPS | Speedup |\n|---|---|---|---|---|\n")
    for a, b, t, c, s in summary: f.write("| %s | %s | %.5f | %.2f | %.1f |\n" % (a, b.replace("$", ""), t, c / t / 1e9, s / t))
print(open(os.path.join(repdir, "summary.md")).read()); print("constants:", macros); print("figures:", figs)
