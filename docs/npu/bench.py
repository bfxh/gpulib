"""Ternary (trit) GEMV/GEMM benchmark on OpenVINO devices.

Model: y = x @ W^T,  x:(M,K) f16,  W:(N,K) trits {-1,0,+1} stored as f16.
Shapes mirror gpulib's evidence chain: N=K=4096, M=1 (decode) / M=64 (prefill).
"""
import sys, time, statistics, json
import numpy as np
import openvino as ov


def build(N, K, M, seed=0):
    rng = np.random.default_rng(seed)
    tri = rng.integers(-1, 2, size=(N, K)).astype(np.int8)  # {-1,0,+1}
    W = tri.astype(np.float16)
    x = rng.standard_normal((M, K)).astype(np.float16)
    p = ov.opset13.parameter([M, K], ov.Type.f16, name="x")
    c = ov.opset13.constant(W)
    mm = ov.opset13.matmul(p, c, False, True)  # (M,K) @ (K,N) -> (M,N)
    return ov.Model([mm], [p], "trit"), x, tri


def run(dev, model, x, reps=50, cfg=None):
    core = ov.Core()
    if dev not in core.available_devices:
        return {"dev": dev, "status": "unavailable"}
    cfg = cfg or {}
    try:
        t0 = time.perf_counter()
        cm = core.compile_model(model, dev, cfg)
        t_compile = time.perf_counter() - t0
        inf = cm.create_infer_request()
        for _ in range(3):
            inf.infer({0: x})
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            inf.infer({0: x})
            ts.append(time.perf_counter() - t)
        return {
            "dev": dev,
            "status": "ok",
            "compile_s": round(t_compile, 2),
            "median_ms": round(statistics.median(ts) * 1e3, 4),
            "min_ms": round(min(ts) * 1e3, 4),
            "max_ms": round(max(ts) * 1e3, 4),
        }
    except Exception as e:
        return {"dev": dev, "status": "fail", "err": f"{type(e).__name__}: {str(e)[:300]}"}


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    Ms = [int(v) for v in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "64"])]
    devs = sys.argv[4].split(",") if len(sys.argv) > 4 else ["NPU", "CPU", "GPU.0", "GPU.1"]

    print(f"# shape N={N} K={K} MAC={N*K:,}  batch={Ms}", flush=True)
    for M in Ms:
        model, x, tri = build(N, K, M)
        nz = float((tri != 0).mean())
        print(f"\n## batch M={M}  (nonzero trits: {nz:.3f})", flush=True)
        results = []
        for dev in devs:
            cfg = {"NPU_TURBO": True} if dev == "NPU" else None
            r = run(dev, model, x, cfg=cfg)
            results.append(r)
            if r["status"] == "ok":
                macs = N * K * M
                gmac_s = macs / (r["median_ms"] / 1e3) / 1e9
                print(
                    f"{dev:6s} compile={r['compile_s']:7.2f}s  median={r['median_ms']:8.4f} ms"
                    f"  min={r['min_ms']:8.4f} ms  {gmac_s:8.2f} GMAC/s",
                    flush=True,
                )
            else:
                print(f"{dev:6s} {r['status']}: {r.get('err','')}", flush=True)
        print("JSON " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
