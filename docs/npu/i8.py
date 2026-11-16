"""NPU: does ternary buy anything vs plain INT8 / FP16?

Variants:
  tern : W values in {-1,0,+1}   (BitNet-style weights)
  rand : W uniform in [-128,127] (ordinary INT8 weights, same storage class)
Each also run with NPU_COMPILER_DYNAMIC_QUANTIZATION on/off.
If tern == rand on NPU, the hardware cannot exploit ternary structure.
"""
import sys, time, statistics, json
import numpy as np
import openvino as ov


def build(W, x):
    M, K = x.shape
    N = W.shape[0]
    p = ov.opset13.parameter([M, K], ov.Type.f16, name="x")
    c = ov.opset13.constant(W.astype(np.float16))
    mm = ov.opset13.matmul(p, c, False, True)
    return ov.Model([mm], [p], "m")


def measure(dev, W, x, cfg, reps=40):
    core = ov.Core()
    model = build(W, x)
    try:
        t0 = time.perf_counter()
        cm = core.compile_model(model, dev, cfg)
        tc = time.perf_counter() - t0
        inf = cm.create_infer_request()
        for _ in range(3):
            inf.infer({0: x})
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            inf.infer({0: x})
            ts.append(time.perf_counter() - t)
        med = statistics.median(ts) * 1e3
        N, K = W.shape
        M = x.shape[0]
        return dict(ok=True, compile=round(tc, 2), med=round(med, 4),
                    gmac=round(N * K * M / (med / 1e3) / 1e9, 1))
    except Exception as e:
        return dict(ok=False, err=f"{type(e).__name__}: {str(e)[:200]}")


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    batches = [int(v) for v in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "64", "256"])]
    devs = sys.argv[4].split(",") if len(sys.argv) > 4 else ["NPU"]

    rng = np.random.default_rng(0)
    tern = rng.integers(-1, 2, size=(N, K)).astype(np.int8)
    rand = rng.integers(-128, 128, size=(N, K)).astype(np.int8)

    variants = {
        "tern": tern,
        "rand": rand,
    }

    for M in batches:
        x = rng.standard_normal((M, K)).astype(np.float16)
        print(f"\n## N={N} K={K} batch={M}", flush=True)
        for name, W in variants.items():
            for dev in devs:
                for q in (False, True):
                    cfg = {"NPU_TURBO": True} if dev == "NPU" else {}
                    if q:
                        cfg = dict(cfg, NPU_COMPILER_DYNAMIC_QUANTIZATION=True)
                    r = measure(dev, W, x, cfg)
                    tag = f"{dev}/{name}/{'dq' if q else 'f16'}"
                    if r["ok"]:
                        print(f"{tag:22s} compile={r['compile']:6.2f}s med={r['med']:9.4f} ms  {r['gmac']:8.1f} GMAC/s", flush=True)
                    else:
                        print(f"{tag:22s} FAIL {r['err'][:160]}", flush=True)


if __name__ == "__main__":
    main()
