"""GPU vs CPU: same result? how much faster? Run from the STHD repo root."""
import sys, time
import numpy as np, torch
from benchmark_model import simulate, model
dev = "cuda" if torch.cuda.is_available() else "cpu-torch"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
tdev = "cuda" if dev == "cuda" else torch.device("cpu")
for side in [int(s) for s in sys.argv[1:]] or [150, 300]:
    sthd, truth = simulate(side, depth=5.0, seed=1)
    const = model.prepare_constants(sthd)
    X, Y, Z = const[:3]
    out = {}
    for name, d in (("cpu", "cpu"), ("gpu", tdev)):
        for rep in range(2):  # first rep warms up jit / cuda
            w = model.prepare_training_weights(X, Y, Z)
            t = time.time()
            model.train(50, 1, 0.1, const, w, verbose=False, device=d)
            if dev == "cuda": torch.cuda.synchronize()
            out[name] = (w[2].copy(), time.time() - t)
    (Pc, tc), (Pg, tg) = out["cpu"], out["gpu"]
    agree = (Pc.argmax(1) == Pg.argmax(1)).mean()
    print(f"spots={X} cpu={tc:.2f}s gpu={tg:.2f}s speedup=x{tc/tg:.1f} "
          f"max|dP|={np.abs(Pc-Pg).max():.2e} argmax agreement={agree:.4f} "
          f"acc cpu={ (Pc.argmax(1)==truth).mean():.3f} gpu={(Pg.argmax(1)==truth).mean():.3f}")
    assert agree > 0.995
