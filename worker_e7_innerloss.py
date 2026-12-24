import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys, json, time, pathlib
sys.path.insert(0, "/kaggle/working")
import innerloss
from ultralytics import YOLO
jobs = json.loads(sys.argv[1]); root = pathlib.Path(sys.argv[2]); gpu = int(sys.argv[3])
STRONG = dict(mixup=0.2, degrees=10, translate=0.2, flipud=0.1, hsv_h=0.02, hsv_s=0.8, hsv_v=0.5)
for j in jobs:
    weights, imgsz, seed, batch, loss = j["weights"], j["imgsz"], j["seed"], j["batch"], j["loss"]
    base = weights.replace(".pt", "")
    name = f"{base}_{imgsz}_sgdstrong_b{batch}_{loss}_seed{seed}"; d = root / name
    if (d / "test_metrics.json").exists():
        print("skip", name); continue
    t0 = time.time()
    if loss == "ciou":
        innerloss.uninstall()
    else:
        innerloss.install(float(loss.replace("inner", "")))
    m = YOLO(weights)
    def guard(tr, loss=loss, name=name):
        calls = innerloss.STATE["calls"]
        print(f"INNERCHECK {name} loss={loss} calls={calls} epoch={tr.epoch}", flush=True)
        if loss == "ciou":
            assert calls == 0, "baseline run is unexpectedly patched"
        else:
            assert calls > 0, "inner loss was NOT used"
    m.add_callback("on_train_epoch_end", guard)
    m.train(data="/tmp/acre.yaml", epochs=80, imgsz=imgsz, batch=batch, seed=seed, patience=100, workers=2,
            plots=False, device=gpu, project=str(root), name=name, exist_ok=True, verbose=False,
            optimizer="SGD", lr0=0.01, **STRONG)
    best = YOLO(str(d / "weights" / "best.pt"))
    rt = best.val(data="/tmp/acre.yaml", split="test", imgsz=imgsz, batch=batch, device=gpu, plots=False, verbose=False)
    rv = best.val(data="/tmp/acre.yaml", split="val", imgsz=imgsz, batch=batch, device=gpu, plots=False, verbose=False)
    res = {"name": name, "model": weights, "imgsz": imgsz, "seed": seed, "batch": batch, "loss": loss,
           "val_mAP50": round(float(rv.box.map50), 4), "val_mAP50-95": round(float(rv.box.map), 4),
           "mAP50": round(float(rt.box.map50), 4), "mAP50-95": round(float(rt.box.map), 4),
           "P": round(float(rt.box.mp), 4), "R": round(float(rt.box.mr), 4),
           "minutes": round((time.time() - t0) / 60, 1), "platform": "kaggle"}
    json.dump(res, open(d / "test_metrics.json", "w"), indent=1); print(res, flush=True)
