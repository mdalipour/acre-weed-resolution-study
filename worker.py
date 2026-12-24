
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys, json, time, pathlib
from ultralytics import YOLO
jobs = json.loads(sys.argv[1]); root = pathlib.Path(sys.argv[2]); gpu = int(sys.argv[3])
STRONG = dict(degrees=10, translate=0.2, flipud=0.1, hsv_h=0.02, hsv_s=0.8, hsv_v=0.5)
RECIPES = {
    "A_nomosaic":     dict(mosaic=0.0, mixup=0.0),
    "B_mosaic":       dict(mosaic=1.0, mixup=0.0),
    "C_mosaic_mixup": dict(mosaic=1.0, mixup=0.2),
    "S_strong":       dict(mosaic=1.0, mixup=0.2, **STRONG),
}
for j in jobs:
    recipe, seed = j["recipe"], j["seed"]
    name = f"s_640_{recipe}_seed{seed}"; d = root / name
    if (d / "test_metrics.json").exists():
        print("skip", name); continue
    t0 = time.time()
    m = YOLO("yolov8s.pt")
    def check(tr, name=name):
        a = tr.args
        print(f"AUGCHECK {name}: mosaic={a.mosaic} mixup={a.mixup} degrees={a.degrees} batch={tr.batch_size}", flush=True)
        assert tr.batch_size == 8, "batch size mismatch"
    m.add_callback("on_pretrain_routine_end", check)
    m.train(data="/tmp/acre.yaml", epochs=80, imgsz=640, batch=8, seed=seed, patience=100, workers=2, plots=False,
            device=gpu, project=str(root), name=name, exist_ok=True, verbose=False,
            optimizer="SGD", lr0=0.01, **RECIPES[recipe])
    best = YOLO(str(d / "weights" / "best.pt"))
    rt = best.val(data="/tmp/acre.yaml", split="test", imgsz=640, batch=8, device=gpu, plots=False, verbose=False)
    rv = best.val(data="/tmp/acre.yaml", split="val", imgsz=640, batch=8, device=gpu, plots=False, verbose=False)
    res = {"name": name, "model": "yolov8s.pt", "imgsz": 640, "seed": seed, "recipe": recipe,
           "val_mAP50": round(float(rv.box.map50), 4), "val_mAP50-95": round(float(rv.box.map), 4),
           "mAP50": round(float(rt.box.map50), 4), "mAP50-95": round(float(rt.box.map), 4),
           "P": round(float(rt.box.mp), 4), "R": round(float(rt.box.mr), 4),
           "minutes": round((time.time() - t0) / 60, 1), "platform": "kaggle"}
    json.dump(res, open(d / "test_metrics.json", "w"), indent=1); print(res, flush=True)
