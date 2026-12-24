
import torch
import ultralytics.utils.metrics as M
import ultralytics.utils.loss as LOSS
_ORIG = M.bbox_iou
STATE = {"calls": 0, "ratio": None}

def _cwh(b, xywh):
    p = b.chunk(4, -1)
    if xywh:
        return p[0], p[1], p[2], p[3]
    return (p[0] + p[2]) / 2, (p[1] + p[3]) / 2, p[2] - p[0], p[3] - p[1]

def inner_iou(box1, box2, xywh=False, ratio=0.75, eps=1e-7):
    x1, y1, w1, h1 = _cwh(box1, xywh)
    x2, y2, w2, h2 = _cwh(box2, xywh)
    l1, r1, t1, d1 = x1 - w1 * ratio / 2, x1 + w1 * ratio / 2, y1 - h1 * ratio / 2, y1 + h1 * ratio / 2
    l2, r2, t2, d2 = x2 - w2 * ratio / 2, x2 + w2 * ratio / 2, y2 - h2 * ratio / 2, y2 + h2 * ratio / 2
    inter = (torch.min(r1, r2) - torch.max(l1, l2)).clamp(0) * (torch.min(d1, d2) - torch.max(t1, t2)).clamp(0)
    union = w1 * h1 * ratio ** 2 + w2 * h2 * ratio ** 2 - inter + eps
    return inter / union

def uninstall():
    LOSS.bbox_iou = _ORIG
    STATE["calls"] = 0
    STATE["ratio"] = None

def install(ratio):
    STATE["calls"] = 0
    STATE["ratio"] = ratio
    def patched(box1, box2, *args, **kw):
        if not kw.get("CIoU", False):
            return _ORIG(box1, box2, *args, **kw)
        STATE["calls"] += 1
        xywh = kw.get("xywh", args[0] if args else True)
        eps = kw.get("eps", 1e-7)
        ciou = _ORIG(box1, box2, xywh=xywh, CIoU=True, eps=eps)
        iou = _ORIG(box1, box2, xywh=xywh, eps=eps)
        return ciou - iou + inner_iou(box1, box2, xywh=xywh, ratio=ratio, eps=eps)
    LOSS.bbox_iou = patched

def selftest():
    g = torch.tensor([[0., 0., 10., 10.]]); p = torch.tensor([[2., 2., 12., 12.]])
    v = float(inner_iou(p, g, xywh=False, ratio=0.75))
    assert abs(v - 0.36778) < 1e-3, v
    torch.manual_seed(0)
    xy = torch.rand(500, 2) * 50; wh = torch.rand(500, 2) * 30 + 2
    b1 = torch.cat([xy, xy + wh], 1)
    xy2 = xy + torch.randn(500, 2) * 4; wh2 = wh * (1 + 0.3 * torch.randn(500, 2)).clamp(0.3, 3)
    b2 = torch.cat([xy2, xy2 + wh2], 1)
    assert torch.allclose(inner_iou(b1, b2, xywh=False, ratio=1.0), _ORIG(b1, b2, xywh=False), atol=1e-5)
    install(1.0)
    assert torch.allclose(LOSS.bbox_iou(b1, b2, xywh=False, CIoU=True), _ORIG(b1, b2, xywh=False, CIoU=True), atol=1e-5)
    install(0.75)
    r = LOSS.bbox_iou(b1, b2, xywh=False, CIoU=True)
    assert float(r.max()) <= 1 + 1e-5
    assert torch.allclose(LOSS.bbox_iou(b1, b1, xywh=False, CIoU=True), torch.ones(500, 1), atol=1e-4)
    pr = b2.clone().requires_grad_(True)
    (1 - LOSS.bbox_iou(pr, b1, xywh=False, CIoU=True)).mean().backward()
    assert torch.isfinite(pr.grad).all() and float(pr.grad.abs().sum()) > 0
    uninstall()
    print("SELFTEST PASS")
