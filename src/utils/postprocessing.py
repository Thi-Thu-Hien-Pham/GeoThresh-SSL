import numpy as np
import torch
from scipy import ndimage


def keep_largest_connected_component_3d(pred: torch.Tensor) -> torch.Tensor:
    """
    Retain the largest 3D connected component per foreground class (26-connectivity).
    """
    pred_np = pred.detach().cpu().numpy()
    out_np = np.zeros_like(pred_np)
    struct = np.ones((3, 3, 3), dtype=np.int32)
    for b in range(pred_np.shape[0]):
        vol = pred_np[b, 0]
        max_cls = int(vol.max())
        for c in range(1, max_cls + 1):
            mask = vol == c
            if not np.any(mask):
                continue
            labeled, num_features = ndimage.label(mask, structure=struct)
            if num_features <= 1:
                out_np[b, 0][mask] = c
            else:
                counts = np.bincount(labeled.ravel())
                counts[0] = 0
                largest_id = int(np.argmax(counts))
                out_np[b, 0][labeled == largest_id] = c
    return torch.from_numpy(out_np).to(device=pred.device, dtype=pred.dtype)
