import os, random, tempfile
from dataclasses import asdict, is_dataclass
import numpy as np
import torch

def capture_rng():
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])

def atomic_save(payload, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def save_checkpoint(path, model, optimizer=None, scheduler=None, step=0, extra=None):
    payload = {"model": model.state_dict(), "step": step, "rng": capture_rng(),
               "optimizer": optimizer.state_dict() if optimizer else None,
               "scheduler": scheduler.state_dict() if scheduler else None,
               "extra": extra or {}}
    if is_dataclass(getattr(model, 'cfg', None)):
        payload['model_config'] = asdict(model.cfg)
    payload['checkpoint_version'] = 2
    atomic_save(payload, path)

def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if 'model_config' not in ckpt and getattr(getattr(model, 'cfg', None), 'encoder_position', 'none') != 'none':
        raise ValueError('legacy checkpoint has no encoder positions; load with encoder_position=none')
    if 'model_config' in ckpt and is_dataclass(getattr(model, 'cfg', None)):
        if ckpt['model_config'] != asdict(model.cfg):
            raise ValueError('checkpoint model_config does not match the requested model')
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    restore_rng(ckpt["rng"])
    return ckpt
