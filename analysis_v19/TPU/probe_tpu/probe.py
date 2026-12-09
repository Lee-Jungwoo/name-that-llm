import os, glob, time, subprocess, sys
print("== TPU PROBE START ==", time.strftime("%H:%M:%S"), flush=True)
print("TPU_ACCELERATOR_TYPE", os.environ.get("TPU_ACCELERATOR_TYPE"), "| accel devs", sorted(glob.glob("/dev/accel*")), "| vfio", sorted(glob.glob("/dev/vfio/*")), flush=True)
try:
    import torch, torch_xla, torch_xla.core.xla_model as xm
    print("torch", torch.__version__, "torch_xla", torch_xla.__version__, flush=True)
    try:
        import torch_xla.runtime as xr; print("xla global device count", xr.global_runtime_device_count(), flush=True)
    except Exception as e: print("xr count err", str(e)[:200], flush=True)
    d = xm.xla_device(); x = torch.randn(256, 256, device=d); print("matmul ok", float((x @ x).abs().mean().cpu()), flush=True)
except Exception as e:
    print("torch_xla err", str(e)[:300], flush=True)
try:
    import jax; print("jax", jax.__version__, "devices", len(jax.devices()), jax.devices()[:2], flush=True)
except Exception as e:
    print("jax err", str(e)[:200], flush=True)
print("== TPU PROBE DONE ==", flush=True)
