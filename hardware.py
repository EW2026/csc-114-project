"""
hardware.py -- detect this machine's CPU/RAM/GPU once and derive the settings the
training pipeline should use, so a fresh clone tunes itself instead of shipping one
person's hardcoded numbers.

What it decides:
  * dataloader_workers  -- DataLoader subprocesses (one per E-core on a hybrid CPU)
  * worker_affinity     -- the logical CPUs to pin those workers to (the E-cores), or
                           None on a non-hybrid CPU (every core is equal -> don't pin)
  * pin_memory          -- only when there's a usable CUDA GPU to copy into
  * persistent_workers  -- only meaningful when workers > 0
  * batch_size          -- scaled by VRAM (CPU gets a smaller batch)
  * plot_affinity       -- a spare core for the live-plot process that NO worker uses:
                           the LP E-cores if present, else a leftover E-core, else None
  * use_gpu             -- True only when a CUDA GPU meets the minimum specs below

Detection imports torch/psutil, which are slow to load. To keep that cost off every
other module, those imports are LAZY (only `_detect` pulls them) and the result is
cached to hardware_config.json. Lightweight modules call `read()` (pure JSON, no torch);
the training entrypoint calls `ensure()`, which generates the cache -- in a subprocess so
this process's CUDA state stays clean -- on first run. Delete the JSON to force a fresh
detect after a hardware/driver change.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
CONFIG_PATH = HERE / "hardware_config.json"

# Minimum GPU to train on. Below this we hide CUDA and train on CPU instead: a tiny or
# ancient GPU is slower and more fragile (OOM, unsupported kernels) than the CPU path.
MIN_GPU_VRAM_GB = 4.0
MIN_GPU_CAPABILITY = (6, 0)   # Pascal or newer (compute capability 6.0+)
WORKER_CAP = 8                # never spawn more image-prep workers than this


# --------------------------------------------------------------------------- #
# Raw probes
# --------------------------------------------------------------------------- #
def _get_ram_gb() -> float:
    """Total physical RAM in GB (psutil, with a Windows API fallback, then 4 GB)."""
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / (1024 ** 3)
    except Exception:
        return 4.0


def _get_cuda_info() -> tuple[str, float, tuple[int, int]]:
    """(gpu_name, vram_gb, (cc_major, cc_minor)) for the first CUDA device, else ("", 0, (0, 0)).

    Keras runs on the torch backend here, which uses CUDA (or CPU). AMD/Intel GPUs
    aren't picked up by keras-torch automatically, so we only detect CUDA.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return "", 0.0, (0, 0)
        props = torch.cuda.get_device_properties(0)
        return (props.name, round(props.total_memory / (1024 ** 3), 1),
                (props.major, props.minor))
    except Exception:
        return "", 0.0, (0, 0)


def _get_core_groups() -> dict:
    """Detect P-core / E-core / LP E-core groups via GetLogicalProcessorInformationEx.

    Windows tags each physical core with an EfficiencyClass:
      highest value = P-cores, next = E-cores, next = LP E-cores (Meteor Lake+).
    Non-hybrid CPUs (and every non-Windows OS, where this returns empty) report a
    single class -> is_hybrid False.

    Returns per-physical-core lists of logical CPU ids for each tier, plus is_hybrid.
    """
    _empty = {"p_core_groups": [], "e_core_groups": [], "lpe_core_groups": [], "is_hybrid": False}

    try:
        kernel32 = ctypes.windll.kernel32
    except AttributeError:
        return _empty   # not Windows

    RelationProcessorCore = 0
    buf_size = ctypes.c_ulong(0)
    # First call fails with ERROR_INSUFFICIENT_BUFFER but fills in the size we need.
    kernel32.GetLogicalProcessorInformationEx(RelationProcessorCore, None, ctypes.byref(buf_size))
    if buf_size.value == 0:
        return _empty
    buf = (ctypes.c_byte * buf_size.value)()
    if not kernel32.GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ctypes.byref(buf_size)):
        return _empty

    # Walk the variable-length SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records.
    #   +0 DWORD Relationship | +4 DWORD Size | +9 BYTE EfficiencyClass
    #   +30 WORD GroupCount   | +32 GROUP_AFFINITY[] (16B each: +0 QWORD Mask, +8 WORD Group)
    by_class: dict[int, list[list[int]]] = {}
    offset, total = 0, buf_size.value
    while offset < total:
        if offset + 8 > total:
            break
        relationship = struct.unpack_from('<I', buf, offset)[0]
        size = struct.unpack_from('<I', buf, offset + 4)[0]
        if size == 0 or offset + size > total:
            break
        if relationship == RelationProcessorCore and offset + 32 <= total:
            eff_class = struct.unpack_from('B', buf, offset + 9)[0]
            group_count = struct.unpack_from('<H', buf, offset + 30)[0]
            cpus: list[int] = []
            for g in range(group_count):
                ga = offset + 32 + g * 16
                if ga + 10 > total:
                    break
                mask = struct.unpack_from('<Q', buf, ga)[0]
                group = struct.unpack_from('<H', buf, ga + 8)[0]
                base = group * 64
                for bit in range(64):
                    if mask & (1 << bit):
                        cpus.append(base + bit)
            if cpus:
                by_class.setdefault(eff_class, []).append(cpus)
        offset += size

    if not by_class:
        return _empty

    sorted_classes = sorted(by_class.keys(), reverse=True)   # highest EfficiencyClass = P-cores
    return {
        "p_core_groups":   by_class[sorted_classes[0]] if len(sorted_classes) >= 1 else [],
        "e_core_groups":   by_class[sorted_classes[1]] if len(sorted_classes) >= 2 else [],
        "lpe_core_groups": by_class[sorted_classes[2]] if len(sorted_classes) >= 3 else [],
        "is_hybrid":       len(sorted_classes) > 1,
    }


def _get_cpu_identity() -> tuple[str, str]:
    """(vendor, marketing name), e.g. ("GenuineIntel", "Intel(R) Core(TM) Ultra 9 185H").

    Read from the Windows registry; falls back to platform.processor() elsewhere. Used only
    to name the core tiers correctly (Intel P/E/LP-E vs. a generic scheme on AMD/other).
    """
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            vendor = winreg.QueryValueEx(key, "VendorIdentifier")[0]
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
            return vendor.strip(), name.strip()
    except Exception:
        try:
            import platform
            return "", (platform.processor() or "").strip()
        except Exception:
            return "", ""


def _get_l2_clusters() -> list[list[int]]:
    """Logical-CPU groups that share an L2 cache -- i.e. the physical core modules.

    Used to find LP-E cores that Windows won't split by EfficiencyClass (see _refine_lpe).
    """
    try:
        kernel32 = ctypes.windll.kernel32
    except AttributeError:
        return []   # not Windows

    RelationCache = 2
    buf_size = ctypes.c_ulong(0)
    kernel32.GetLogicalProcessorInformationEx(RelationCache, None, ctypes.byref(buf_size))
    if buf_size.value == 0:
        return []
    buf = (ctypes.c_byte * buf_size.value)()
    if not kernel32.GetLogicalProcessorInformationEx(RelationCache, buf, ctypes.byref(buf_size)):
        return []

    # CACHE_RELATIONSHIP: +8 BYTE Level | ... | +38 WORD GroupCount | +40 GROUP_AFFINITY[]
    clusters: list[list[int]] = []
    offset, total = 0, buf_size.value
    while offset < total:
        if offset + 8 > total:
            break
        relationship = struct.unpack_from('<I', buf, offset)[0]
        size = struct.unpack_from('<I', buf, offset + 4)[0]
        if size == 0 or offset + size > total:
            break
        if relationship == RelationCache and offset + 40 <= total and buf[offset + 8] == 2:
            group_count = struct.unpack_from('<H', buf, offset + 38)[0] or 1
            cpus: list[int] = []
            for g in range(group_count):
                ga = offset + 40 + g * 16
                if ga + 10 > total:
                    break
                mask = struct.unpack_from('<Q', buf, ga)[0]
                group = struct.unpack_from('<H', buf, ga + 8)[0]
                base = group * 64
                for bit in range(64):
                    if mask & (1 << bit):
                        cpus.append(base + bit)
            if cpus:
                clusters.append(sorted(cpus))
        offset += size
    return clusters


def _refine_lpe(core_groups: dict, vendor: str) -> dict:
    """On Intel hybrid CPUs, split the LP-E cores out of the E tier using the L2 topology.

    Windows often reports only two EfficiencyClasses (P and E) even on Meteor Lake+, folding
    the SoC-tile LP-E cores in with the compute-tile E-cores. But the LP-E cores sit in their
    own, SMALLER L2 module (2 cores) vs. the compute-tile E modules (4 cores), so we reclassify
    the smaller E-class L2 cluster(s) as LP-E. Only runs on Intel and only when there's a clearly
    smaller cluster, so a uniform AMD/older-Intel layout is never touched.
    """
    if "intel" not in vendor.lower():
        return core_groups
    if core_groups["lpe_core_groups"] or not core_groups["e_core_groups"]:
        return core_groups   # already have LP-E from EfficiencyClass, or no E cores to split

    e_groups = core_groups["e_core_groups"]
    e_cpus = {c for grp in e_groups for c in grp}
    e_l2 = [cl for cl in _get_l2_clusters() if set(cl) <= e_cpus]
    if len(e_l2) < 2:
        return core_groups
    max_size = max(len(cl) for cl in e_l2)
    lpe_cpus = {c for cl in e_l2 if len(cl) < max_size for c in cl}
    if not lpe_cpus:
        return core_groups   # all E-class modules the same size -> nothing to split

    core_groups = dict(core_groups)
    core_groups["e_core_groups"] = [g for g in e_groups if not any(c in lpe_cpus for c in g)]
    core_groups["lpe_core_groups"] = [g for g in e_groups if any(c in lpe_cpus for c in g)]
    return core_groups


# --------------------------------------------------------------------------- #
# Deriving the pipeline settings
# --------------------------------------------------------------------------- #
def _core_plan(core_groups: dict, physical: int) -> dict:
    """Assign CPU cores to the DataLoader workers and a spare core to the live plot.

    Hybrid CPU: the workers run on the E-cores, each pinned to its own core, so the
    P-cores stay free to run the main/training thread and feed the GPU. The live plot
    gets a DEDICATED core that no worker touches -- the LP E-cores if the SoC has them,
    otherwise a leftover E-core -- so dragging the window never steals time from image
    prep. Non-hybrid CPU: every core is equal, so we don't pin anything and just leave
    one core's worth of headroom for the main thread.

    Returns dataloader_workers (count), worker_affinity (list|None), plot_affinity (list|None).
    """
    e_cpus = [c for group in core_groups["e_core_groups"] for c in group]
    lpe_cpus = [c for group in core_groups["lpe_core_groups"] for c in group]

    # Non-hybrid (or hybrid with no detectable E-cores): don't pin; let the OS schedule.
    if not core_groups["is_hybrid"] or not e_cpus:
        n = min(WORKER_CAP, max(0, physical - 1))
        return {"dataloader_workers": n, "worker_affinity": None, "plot_affinity": None}

    if lpe_cpus:
        # LP E-cores are idle SoC-tile silicon -- perfect for the plot; workers get every E-core.
        n = min(WORKER_CAP, len(e_cpus))
        worker_cores = e_cpus[:n]
        plot_cores = lpe_cpus
    else:
        # No LP E-cores: reserve at least one E-core for the plot, workers take the rest.
        n = min(WORKER_CAP, max(1, len(e_cpus) - 1))
        worker_cores = e_cpus[:n]
        plot_cores = e_cpus[n:] or None   # leftover E-cores (None if workers used them all)

    return {"dataloader_workers": n, "worker_affinity": worker_cores, "plot_affinity": plot_cores}


def _batch_size(use_gpu: bool, vram_gb: float) -> int:
    """Scale batch size to the device. Small dataset, so we stay modest even on big GPUs.

    CPU-only -> 16 (fewer, cheaper steps); GPU tiers grow with VRAM up to 64.
    """
    if not use_gpu:
        return 16
    if vram_gb >= 10: return 64
    if vram_gb >= 6:  return 48
    return 32


def _detect() -> dict:
    """Probe the machine and compute every hardware-dependent setting."""
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or (os.cpu_count() or 1)
    except Exception:
        physical = os.cpu_count() or 1
    logical = os.cpu_count() or physical

    ram_gb = _get_ram_gb()
    vendor, cpu_name = _get_cpu_identity()
    core_groups = _refine_lpe(_get_core_groups(), vendor)
    gpu_name, vram_gb, capability = _get_cuda_info()
    has_cuda = bool(gpu_name)
    use_gpu = (has_cuda and vram_gb >= MIN_GPU_VRAM_GB
               and tuple(capability) >= MIN_GPU_CAPABILITY)

    plan = _core_plan(core_groups, physical)
    workers = plan["dataloader_workers"]
    return {
        "logical_cores":      logical,
        "physical_cores":     physical,
        "ram_gb":             round(ram_gb, 1),
        "cpu_vendor":         vendor,
        "cpu_name":           cpu_name,
        "is_hybrid":          core_groups["is_hybrid"],
        "p_core_groups":      core_groups["p_core_groups"],
        "e_core_groups":      core_groups["e_core_groups"],
        "lpe_core_groups":    core_groups["lpe_core_groups"],
        "has_cuda":           has_cuda,
        "gpu_name":           gpu_name,
        "vram_gb":            vram_gb,
        "cuda_capability":    list(capability),
        "use_gpu":            use_gpu,
        # --- derived pipeline settings ---
        "dataloader_workers": workers,
        "worker_affinity":    plan["worker_affinity"],
        "persistent_workers": workers > 0,
        "pin_memory":         use_gpu,
        "batch_size":         _batch_size(use_gpu, vram_gb),
        "plot_affinity":      plan["plot_affinity"],
    }


# --------------------------------------------------------------------------- #
# Cache access
# --------------------------------------------------------------------------- #
def read() -> dict | None:
    """Return the cached hardware config, or None if it hasn't been generated yet.

    Pure JSON read -- imports nothing heavy -- so any lightweight module can call it
    without dragging in torch/psutil. Use `ensure()` (from the training entrypoint) to
    generate the cache; everything else just reads it.
    """
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None   # corrupt/old cache -> caller falls back or re-detects
    return None


def _detect_and_cache() -> dict:
    """Detect (imports torch/psutil) and write the config, returning it."""
    cfg = _detect()
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass  # read-only location -> just don't persist; detection still works
    return cfg


def ensure() -> dict:
    """Guarantee hardware_config.json exists, then return it. Call this once, early, from train.py.

    On first run the config is generated by running THIS module as a subprocess. Detection
    calls torch.cuda.is_available(), which initializes a CUDA context; doing that in a child
    process keeps this process's CUDA state pristine so the caller can still hide an unsuitable
    GPU via CUDA_VISIBLE_DEVICES before it imports keras/torch. Falls back to in-process
    detection if the subprocess can't run for any reason.
    """
    cfg = read()
    if cfg is not None:
        return cfg
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve())],
                       check=True, cwd=str(HERE))
        cfg = read()
        if cfg is not None:
            return cfg
    except Exception:
        pass
    return _detect_and_cache()


def summary(cfg: dict | None = None) -> str:
    """One-line human-readable summary of what was detected and chosen."""
    c = cfg if cfg is not None else (read() or _detect())
    if c["is_hybrid"]:
        cpu = (f"{c['physical_cores']} cores "
               f"({len(c['p_core_groups'])}P/{len(c['e_core_groups'])}E/"
               f"{len(c['lpe_core_groups'])}LP-E, hybrid)")
    else:
        cpu = f"{c['physical_cores']} cores ({c['logical_cores']} threads)"
    if c["use_gpu"]:
        gpu = f"{c['gpu_name']} {c['vram_gb']}GB (training on GPU)"
    elif c["has_cuda"]:
        gpu = f"{c['gpu_name']} {c['vram_gb']}GB below min specs -> CPU"
    else:
        gpu = "CPU only"
    pin = c["plot_affinity"]
    pin_txt = f"plot->CPUs {pin}" if pin else "plot unpinned"
    wrk = c["worker_affinity"]
    wrk_txt = f"workers->CPUs {wrk}" if wrk else "workers unpinned"
    return (f"CPU: {cpu}, {c['ram_gb']}GB RAM | GPU: {gpu} | "
            f"batch {c['batch_size']}, {c['dataloader_workers']} loader workers "
            f"({wrk_txt}), pin_memory={c['pin_memory']} | {pin_txt}")


if __name__ == "__main__":
    # `python hardware.py` -- detect, write the cache, and show what this machine will use.
    cfg = _detect_and_cache()
    print(json.dumps(cfg, indent=2))
    print("\n" + summary(cfg))
