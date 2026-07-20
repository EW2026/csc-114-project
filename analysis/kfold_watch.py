import re, time, sys, subprocess, os

LOG = r"c:\Users\evanw\Documents\GitHub\csc-114-project\kfold_run.log"
baseline = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FOLD = re.compile(r"Fold\s*(\d+)\s*/\s*(\d+)\s*:\s*val_acc=\s*([0-9.]+)\s*val_loss=\s*([0-9.]+)")
CVDONE = re.compile(r"CV over\s*(\d+)\s*folds:\s*acc\s*([0-9.]+)\s*\+/-\s*([0-9.]+)\s*\|\s*loss\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
EPOCH = re.compile(r"Epoch\s*(\d+)/(\d+)")
VALACC = re.compile(r"val_accuracy:\s*([0-9.]+)\s*-\s*val_loss:\s*([0-9.]+)")


def read():
    # The log may not exist yet: we deliberately delete it before a run so a STALE log cannot
    # make the watcher fire instantly on the previous run's folds. Wait for it rather than crash.
    try:
        with open(LOG, "rb") as f:
            raw = f.read().replace(b"\x00", b"")
    except FileNotFoundError:
        return ""
    return ANSI.sub("", raw.decode("latin-1"))


def py_alive():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe"],
                         capture_output=True, text=True).stdout
    return out.count("python.exe") > 0


def snap():
    txt = read()
    folds = FOLD.findall(txt)
    cv = CVDONE.search(txt)
    epochs = EPOCH.findall(txt)
    vals = VALACC.findall(txt)
    last_ep = epochs[-1] if epochs else None
    last_val = vals[-1] if vals else None
    return folds, cv, last_ep, last_val


for i in range(70):  # ~ up to 70*50s ≈ 58 min per arming
    folds, cv, last_ep, last_val = snap()
    if cv:
        print(f"*** CV COMPLETE: acc {float(cv.group(2)):.3f} +/- {float(cv.group(3)):.3f} | "
              f"loss {float(cv.group(4)):.3f} +/- {float(cv.group(5)):.3f}")
        for f in folds:
            print(f"    Fold {f[0]}/{f[1]}: val_acc={f[2]} val_loss={f[3]}")
        break
    if len(folds) > baseline:
        print(f"*** NEW FOLD DONE ({len(folds)} total):")
        for f in folds:
            print(f"    Fold {f[0]}/{f[1]}: val_acc={f[2]} val_loss={f[3]}")
        cur = len(folds) + 1
        if last_ep:
            print(f"    now: fold {cur}, epoch {last_ep[0]}/{last_ep[1]}"
                  + (f", last val_acc={last_val[0]} val_loss={last_val[1]}" if last_val else ""))
        break
    if not py_alive():
        print(f"*** python EXITED with {len(folds)} folds done, no CV summary (crash/stop?)")
        for f in folds:
            print(f"    Fold {f[0]}/{f[1]}: val_acc={f[2]} val_loss={f[3]}")
        break
    time.sleep(50)
else:
    folds, cv, last_ep, last_val = snap()
    print(f"[heartbeat] {len(folds)} folds done; "
          + (f"fold {len(folds)+1} at epoch {last_ep[0]}/{last_ep[1]}" if last_ep else "warming up")
          + (f", val_acc={last_val[0]}" if last_val else ""))
