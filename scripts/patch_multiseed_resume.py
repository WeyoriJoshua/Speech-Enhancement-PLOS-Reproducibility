from __future__ import annotations

import os

import json
import re
import shutil
from pathlib import Path

ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
GEN = ROOT / "multiseed_generated"

JOBS = {
    "A0_seed2026": ("A0", GEN / "A0_seed2026_02_A0_UNet_Training_v2.ipynb"),
    "A0_seed3407": ("A0", GEN / "A0_seed3407_02_A0_UNet_Training_v2.ipynb"),
    "A2_seed2026": ("A2", GEN / "A2_seed2026_09_A2_Contextual_PhaseAware_Training.ipynb"),
    "A2_seed3407": ("A2", GEN / "A2_seed3407_09_A2_Contextual_PhaseAware_Training.ipynb"),
    "A3_seed2026": ("A3", GEN / "A3_seed2026_13_A3_SNR_Conditioned_Training.ipynb"),
    "A3_seed3407": ("A3", GEN / "A3_seed3407_13_A3_SNR_Conditioned_Training.ipynb"),
    "A5_seed2026": ("A5", GEN / "A5_seed2026_21_A5_SNR_Adaptive_Adversarial_Training.ipynb"),
    "A5_seed3407": ("A5", GEN / "A5_seed3407_21_A5_SNR_Adaptive_Adversarial_Training.ipynb"),
}

PATCH_MARKER = "RESUME_PATCH_V1"

HELPERS = r'''
# ========================= RESUME_PATCH_V1 =========================
# Epoch-level fault-tolerant resume. Scientific training protocol is unchanged.
LAST_CKPT = OUTPUT_DIR / "last.pt"
BEST_CKPT = OUTPUT_DIR / "best.pt"
HISTORY_CSV = OUTPUT_DIR / "history.csv"

def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)

def atomic_csv_save(rows, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)

def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    gen = getattr(train_loader, "generator", None)
    if gen is not None:
        state["train_loader_generator"] = gen.get_state()
    return state

def restore_rng_state(state):
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    gen = getattr(train_loader, "generator", None)
    if gen is not None and state.get("train_loader_generator") is not None:
        gen.set_state(state["train_loader_generator"])
# ===================================================================
'''

def find_training_cell(nb: dict, system: str) -> int:
    candidates = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "for epoch in range" not in src or "best.pt" not in src or "last.pt" not in src:
            continue
        if system == "A5":
            if "g_optimizer" in src and "d_optimizer" in src and "generator.train()" in src:
                candidates.append(i)
        else:
            if "optimizer" in src and "model.train()" in src:
                candidates.append(i)
    if len(candidates) != 1:
        raise RuntimeError(f"{system}: expected exactly one training cell, found {candidates}")
    return candidates[0]

def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly one literal match, found {count}")
    return src.replace(old, new, 1)

def regex_sub_once(src: str, pattern: str, repl, label: str, flags=0) -> str:
    new, count = re.subn(pattern, repl, src, count=1, flags=flags)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly one regex match, found {count}")
    return new

def single_restore_block(system: str, metric_key: str) -> str:
    return HELPERS + f'''
start_epoch = 1

if LAST_CKPT.exists():
    print(f"Found checkpoint: {{LAST_CKPT}}")
    ckpt = torch.load(LAST_CKPT, map_location=device, weights_only=False)

    ckpt_seed = ckpt.get("seed")
    if ckpt_seed is not None and int(ckpt_seed) != int(SEED):
        raise RuntimeError(
            f"Checkpoint seed {{ckpt_seed}} does not match current SEED={{SEED}}."
        )

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    if ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    completed_epoch = int(ckpt.get("epoch", 0))
    start_epoch = completed_epoch + 1

    if ckpt.get("history") is not None:
        history = list(ckpt["history"])
    elif HISTORY_CSV.exists():
        history = pd.read_csv(HISTORY_CSV).to_dict("records")

    history = [
        row for row in history
        if int(row.get("epoch", 0)) <= completed_epoch
    ]

    if ckpt.get("best_val") is not None:
        best_val = float(ckpt["best_val"])
        bad_epochs = int(ckpt.get("bad_epochs", 0))
    elif history:
        vals = [
            (int(row["epoch"]), float(row["{metric_key}"]))
            for row in history
            if row.get("{metric_key}") is not None
        ]
        if vals:
            best_epoch, best_val = min(vals, key=lambda x: x[1])
            bad_epochs = max(0, completed_epoch - best_epoch)

    restore_rng_state(ckpt.get("rng_state"))

    print(
        f"RESUMING {system}: completed epoch={{completed_epoch}}, "
        f"next epoch={{start_epoch}}, best={{best_val:.8f}}, "
        f"bad_epochs={{bad_epochs}}"
    )
else:
    print(f"Starting fresh {system} run with SEED={{SEED}}.")
'''

def a5_restore_block() -> str:
    return HELPERS + r'''
start_epoch = 1

if LAST_CKPT.exists():
    print(f"Found checkpoint: {LAST_CKPT}")
    ckpt = torch.load(LAST_CKPT, map_location=device, weights_only=False)

    ckpt_seed = ckpt.get("seed")
    if ckpt_seed is not None and int(ckpt_seed) != int(SEED):
        raise RuntimeError(
            f"Checkpoint seed {ckpt_seed} does not match current SEED={SEED}."
        )

    generator.load_state_dict(ckpt["generator"])
    discriminator.load_state_dict(ckpt["discriminator"])
    g_optimizer.load_state_dict(ckpt["g_optimizer"])
    d_optimizer.load_state_dict(ckpt["d_optimizer"])

    if ckpt.get("g_scaler") is not None:
        g_scaler.load_state_dict(ckpt["g_scaler"])
    if ckpt.get("d_scaler") is not None:
        d_scaler.load_state_dict(ckpt["d_scaler"])

    completed_epoch = int(ckpt.get("epoch", 0))
    start_epoch = completed_epoch + 1

    if ckpt.get("history") is not None:
        history = list(ckpt["history"])
    elif HISTORY_CSV.exists():
        history = pd.read_csv(HISTORY_CSV).to_dict("records")

    history = [
        row for row in history
        if int(row.get("epoch", 0)) <= completed_epoch
    ]

    if ckpt.get("best_val") is not None:
        best_val = float(ckpt["best_val"])
        bad_epochs = int(ckpt.get("bad_epochs", 0))
    elif history:
        vals = [
            (int(row["epoch"]), float(row["val_base_total"]))
            for row in history
            if row.get("val_base_total") is not None
        ]
        if vals:
            best_epoch, best_val = min(vals, key=lambda x: x[1])
            bad_epochs = max(0, completed_epoch - best_epoch)

    restore_rng_state(ckpt.get("rng_state"))

    print(
        f"RESUMING A5: completed epoch={completed_epoch}, "
        f"next epoch={start_epoch}, best={best_val:.8f}, "
        f"bad_epochs={bad_epochs}"
    )
else:
    print(f"Starting fresh A5 run with SEED={SEED}.")
'''

def patch_single(src: str, system: str, metric_key: str) -> str:
    if PATCH_MARKER in src:
        return src

    src = regex_sub_once(
        src,
        r'(?m)^(\s*history\s*=\s*\[\]\s*)$',
        lambda m: m.group(1) + "\n\n" + single_restore_block(system, metric_key),
        f"{system}: insert resume block",
    )

    src = regex_sub_once(
        src,
        r'for\s+epoch\s+in\s+range\(\s*1\s*,\s*EPOCHS\s*\+\s*1\s*\)\s*:',
        'for epoch in range(start_epoch, EPOCHS + 1):',
        f"{system}: epoch range",
        flags=re.S,
    )

    src = regex_sub_once(
        src,
        r'pd\.DataFrame\(\s*history\s*\)\.to_csv\(\s*OUTPUT_DIR\s*/\s*"history\.csv"\s*,\s*index\s*=\s*False\s*\)',
        '# history.csv is written atomically after early-stop state is updated',
        f"{system}: history save",
        flags=re.S,
    )
    src = regex_sub_once(
        src,
        r'torch\.save\(\s*state\s*,\s*OUTPUT_DIR\s*/\s*"last\.pt"\s*\)',
        '# last.pt is written atomically after early-stop state is updated',
        f"{system}: last save",
        flags=re.S,
    )
    src = regex_sub_once(
        src,
        r'torch\.save\(\s*state\s*,\s*OUTPUT_DIR\s*/\s*"best\.pt"\s*\)',
        '# best.pt is written atomically below when improved',
        f"{system}: best save",
        flags=re.S,
    )

    if system == "A0":
        src = replace_once(
            src,
            "    if val_loss < best_val:",
            "    improved = val_loss < best_val\n\n    if val_loss < best_val:",
            f"{system}: improved flag",
        )
    else:
        src = regex_sub_once(
            src,
            r'(?m)^(\s*)if\s*\(\s*val_stats\[\s*"total"\s*\]\s*<\s*best_val\s*\)\s*:',
            lambda m: (
                f'{m.group(1)}improved = val_stats["total"] < best_val\n\n'
                f'{m.group(1)}if val_stats["total"] < best_val:'
            ),
            f"{system}: improved flag",
            flags=re.S,
        )

    finalize = r'''
    state.update({
        "best_val": float(best_val),
        "bad_epochs": int(bad_epochs),
        "history": history,
        "scaler": scaler.state_dict(),
        "rng_state": get_rng_state(),
        "resume_format_version": 1,
    })

    atomic_csv_save(history, HISTORY_CSV)

    if improved:
        atomic_torch_save(state, BEST_CKPT)

    atomic_torch_save(state, LAST_CKPT)
'''

    src = regex_sub_once(
        src,
        r'(?m)^(\s*)else:\s*\n\s*bad_epochs\s*\+=\s*1\s*$',
        lambda m: m.group(0) + "\n" + finalize.rstrip(),
        f"{system}: final checkpoint block",
    )

    return src

def patch_a5(src: str) -> str:
    if PATCH_MARKER in src:
        return src

    src = regex_sub_once(
        src,
        r'(?m)^(\s*history\s*=\s*\[\]\s*)$',
        lambda m: m.group(1) + "\n\n" + a5_restore_block(),
        "A5: insert resume block",
    )

    src = regex_sub_once(
        src,
        r'for\s+epoch\s+in\s+range\(\s*1\s*,\s*EPOCHS\s*\+\s*1\s*\)\s*:',
        'for epoch in range(start_epoch, EPOCHS + 1):',
        "A5: epoch range",
        flags=re.S,
    )

    src = regex_sub_once(
        src,
        r'pd\.DataFrame\(\s*history\s*\)\.to_csv\(\s*OUTPUT_DIR\s*/\s*"history\.csv"\s*,\s*index\s*=\s*False\s*\)',
        '# history.csv is written atomically after early-stop state is updated',
        "A5: history save",
        flags=re.S,
    )
    src = regex_sub_once(
        src,
        r'torch\.save\(\s*state\s*,\s*OUTPUT_DIR\s*/\s*"last\.pt"\s*\)',
        '# last.pt is written atomically after early-stop state is updated',
        "A5: last save",
        flags=re.S,
    )
    src = regex_sub_once(
        src,
        r'torch\.save\(\s*state\s*,\s*OUTPUT_DIR\s*/\s*"best\.pt"\s*\)',
        '# best.pt is written atomically below when improved',
        "A5: best save",
        flags=re.S,
    )

    src = regex_sub_once(
        src,
        r'(?m)^(\s*)if\s*\(\s*val_stats\[\s*"base_total"\s*\]\s*<\s*best_val\s*\)\s*:',
        lambda m: (
            f'{m.group(1)}improved = val_stats["base_total"] < best_val\n\n'
            f'{m.group(1)}if val_stats["base_total"] < best_val:'
        ),
        "A5: improved flag",
        flags=re.S,
    )

    finalize = r'''
    state.update({
        "best_val": float(best_val),
        "bad_epochs": int(bad_epochs),
        "history": history,
        "g_scaler": g_scaler.state_dict(),
        "d_scaler": d_scaler.state_dict(),
        "rng_state": get_rng_state(),
        "resume_format_version": 1,
    })

    atomic_csv_save(history, HISTORY_CSV)

    if improved:
        atomic_torch_save(state, BEST_CKPT)

    atomic_torch_save(state, LAST_CKPT)
'''

    src = regex_sub_once(
        src,
        r'(?m)^(\s*)else:\s*\n\s*bad_epochs\s*\+=\s*1\s*$',
        lambda m: m.group(0) + "\n" + finalize.rstrip(),
        "A5: final checkpoint block",
    )

    return src

def main():
    print("=" * 100)
    print("MULTISEED RESUME PATCH V1")
    print("=" * 100)

    for job_name, (system, path) in JOBS.items():
        print(f"\n[{job_name}]")
        if not path.exists():
            raise FileNotFoundError(path)

        nb = json.loads(path.read_text(encoding="utf-8"))
        idx = find_training_cell(nb, system)
        old = "".join(nb["cells"][idx].get("source", []))

        if PATCH_MARKER in old:
            print(f"Already patched; skipping cell {idx}.")
            continue

        if system == "A0":
            new = patch_single(old, "A0", "val_loss")
        elif system == "A2":
            new = patch_single(old, "A2", "val_total")
        elif system == "A3":
            new = patch_single(old, "A3", "val_total")
        elif system == "A5":
            new = patch_a5(old)
        else:
            raise ValueError(system)

        compile(new, str(path) + f":cell{idx}", "exec")

        backup = path.with_suffix(path.suffix + ".pre_resume_patch.bak")
        if not backup.exists():
            shutil.copy2(path, backup)

        nb["cells"][idx]["source"] = new.splitlines(keepends=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

        print(f"Patched training cell: {idx}")
        print(f"Backup: {backup}")
        print("Syntax check: PASS")

    print("\n" + "=" * 100)
    print("PATCH COMPLETE")
    print("No architecture, loss, optimizer hyperparameter, dataset, or seed setting was changed.")
    print("=" * 100)

if __name__ == "__main__":
    main()
