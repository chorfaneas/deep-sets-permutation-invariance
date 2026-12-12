from src.utils import set_seed, DEFAULT_SEEDS
from src.models.settransformer import SetTransformerClassifier
from src.models.deepsets import DeepSets
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
EXP_SEEDS = DEFAULT_SEEDS[:3]

TASKS = ["order1_sum", "order2_pair", "order3_triplet"]
TASK_SHORT = {
    "order1_sum": "Order-1: Sum",
    "order2_pair": "Order-2: Closest Pair",
    "order3_triplet": "Order-3: Triplet 3-Sum",
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _rankdata_average(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64).ravel()
    n = arr.size
    sorter = np.argsort(arr, kind="mergesort")
    inv = np.empty(n, dtype=np.int64)
    inv[sorter] = np.arange(n)
    arr_sorted = arr[sorter]
    obs = np.r_[True, arr_sorted[1:] != arr_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], n]
    return 0.5 * (count[dense] + count[dense - 1] + 1.0)


def spearman_correlation(preds: np.ndarray, targets: np.ndarray) -> float:
    p = np.asarray(preds, dtype=np.float64).ravel()
    t = np.asarray(targets, dtype=np.float64).ravel()
    if p.size < 2 or np.std(p) < 1e-12 or np.std(t) < 1e-12:
        return 0.0
    rp = _rankdata_average(p) - 0.5 * (p.size + 1.0)
    rt = _rankdata_average(t) - 0.5 * (t.size + 1.0)
    denom = np.sqrt(np.sum(rp ** 2) * np.sum(rt ** 2))
    val = float(np.sum(rp * rt) / denom) if denom > 1e-12 else 0.0
    return val if np.isfinite(val) else 0.0


def pearson_correlation(preds: np.ndarray, targets: np.ndarray) -> float:
    p = np.asarray(preds, dtype=np.float64).ravel()
    t = np.asarray(targets, dtype=np.float64).ravel()
    if p.size < 2 or np.std(p) < 1e-12 or np.std(t) < 1e-12:
        return 0.0
    pc, tc = p - p.mean(), t - t.mean()
    denom = np.sqrt(np.sum(pc ** 2) * np.sum(tc ** 2))
    val = float(np.sum(pc * tc) / denom) if denom > 1e-12 else 0.0
    return val if np.isfinite(val) else 0.0


def build_deepsets(L: int, pooling: str = "sum") -> DeepSets:
    model = DeepSets(
        input_dim=2,
        phi_hidden_dims=[96, 96, L],
        rho_hidden_dims=[96, 96],
        output_dim=1,
        dropout=0.0,
        pooling=pooling,
    )
    if len(model.phi) > 0 and isinstance(model.phi[-1], nn.ReLU):
        model.phi[-1] = nn.Identity()
    return model


def build_st(hidden_dim: int = 32) -> SetTransformerClassifier:
    return SetTransformerClassifier(
        input_dim=2, hidden_dim=hidden_dim, num_heads=4, num_classes=1, use_isab=False
    )


def make_seed(stage: int, task_idx: int, n: int, s_idx: int = 0, c_idx: int = 0) -> int:
    return int(stage * 100_000_000 + task_idx * 20_000_000 + n * 100_000 + s_idx * 10_000 + c_idx)


@torch.no_grad()
def compute_targets(X: torch.Tensor, task: str) -> torch.Tensor:
    n = X.size(1)
    if task == "order1_sum":
        return X.sum(dim=(1, 2))
    elif task == "order2_pair":
        idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=X.device)
        diffs = X[:, idx_i, :] - X[:, idx_j, :]
        return torch.linalg.vector_norm(diffs, dim=-1).min(dim=-1).values
    elif task == "order3_triplet":
        comb = torch.combinations(torch.arange(n, device=X.device), r=3)
        sums = X[:, comb[:, 0], :] + X[:, comb[:, 1], :] + X[:, comb[:, 2], :]
        return torch.linalg.vector_norm(sums, dim=-1).min(dim=-1).values
    else:
        raise ValueError(f"Unknown task: {task}")


@torch.no_grad()
def estimate_stats(task: str, task_idx: int, n: int, device: torch.device, n_samples: int = 10000) -> tuple:
    g = torch.Generator(device="cpu").manual_seed(make_seed(1, task_idx, n))
    X = torch.randn(n_samples, n, 2, generator=g).to(device)
    y = compute_targets(X, task)
    return float(y.mean().item()), float(y.std().item())


@torch.no_grad()
def make_dataset(
    task: str,
    task_idx: int,
    n_samples: int,
    n: int,
    stats: tuple,
    stage: int,
    s_idx: int,
    device: torch.device,
    chunk_size: int = 2048,
):
    mean_y, std_y = stats
    Xs, ys = [], []
    done, c_idx = 0, 0
    while done < n_samples:
        cur = min(chunk_size, n_samples - done)
        g = torch.Generator(device="cpu").manual_seed(
            make_seed(stage, task_idx, n, s_idx, c_idx))
        X_c = torch.randn(cur, n, 2, generator=g).to(device)
        y_c = ((compute_targets(X_c, task) - mean_y) /
               (std_y + 1e-8)).unsqueeze(1)
        Xs.append(X_c)
        ys.append(y_c)
        done += cur
        c_idx += 1
    return torch.cat(Xs, dim=0), torch.cat(ys, dim=0)


def train_fast(model: nn.Module, X_stream: torch.Tensor, y_stream: torch.Tensor, device: torch.device) -> float:
    model.train()
    steps, batch_size, n, d = X_stream.shape
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=1e-5)

    x_zero = torch.zeros(batch_size, d, device=device)
    mask_true = torch.ones(batch_size, n, dtype=torch.bool, device=device)

    tail_losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        preds = model(x_zero, X_stream[step], mask_true)
        loss = criterion(preds, y_stream[step])
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step >= steps - 50:
            tail_losses.append(loss.detach())

    return float(torch.stack(tail_losses).mean().item())


@torch.no_grad()
def evaluate_fast(model: nn.Module, X_eval: torch.Tensor, y_eval: torch.Tensor, device: torch.device):
    model.eval()
    n_total, n_set, d = X_eval.shape
    preds_list = []
    for start in range(0, n_total, 500):
        end = min(start + 500, n_total)
        cur_b = end - start
        x_zero = torch.zeros(cur_b, d, device=device)
        mask_true = torch.ones(cur_b, n_set, dtype=torch.bool, device=device)
        preds_list.append(
            model(x_zero, X_eval[start:end], mask_true).cpu().numpy())

    preds = np.concatenate(preds_list, axis=0).ravel()
    targets = y_eval.cpu().numpy().ravel()

    sq_err = (preds - targets) ** 2
    mse = float(np.mean(sq_err))
    sst = float(np.sum((targets - targets.mean()) ** 2))
    r2 = float(1.0 - np.sum(sq_err) / (sst + 1e-8))
    sp = spearman_correlation(preds, targets)
    return mse, sp, r2, preds


def run_all_expressivity():
    t_start_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    L_values = [1, 2, 4, 8, 16, 32, 64]
    train_steps = 1000
    batch_size = 128
    test_size = 2000

    print(f"Device: {device} (CUDA available: {torch.cuda.is_available()})")
    print(f"Protocol: {len(EXP_SEEDS)} seeds {EXP_SEEDS} | {train_steps} steps x batch {batch_size} = {train_steps*batch_size:,} fresh sets/run\n")

    param_counts = {"SetTransformer_d32": count_parameters(
        build_st(32)), "DeepSets": {}}
    print("--- Parameter Counts (Matched Capacity Regime) ---")
    print(
        f"  SetTransformer (d=32, 2xSAB + PMA): {param_counts['SetTransformer_d32']:,} params")
    for L in L_values:
        param_counts["DeepSets"][L] = count_parameters(build_deepsets(L))
    print(
        f"  DeepSets (phi=[96,96,L], rho=[96,96]): "
        f"{param_counts['DeepSets'][1]:,} (L=1) -> {param_counts['DeepSets'][64]:,} (L=64) params\n"
    )

    configs = [
        ("order1_sum", 10),
        ("order2_pair", 10),
        ("order3_triplet", 10),
        ("order2_pair", 20),
    ]

    results = {
        "seeds": list(EXP_SEEDS),
        "train_steps": train_steps,
        "batch_size": batch_size,
        "param_counts": param_counts,
        "runs": {},
    }

    saved_pair_n10_models = {"ST (d=32)": {}, "DS (Sum, L=64)": {}}
    pair_n10_stats = None

    print("=== PART 1: INTERACTION ORDER & CAPACITY SWEEP ===")
    for cfg_idx, (task, n) in enumerate(configs, 1):
        t0 = time.time()
        t_idx = TASKS.index(task)
        key = f"{task}_n{n}"
        stats = estimate_stats(task, t_idx, n, device)
        if task == "order2_pair" and n == 10:
            pair_n10_stats = stats

        st_metrics = {"mse": [], "spearman": [], "r2": [], "train_mse": []}
        ds_metrics = {
            L: {"mse": [], "spearman": [], "r2": [],
                "train_mse": [], "sim_corr": [], "sim_mse": []}
            for L in L_values
        }

        for s_idx, seed in enumerate(EXP_SEEDS):
            X_tr, y_tr = make_dataset(
                task, t_idx, train_steps * batch_size, n, stats, stage=2, s_idx=s_idx, device=device)
            X_stream = X_tr.reshape(train_steps, batch_size, n, 2)
            y_stream = y_tr.reshape(train_steps, batch_size, 1)
            X_te, y_te = make_dataset(
                task, t_idx, test_size, n, stats, stage=3, s_idx=s_idx, device=device)

            set_seed(seed)
            m_st = build_st(32).to(device)
            tr_st = train_fast(m_st, X_stream, y_stream, device)
            mse_st, sp_st, r2_st, st_preds = evaluate_fast(
                m_st, X_te, y_te, device)
            st_metrics["mse"].append(mse_st)
            st_metrics["spearman"].append(sp_st)
            st_metrics["r2"].append(r2_st)
            st_metrics["train_mse"].append(tr_st)

            if task == "order2_pair" and n == 10:
                saved_pair_n10_models["ST (d=32)"][seed] = m_st

            for L in L_values:
                set_seed(seed)
                m_ds = build_deepsets(L, pooling="sum").to(device)
                tr_ds = train_fast(m_ds, X_stream, y_stream, device)
                mse_ds, sp_ds, r2_ds, ds_preds = evaluate_fast(
                    m_ds, X_te, y_te, device)

                ds_metrics[L]["mse"].append(mse_ds)
                ds_metrics[L]["spearman"].append(sp_ds)
                ds_metrics[L]["r2"].append(r2_ds)
                ds_metrics[L]["train_mse"].append(tr_ds)
                ds_metrics[L]["sim_corr"].append(
                    pearson_correlation(ds_preds, st_preds))
                ds_metrics[L]["sim_mse"].append(
                    float(np.mean((ds_preds - st_preds) ** 2)))

                if task == "order2_pair" and n == 10 and L == 64:
                    saved_pair_n10_models["DS (Sum, L=64)"][seed] = m_ds

            del X_tr, y_tr, X_stream, y_stream, X_te, y_te

        results["runs"][key] = {
            "task": task,
            "n": n,
            "stats": stats,
            "ST_d32": {
                "mse_mean": float(np.mean(st_metrics["mse"])),
                "mse_std": float(np.std(st_metrics["mse"])),
                "spearman_mean": float(np.mean(st_metrics["spearman"])),
                "r2_mean": float(np.mean(st_metrics["r2"])),
                "train_mse_mean": float(np.mean(st_metrics["train_mse"])),
            },
            "DS": {
                L: {
                    "mse_mean": float(np.mean(ds_metrics[L]["mse"])),
                    "mse_std": float(np.std(ds_metrics[L]["mse"])),
                    "spearman_mean": float(np.mean(ds_metrics[L]["spearman"])),
                    "r2_mean": float(np.mean(ds_metrics[L]["r2"])),
                    "train_mse_mean": float(np.mean(ds_metrics[L]["train_mse"])),
                    "sim_corr_mean": float(np.mean(ds_metrics[L]["sim_corr"])),
                    "sim_corr_std": float(np.std(ds_metrics[L]["sim_corr"])),
                    "sim_mse_mean": float(np.mean(ds_metrics[L]["sim_mse"])),
                }
                for L in L_values
            },
        }

        with open(os.path.join(RESULTS_DIR, "expressivity_results.json"), "w") as f:
            json.dump(results, f, indent=2)

        r_cur = results["runs"][key]
        print(
            f"[{cfg_idx}/4] {TASK_SHORT[task]:<24} (n={n:<2}) | {time.time()-t0:4.1f}s | "
            f"ST MSE: {r_cur['ST_d32']['mse_mean']:.4f} | "
            f"DS MSE (L=1 -> 8 -> 64): {r_cur['DS'][1]['mse_mean']:.4f} -> "
            f"{r_cur['DS'][8]['mse_mean']:.4f} -> {r_cur['DS'][64]['mse_mean']:.4f} | "
            f"SimCorr@64: {r_cur['DS'][64]['sim_corr_mean']:.3f}"
        )

    print("\n=== PART 2: LENGTH GENERALIZATION ON CLOSEST PAIR (TRAIN n=10 -> TEST n=5..100) ===")
    t0_gen = time.time()
    t_idx_pair = TASKS.index("order2_pair")
    n_test_values = [5, 10, 20, 50, 100]

    saved_pair_n10_models["DS (Mean, L=64)"] = {}
    for s_idx, seed in enumerate(EXP_SEEDS):
        X_tr, y_tr = make_dataset(
            "order2_pair", t_idx_pair, train_steps * batch_size, 10, pair_n10_stats, stage=2, s_idx=s_idx, device=device
        )
        set_seed(seed)
        m_mean = build_deepsets(64, pooling="mean").to(device)
        train_fast(m_mean, X_tr.reshape(train_steps, batch_size, 10, 2),
                   y_tr.reshape(train_steps, batch_size, 1), device)
        saved_pair_n10_models["DS (Mean, L=64)"][seed] = m_mean
        del X_tr, y_tr

    model_names = ["DS (Sum, L=64)", "DS (Mean, L=64)", "ST (d=32)"]
    gen_summary = {}

    print(
        f"\n{'n_test':<7} | {'DS (Sum, L=64) Sp [R2]':<26} | {'DS (Mean, L=64) Sp [R2]':<26} | {'ST (d=32) Sp [R2]':<26}")
    print("-" * 94)

    for n_t in n_test_values:
        gen_summary[n_t] = {}
        X_te, y_te = make_dataset(
            "order2_pair", t_idx_pair, test_size, n_t, pair_n10_stats, stage=5, s_idx=0, device=device, chunk_size=250
        )
        row_cells = []
        for m_name in model_names:
            sps, r2s, mses = [], [], []
            for seed in EXP_SEEDS:
                mse_v, sp_v, r2_v, _ = evaluate_fast(
                    saved_pair_n10_models[m_name][seed], X_te, y_te, device)
                sps.append(sp_v)
                r2s.append(r2_v)
                mses.append(mse_v)

            gen_summary[n_t][m_name] = {
                "spearman_mean": float(np.mean(sps)),
                "spearman_std": float(np.std(sps)),
                "r2_mean": float(np.mean(r2s)),
                "r2_std": float(np.std(r2s)),
                "mse_mean": float(np.mean(mses)),
                "mse_std": float(np.std(mses)),
            }
            row_cells.append(
                f"{np.mean(sps):5.3f}±{np.std(sps):.3f} [{np.mean(r2s):6.2f}]")
        print(f"n={n_t:<5} | " + " | ".join(f"{c:<26}" for c in row_cells))
        del X_te, y_te

    with open(os.path.join(RESULTS_DIR, "generalization_results.json"), "w") as f:
        json.dump(gen_summary, f, indent=2)
    print(f"Length generalization finished in {time.time() - t0_gen:.1f}s.")

    plot_sweep_figure(results["runs"], L_values)
    plot_gen_figure(gen_summary, n_test_values, model_names)
    print(
        f"\n[DONE] Total Expressivity runtime: {time.time() - t_start_all:.1f}s.")


def plot_sweep_figure(runs: dict, L_values: list):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    colors = {"order1_sum": "tab:blue",
              "order2_pair": "tab:orange", "order3_triplet": "tab:green"}

    ax0 = axes[0]
    for task in TASKS:
        entry = runs[f"{task}_n10"]
        means = [entry["DS"][L]["mse_mean"] for L in L_values]
        stds = [entry["DS"][L]["mse_std"] for L in L_values]
        low = np.minimum(stds, np.array(means) * 0.85)
        ax0.errorbar(L_values, means, yerr=[
                     low, stds], marker="o", capsize=3, color=colors[task], label=f"DS ({TASK_SHORT[task]})")
        ax0.axhline(entry["ST_d32"]["mse_mean"], color=colors[task],
                    linestyle="--", alpha=0.8, label=f"ST d=32 ({TASK_SHORT[task]})")

    ax0.axhline(1.0, color="gray", linestyle="-.",
                linewidth=1.0, label="Trivial (MSE=1)")
    ax0.set_title("A. Interaction Order vs. Capacity (n=10)")
    ax0.set_xlabel("Deep Sets Latent Dimension $L$")
    ax0.set_ylabel("Standardized Test MSE")
    ax0.set_xscale("log", base=2)
    ax0.set_yscale("log")
    ax0.set_xticks(L_values)
    ax0.set_xticklabels([str(L) for L in L_values])
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(fontsize=7.2, loc="best")

    ax1 = axes[1]
    for n, col in [(10, "tab:orange"), (20, "tab:red")]:
        entry = runs[f"order2_pair_n{n}"]
        means = [entry["DS"][L]["mse_mean"] for L in L_values]
        stds = [entry["DS"][L]["mse_std"] for L in L_values]
        low = np.minimum(stds, np.array(means) * 0.85)
        ax1.errorbar(L_values, means, yerr=[
                     low, stds], marker="o", capsize=3, color=col, label=f"DeepSets (n={n})")
        st_m, st_s = entry["ST_d32"]["mse_mean"], entry["ST_d32"]["mse_std"]
        ax1.axhline(st_m, color=col, linestyle="--", label=f"ST d=32 (n={n})")
        ax1.axhspan(max(1e-6, st_m - st_s), st_m + st_s, color=col, alpha=0.1)
        ax1.axvline(n, color=col, linestyle=":", alpha=0.6,
                    label=f"L=n={n} (1D lower bound)")

    ax1.axhline(1.0, color="gray", linestyle="-.", linewidth=1.0)
    ax1.set_title("B. Closest Pair: Set Size Scaling (n=10 vs n=20)")
    ax1.set_xlabel("Deep Sets Latent Dimension $L$")
    ax1.set_ylabel("Standardized Test MSE")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(L_values)
    ax1.set_xticklabels([str(L) for L in L_values])
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=7.5, loc="best")

    ax2 = axes[2]
    for task in TASKS:
        entry = runs[f"{task}_n10"]
        corrs = [entry["DS"][L]["sim_corr_mean"] for L in L_values]
        c_stds = [entry["DS"][L]["sim_corr_std"] for L in L_values]
        ax2.errorbar(L_values, corrs, yerr=c_stds, marker="s",
                     capsize=3, color=colors[task], label=TASK_SHORT[task])

    ax2.set_title("C. Behavioral Fidelity to Set Transformer (n=10)")
    ax2.set_xlabel("Deep Sets Latent Dimension $L$")
    ax2.set_ylabel(
        "Pearson $r(\\hat{y}_{\\mathrm{DS}}, \\hat{y}_{\\mathrm{ST}})$")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(L_values)
    ax2.set_xticklabels([str(L) for L in L_values])
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "expressivity_sweep.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_gen_figure(gen_summary: dict, n_test_values: list, model_names: list):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {"DS (Sum, L=64)": "-o",
              "DS (Mean, L=64)": "-^", "ST (d=32)": "-s"}

    for m_name in model_names:
        sp_m = [gen_summary[n_t][m_name]["spearman_mean"]
                for n_t in n_test_values]
        sp_s = [gen_summary[n_t][m_name]["spearman_std"]
                for n_t in n_test_values]
        mse_m = [gen_summary[n_t][m_name]["mse_mean"] for n_t in n_test_values]
        mse_s = [gen_summary[n_t][m_name]["mse_std"] for n_t in n_test_values]
        low_mse = np.minimum(mse_s, np.array(mse_m) * 0.85)

        axes[0].errorbar(n_test_values, sp_m, yerr=sp_s,
                         fmt=styles[m_name], capsize=3, label=m_name)
        axes[1].errorbar(n_test_values, mse_m, yerr=[low_mse, mse_s],
                         fmt=styles[m_name], capsize=3, label=m_name)

    axes[0].axvline(10, color="gray", linestyle=":", label="Train size (n=10)")
    axes[0].set_title("Closest Pair Generalization: Spearman Rank Correlation")
    axes[0].set_xlabel("Test Set Size $n_{\\mathrm{test}}$")
    axes[0].set_ylabel("Spearman $\\rho_s$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].axvline(10, color="gray", linestyle=":", label="Train size (n=10)")
    axes[1].set_title("Closest Pair Generalization: Standardized MSE")
    axes[1].set_xlabel("Test Set Size $n_{\\mathrm{test}}$")
    axes[1].set_ylabel("Test MSE (n=10 scale)")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "expressivity_generalization.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    run_all_expressivity()
