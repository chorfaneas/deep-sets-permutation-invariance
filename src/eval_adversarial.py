import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from src.data_synth import generate_synthetic_data, get_synthetic_splits
from src.data_citeseer import load_citeseer_data, get_citeseer_splits
from src.utils import set_seed, DEFAULT_SEEDS, MU_DIST
from src.baselines import PlainMLP
from src.models.deepsets import DeepSets
from src.models.settransformer import SetTransformerClassifier
from src.train_citeseer import CiteseerMLPBaseline, CiteseerSetWrapper

# ---  Perturbation Functions ---


def perturb_synthetic_flips(neighbors, mask, p, gen):
    perturbed = neighbors.clone()
    if p == 0.0:
        return perturbed
    flip_mask = (torch.rand(mask.shape, generator=gen,
                 device="cpu") < p).to(neighbors.device)
    flip_mask = flip_mask & mask
    target_slice = perturbed[:, :, 0]
    target_slice[flip_mask] = -target_slice[flip_mask]
    return perturbed


def perturb_synthetic_high_entropy(neighbors, mask, p, gen):
    perturbed = neighbors.clone()
    if p == 0.0:
        return perturbed
    ent_mask = (torch.rand(mask.shape, generator=gen,
                device="cpu") < p).to(neighbors.device)
    ent_mask = ent_mask & mask
    num_to_perturb = int(ent_mask.sum().item())
    if num_to_perturb > 0:
        noise = (torch.randn(num_to_perturb, generator=gen,
                 device="cpu") * 0.05).to(neighbors.device)

        target_slice = perturbed[:, :, 0]
        target_slice[ent_mask] = noise
    return perturbed


def perturb_citeseer_rewire(neighbors, mask, X_full, p, gen):
    perturbed = neighbors.clone()
    if p == 0.0:
        return perturbed
    rewire_mask = (torch.rand(mask.shape, generator=gen,
                   device="cpu") < p).to(neighbors.device)
    rewire_mask = rewire_mask & mask
    num_to_perturb = int(rewire_mask.sum().item())
    if num_to_perturb > 0:
        num_total_nodes = X_full.shape[0]
        random_nodes = torch.randint(
            0, num_total_nodes, (num_to_perturb,), generator=gen, device="cpu")
        perturbed[rewire_mask] = X_full[random_nodes].to(neighbors.device)
    return perturbed


@torch.no_grad()
def evaluate_adversarial(model, dataloader, device, p, perturb_fn=None, seed=42):
    model.eval()
    correct, total = 0, 0
    correct_flipped, total_flipped = 0, 0
    correct_normal, total_normal = 0, 0
    changed_preds_count = 0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    for batch in dataloader:
        if len(batch) == 7:
            x_i, neighbors, mask, y_hat, _, _, flipped_mask = [
                b.to(device) for b in batch]
        else:
            x_i, neighbors, mask, y_hat = [b.to(device) for b in batch]
            flipped_mask = torch.zeros_like(y_hat, dtype=torch.bool)

        logits_clean = model(x_i, neighbors, mask)
        preds_clean = torch.argmax(logits_clean, dim=-1)

        if perturb_fn is not None and p > 0.0:
            neighbors = perturb_fn(neighbors, mask, p, gen)

        logits_adv = model(x_i, neighbors, mask)
        preds_adv = torch.argmax(logits_adv, dim=-1)
        correct += int((preds_adv == y_hat).sum().item())
        total += y_hat.size(0)
        changed_preds_count += int((preds_adv != preds_clean).sum().item())

        if flipped_mask.sum().item() > 0:
            correct_flipped += int((preds_adv[flipped_mask]
                                   == y_hat[flipped_mask]).sum().item())
            total_flipped += int(flipped_mask.sum().item())

        normal_mask = ~flipped_mask
        if normal_mask.sum().item() > 0:
            correct_normal += int((preds_adv[normal_mask]
                                  == y_hat[normal_mask]).sum().item())
            total_normal += int(normal_mask.sum().item())

    acc = correct / total
    flipped_acc = (correct_flipped /
                   total_flipped) if total_flipped > 0 else 0.0
    normal_acc = (correct_normal / total_normal) if total_normal > 0 else 0.0
    sensitivity = changed_preds_count / total

    return acc, flipped_acc, normal_acc, sensitivity


def aggregate_p_metrics(per_seed_dict, p_values):
    out = {
        "mean": [], "std": [],
        "sensitivity_mean": [], "sensitivity_std": [],
        "flipped_acc_mean": [], "normal_acc_mean": [],
        # Αποθήκευση raw τιμών
        "raw_acc": {p: per_seed_dict[p]["acc"] for p in p_values}
    }
    for p in p_values:
        accs = per_seed_dict[p]["acc"]
        sens = per_seed_dict[p]["sens"]
        f_accs = per_seed_dict[p]["f_acc"]
        n_accs = per_seed_dict[p]["n_acc"]

        out["mean"].append(float(np.mean(accs)))
        out["std"].append(float(np.std(accs)))
        out["sensitivity_mean"].append(float(np.mean(sens)))
        out["sensitivity_std"].append(float(np.std(sens)))
        out["flipped_acc_mean"].append(float(np.mean(f_accs)))
        out["normal_acc_mean"].append(float(np.mean(n_accs)))
    return out

# --- 3. Main Runners ---


def run_adversarial_evaluations(p_values):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    # Cache Data
    synth_cache = {}
    for seed in DEFAULT_SEEDS:
        set_seed(seed)
        data = generate_synthetic_data(
            n_samples=5000, d=2, k=10, epsilon=0.15, sigma=1.0, mu_dist=MU_DIST, seed=seed)
        _, _, test_ds = get_synthetic_splits(data, seed=seed)
        synth_cache[seed] = DataLoader(test_ds, batch_size=64, shuffle=False)

    print("\n=== 1. ADVERSARIAL NEIGHBORHOODS (SYNTHETIC) ===")
    synth_models = ["plain_mlp", "deepsets", "settransformer"]
    synth_results = {}

    for model_name in synth_models:
        flips_data = {p: {"acc": [], "f_acc": [],
                          "n_acc": [], "sens": []} for p in p_values}
        ent_data = {p: {"acc": [], "f_acc": [], "n_acc": [], "sens": []}
                    for p in p_values}

        for seed in DEFAULT_SEEDS:
            if model_name == "plain_mlp":
                model = PlainMLP(input_dim=2).to(device)
            elif model_name == "deepsets":
                model = DeepSets(input_dim=2, output_dim=2).to(device)
            else:
                model = SetTransformerClassifier(
                    input_dim=2, num_classes=2, use_isab=False).to(device)

            weight_path = f"results/{model_name}_best_{seed}.pth"
            if not os.path.exists(weight_path):
                raise FileNotFoundError(f"Missing: {weight_path}")
            model.load_state_dict(torch.load(weight_path, map_location=device))

            for p in p_values:
                # Flips
                a_f, f_a_f, n_a_f, s_f = evaluate_adversarial(
                    model, synth_cache[seed], device, p, perturb_synthetic_flips, seed)
                flips_data[p]["acc"].append(a_f)
                flips_data[p]["f_acc"].append(f_a_f)
                flips_data[p]["n_acc"].append(n_a_f)
                flips_data[p]["sens"].append(s_f)

                # Entropy
                a_e, f_a_e, n_a_e, s_e = evaluate_adversarial(
                    model, synth_cache[seed], device, p, perturb_synthetic_high_entropy, seed)
                ent_data[p]["acc"].append(a_e)
                ent_data[p]["f_acc"].append(f_a_e)
                ent_data[p]["n_acc"].append(n_a_e)
                ent_data[p]["sens"].append(s_e)

        synth_results[model_name] = {"flips": aggregate_p_metrics(
            flips_data, p_values), "entropy": aggregate_p_metrics(ent_data, p_values)}
        print(
            f"[{model_name}] Flips Acc: {[round(x, 4) for x in synth_results[model_name]['flips']['mean']]}")

    print("\n=== 2. ADVERSARIAL NEIGHBORHOODS (CITESEER - REWIRING) ===")
    c_data = load_citeseer_data(data_dir="data", max_k=15, seed=42)
    X_full = torch.from_numpy(c_data["X"])
    cite_cache = {s: DataLoader(get_citeseer_splits(c_data, seed=s)[
                                2], batch_size=64, shuffle=False) for s in DEFAULT_SEEDS}

    citeseer_models = ["mlp_baseline", "deepsets",
                       "deepsets_mean", "settransformer"]
    citeseer_results = {}

    for model_name in citeseer_models:
        rew_data = {p: {"acc": [], "f_acc": [], "n_acc": [], "sens": []}
                    for p in p_values}
        for seed in DEFAULT_SEEDS:
            if model_name == "mlp_baseline":
                model = CiteseerMLPBaseline().to(device)
            else:
                model = CiteseerSetWrapper(model_type=model_name).to(device)

            weight_path = f"results/citeseer_{model_name}_best_{seed}.pth"
            if not os.path.exists(weight_path):
                raise FileNotFoundError(f"Missing: {weight_path}")
            model.load_state_dict(torch.load(weight_path, map_location=device))

            for p in p_values:
                acc, f_acc, n_acc, sens = evaluate_adversarial(
                    model, cite_cache[seed], device, p,
                    lambda nb, m, prob, g: perturb_citeseer_rewire(nb, m, X_full, prob, g), seed)
                rew_data[p]["acc"].append(acc)
                rew_data[p]["sens"].append(sens)
                rew_data[p]["f_acc"].append(f_acc)
                rew_data[p]["n_acc"].append(n_acc)

        citeseer_results[model_name] = aggregate_p_metrics(rew_data, p_values)
        print(
            f"[{model_name}] Rewiring Acc: {[round(x, 4) for x in citeseer_results[model_name]['mean']]}")

    return synth_results, citeseer_results

# --- 4. Mitigation Function ---


def mitigation_adversarial_training(p_values, device):
    # Χρήση της κανονικής evaluate για το clean validation
    from src.train import evaluate
    print("\n=== 3. MITIGATION: MATCHED ADVERSARIAL TRAINING (DeepSets, p_aug=0.2) ===")

    flips_data = {p: {"acc": [], "f_acc": [], "n_acc": [], "sens": []}
                  for p in p_values}
    ent_data = {p: {"acc": [], "f_acc": [], "n_acc": [], "sens": []}
                for p in p_values}

    for seed in DEFAULT_SEEDS:
        set_seed(seed)
        data = generate_synthetic_data(
            n_samples=5000, d=2, k=10, epsilon=0.15, sigma=1.0, mu_dist=MU_DIST, seed=seed)
        train_ds, val_ds, test_ds = get_synthetic_splits(data, seed=seed)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

        model_aug = DeepSets(input_dim=2, output_dim=2).to(device)
        optimizer = torch.optim.Adam(model_aug.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()

        best_val = 0.0
        best_path = f"results/deepsets_aug_best_{seed}.pth"
        train_gen = torch.Generator(device="cpu")
        train_gen.manual_seed(seed + 1000)

        for epoch in range(15):
            model_aug.train()
            for batch in train_loader:
                x_i, neighbors, mask, y_hat = [b.to(device) for b in batch[:4]]
                aug_neighbors = perturb_synthetic_flips(
                    neighbors, mask, p=0.2, gen=train_gen)
                optimizer.zero_grad()
                loss = criterion(model_aug(x_i, aug_neighbors, mask), y_hat)
                loss.backward()
                optimizer.step()

            # Clean Validation ( matched protocol with train.py )
            _, val_acc, _ = evaluate(
                model_aug, val_loader, criterion, device, is_oracle=False)
            if val_acc > best_val:
                best_val = val_acc
                torch.save(model_aug.state_dict(), best_path)

        model_aug.load_state_dict(torch.load(best_path, map_location=device))

        for p in p_values:
            a_f, f_a_f, n_a_f, s_f = evaluate_adversarial(
                model_aug, test_loader, device, p, perturb_synthetic_flips, seed)
            flips_data[p]["acc"].append(a_f)
            flips_data[p]["f_acc"].append(f_a_f)
            flips_data[p]["n_acc"].append(n_a_f)
            flips_data[p]["sens"].append(s_f)

            a_e, f_a_e, n_a_e, s_e = evaluate_adversarial(
                model_aug, test_loader, device, p, perturb_synthetic_high_entropy, seed)
            ent_data[p]["acc"].append(a_e)
            ent_data[p]["f_acc"].append(f_a_e)
            ent_data[p]["n_acc"].append(n_a_e)
            ent_data[p]["sens"].append(s_e)

    res = {"flips": aggregate_p_metrics(
        flips_data, p_values), "entropy": aggregate_p_metrics(ent_data, p_values)}
    print(
        f"[deepsets_robust] Flips Acc:   {[round(x, 4) for x in res['flips']['mean']]}")
    return res


if __name__ == "__main__":
    p_values = [0.0, 0.1, 0.2, 0.5, 1.0]  # Διατηρούμε το 1.0 για το Entropy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth_res, cite_res = run_adversarial_evaluations(p_values)
    synth_res["deepsets_robust"] = mitigation_adversarial_training(
        p_values, device)

    with open("results/adversarial_results.json", "w") as f:
        json.dump({"p_values": p_values, "synthetic": synth_res,
                  "citeseer": cite_res}, f, indent=4)
