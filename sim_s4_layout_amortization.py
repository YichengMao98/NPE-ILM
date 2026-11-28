import os
import sys

if "mcmc" in sys.argv:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import contextlib
import io
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BASE_FILE_DIR = Path(__file__).resolve().parent
ARC_ROOT = Path(os.environ.get("ILM_LOCAL_ROOT", BASE_FILE_DIR / "output")).expanduser().resolve()
STRICT_ROOT = Path(os.environ.get("ILM_STRICT_ROOT", ARC_ROOT / "strict")).expanduser().resolve()
OUT_DIR = ARC_ROOT / "layout_amortization" / "full"
DATA_DIR = OUT_DIR / "data"
MCMC_DIR = OUT_DIR / "mcmc"

N_CPUS = max(1, int(os.environ.get("ILM_N_CPUS", os.cpu_count() or 1)))

SCENARIO = "full"
REGION_SIDE = 100.0
I0 = 3
IP_FIXED = 3
T_NORM = 60.0
M_NORM = 700.0

BETA_SHAPE = 6.0
BETA_SCALE = 1.0 / 4.0
R0_SHAPE = 10.0
R0_SCALE = 1.0 / 4.0

LUT_N_BETAS = 600
LUT_BETA_MIN = 0.2
LUT_BETA_MAX = 4.0

M_RANGE = (300, 700)
T_RANGE = (20, 60)
N_PAD = M_RANGE[1]
TRAIN_SIM_SEED = 7300
TEST_SIM_SEED = 7301

N_TRAIN = 20_000
N_TEST = 1_000
N_POST = 3_000
N_MCMC_OBS = 50
DEFAULT_SEEDS = (1, 2, 3, 4, 5)

MCMC_N_CHAINS = 4
MCMC_N_ITER = 100_000
MCMC_N_BURNIN = 20_000
MCMC_STORE_THIN = 10
MCMC_DRAWS_PER_CHAIN = 750
RHAT_THRESHOLD = 1.01
ESS_MIN = 400
MCMC_SEED = 1234

PAD_FLAG, UNINF_FLAG = -2, -1


def log_dist_matrix(pos):
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    out = np.zeros_like(dist)
    mask = dist > 0
    out[mask] = np.log(dist[mask])
    return out


def seed_log_dist(pos, seed_idx):
    diff = pos[seed_idx][:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    ld = np.full_like(dist, np.inf)
    mask = dist > 0
    ld[mask] = np.log(dist[mask])
    for k, s in enumerate(seed_idx):
        ld[k, s] = np.inf
    return ld


def seed_rowsum(betas, ld_seed):
    betas = np.atleast_1d(np.asarray(betas, dtype=np.float64))
    out = np.empty(betas.shape[0], dtype=np.float64)
    for s in range(0, betas.shape[0], 500):
        e = min(s + 500, betas.shape[0])
        out[s:e] = np.exp(-betas[s:e, None, None] * ld_seed[None, :, :]).sum(axis=2).mean(axis=1)
    return out


def simulate_epidemic(log_dist, alpha, beta, seed_idx, T_len, rng):
    n = log_dist.shape[0]
    W = np.exp(-beta * log_dist)
    np.fill_diagonal(W, 0.0)
    inf_t = np.full(n, UNINF_FLAG, dtype=np.int32)
    inf_t[seed_idx] = 0
    for t in range(T_len):
        infectious = (inf_t >= 0) & ((t - inf_t) < IP_FIXED)
        susceptible = inf_t < 0
        if not infectious.any():
            break
        p = np.clip(1.0 - np.exp(-alpha * (W @ infectious.astype(np.float64))), 0.0, 1.0)
        p[~susceptible] = 0.0
        new = (rng.random(n) < p) & susceptible
        inf_t[new] = t + 1
    return inf_t


def _simulate_one(args):
    base_seed, i = args
    rng = np.random.default_rng([base_seed, i])
    M = int(rng.integers(M_RANGE[0], M_RANGE[1] + 1))
    T_len = int(rng.integers(T_RANGE[0], T_RANGE[1] + 1))
    pos = rng.uniform(0.0, REGION_SIDE, size=(M, 2))
    seed_idx = np.sort(rng.choice(M, size=I0, replace=False))
    beta = float(rng.gamma(BETA_SHAPE, BETA_SCALE))
    r0 = float(rng.gamma(R0_SHAPE, R0_SCALE))
    sr = float(seed_rowsum(beta, seed_log_dist(pos, seed_idx))[0])
    alpha = r0 / (IP_FIXED * sr)
    inf_t = simulate_epidemic(log_dist_matrix(pos), alpha, beta, seed_idx, T_len, rng)
    pos_pad = np.zeros((N_PAD, 2), dtype=np.float32)
    pos_pad[:M] = pos
    inf_pad = np.full(N_PAD, PAD_FLAG, dtype=np.int16)
    inf_pad[:M] = inf_t
    return r0, beta, alpha, M, T_len, pos_pad, inf_pad, seed_idx


def simulate_set(n, base_seed):
    t0 = time.perf_counter()
    jobs = [(base_seed, i) for i in range(n)]
    with Pool(processes=N_CPUS) as pool:
        res = pool.map(_simulate_one, jobs, chunksize=max(1, n // (8 * N_CPUS)))
    out = {
        "theta": np.array([[r[0], r[1]] for r in res], dtype=np.float32),
        "alpha": np.array([r[2] for r in res], dtype=np.float64),
        "M": np.array([r[3] for r in res], dtype=np.int32),
        "T": np.array([r[4] for r in res], dtype=np.int32),
        "pos": np.stack([r[5] for r in res]),
        "inf": np.stack([r[6] for r in res]),
        "seed_idx": np.stack([r[7] for r in res]).astype(np.int32),
    }
    print(f"  {n} simulations in {time.perf_counter() - t0:.0f}s", flush=True)
    return out


def save_set(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, param_names=np.array(["r0", "beta"], dtype=object), **d)


def load_set(path):
    dat = np.load(path, allow_pickle=True)
    return {k: dat[k] for k in ("theta", "alpha", "M", "T", "pos", "inf", "seed_idx")}


def pack_x(d):
    inf = d["inf"].astype(np.float32)
    present = (d["inf"] != PAD_FLAG).astype(np.float32)
    obs = (d["inf"] >= 0).astype(np.float32)
    day = np.where(d["inf"] >= 0, inf / T_NORM, 0.0).astype(np.float32)
    pos = (d["pos"] / REGION_SIDE).astype(np.float32)
    nodes = np.stack([present, obs, day, pos[..., 0], pos[..., 1]], axis=-1)
    glob = np.stack([d["T"] / T_NORM, d["M"] / M_NORM], axis=1).astype(np.float32)
    return np.concatenate([nodes.reshape(nodes.shape[0], -1), glob], axis=1)


def stage_simulate():
    print(f"simulating train (n={N_TRAIN})", flush=True)
    tr = simulate_set(N_TRAIN, TRAIN_SIM_SEED)
    save_set(DATA_DIR / "train.npz", tr)
    print(f"simulating new-layout test set (n={N_TEST})", flush=True)
    te = simulate_set(N_TEST, TEST_SIM_SEED)
    save_set(DATA_DIR / "test_new.npz", te)
    for name, d in (("train", tr), ("test_new", te)):
        ar = (d["inf"] >= 0).sum(1) / d["M"]
        print(f"  {name}: M=[{d['M'].min()}, {d['M'].max()}]  T=[{d['T'].min()}, {d['T'].max()}]  "
              f"AR median={np.median(ar):.1%}  AR range=[{ar.min():.1%}, {ar.max():.1%}]")


def build_torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BatchedWeightedSAGELayer(nn.Module):
        def __init__(self, d_in, d_out, dropout=0.0):
            super().__init__()
            self.ls = nn.Linear(d_in, d_out, bias=False)
            self.ln = nn.Linear(d_in, d_out, bias=False)
            self.b = nn.Parameter(torch.zeros(d_out))
            self.lam_param = nn.Parameter(torch.tensor(0.0))
            self.nm = nn.LayerNorm(d_out)
            self.dr = nn.Dropout(dropout)

        def forward(self, h, idx, log_d):
            w = torch.softmax(-self.lam_param * log_d, dim=2)
            bidx = torch.arange(h.shape[0], device=h.device)[:, None, None]
            agg = (h[bidx, idx] * w[..., None]).sum(2)
            return self.dr(F.relu(self.nm(self.ls(h) + self.ln(agg) + self.b)))

    class AmortizedWeightedGNN(nn.Module):
        def __init__(self, n_nodes, emb_dim=32, hidden=64, n_layers=3, k=5, dropout=0.05):
            super().__init__()
            self.n_nodes = int(n_nodes)
            self.k = int(k)
            self.enc = nn.Linear(6, hidden)
            self.lyrs = nn.ModuleList([BatchedWeightedSAGELayer(hidden, hidden, dropout) for _ in range(n_layers)])
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, emb_dim),
            )

        def forward(self, x):
            B, M = x.shape[0], self.n_nodes
            nodes = x[:, : M * 5].reshape(B, M, 5)
            glob = x[:, M * 5:]
            mask = nodes[..., 0] > 0.5
            pos = nodes[..., 3:5]
            feats = torch.cat([nodes[..., 1:5], glob[:, None, :].expand(B, M, glob.shape[1])], dim=-1)

            d = torch.cdist(pos, pos)
            eye = torch.eye(M, dtype=torch.bool, device=x.device)[None]
            d = d.masked_fill(eye | ~mask[:, None, :], float("inf"))
            dk, idx = torch.topk(d, self.k, dim=2, largest=False)
            dk = dk.clamp(min=1e-6)
            med = dk.masked_fill(~mask[..., None], float("nan")).reshape(B, -1).nanmedian(dim=1).values
            log_d = torch.log(dk / med[:, None, None]).masked_fill(~mask[..., None], 0.0)

            h = F.relu(self.enc(feats))
            for layer in self.lyrs:
                h = layer(h, idx, log_d)
            m = mask[..., None].float()
            return self.head((h * m).sum(1) / m.sum(1).clamp(min=1.0))

        def lambdas(self):
            return [float(layer.lam_param.detach().cpu()) for layer in self.lyrs]

    return AmortizedWeightedGNN


def gnn_hparams(seed):
    from sim_03_tune_npe import FIXED_HPARAMS

    with open(STRICT_ROOT / SCENARIO / "best_hparams.json") as f:
        best = json.load(f)["gnn"]["best_config"]
    return {
        **FIXED_HPARAMS,
        "seed": int(seed),
        "learning_rate": float(best["learning_rate"]),
        "num_transforms": int(best["num_transforms"]),
        "emb_dim": int(best["emb_dim"]),
        "gnn_hidden": int(best["gnn_hidden"]),
        "gnn_layers": int(best["gnn_layers"]),
        "gnn_k": int(best["gnn_k"]),
        "hidden_features": int(best.get("hidden_features", 64)),
    }


def make_prior(device):
    import torch
    from torch.distributions import Gamma, Independent

    conc = torch.tensor([R0_SHAPE, BETA_SHAPE], dtype=torch.float32, device=device)
    rate = torch.tensor([1.0 / R0_SCALE, 1.0 / BETA_SCALE], dtype=torch.float32, device=device)
    return Independent(Gamma(conc, rate), 1)


def sample_posterior(posterior, x, d, device, seed):
    import torch
    from sim_03_tune_npe import set_seed

    set_seed(seed)
    n = x.shape[0]
    out = np.empty((n, N_POST, 3), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(n):
        xo = torch.tensor(x[i:i + 1], dtype=torch.float32, device=device)
        s = posterior.sample((N_POST,), x=xo, show_progress_bars=False).detach().cpu().numpy().astype(np.float64)
        M = int(d["M"][i])
        sr = seed_rowsum(s[:, 1], seed_log_dist(d["pos"][i, :M].astype(np.float64), d["seed_idx"][i]))
        out[i, :, 0] = s[:, 0] / (IP_FIXED * sr)
        out[i, :, 1] = s[:, 1]
        out[i, :, 2] = s[:, 0]
        if (i + 1) % 200 == 0:
            el = time.perf_counter() - t0
            print(f"    {i + 1}/{n}  {el:.0f}s  ({el / (i + 1) * 1000:.1f} ms/obs)", flush=True)
    return out, (time.perf_counter() - t0) / n * 1000


def stage_train(seeds):
    import torch
    from sbi.inference import SNPE
    from sbi.utils.get_nn_models import posterior_nn
    from sim_03_tune_npe import DEVICE, set_seed

    AmortizedWeightedGNN = build_torch_modules()
    tr = load_set(DATA_DIR / "train.npz")
    x_tr, th_tr = pack_x(tr), tr["theta"]
    te = load_set(DATA_DIR / "test_new.npz")
    x_te = pack_x(te)
    prior = make_prior(DEVICE)

    for seed in seeds:
        hps = gnn_hparams(seed)
        out = OUT_DIR / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"\nseed={seed}  n_train={len(th_tr)}  device={DEVICE}  hps={hps}", flush=True)

        set_seed(seed)
        emb = AmortizedWeightedGNN(N_PAD, emb_dim=hps["emb_dim"], hidden=hps["gnn_hidden"],
                                   n_layers=hps["gnn_layers"], k=hps["gnn_k"], dropout=hps["dropout"]).to(DEVICE)
        de_fn = posterior_nn(model=hps["flow_model"], embedding_net=emb, hidden_features=hps["hidden_features"],
                             num_transforms=hps["num_transforms"], z_score_x="none")
        inf = SNPE(prior=prior, density_estimator=de_fn, device=DEVICE)
        inf.append_simulations(torch.tensor(th_tr, dtype=torch.float32, device=DEVICE),
                               torch.tensor(x_tr, dtype=torch.float32, device=DEVICE))
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            de = inf.train(max_num_epochs=hps["max_num_epochs"], training_batch_size=hps["batch_size"],
                           learning_rate=hps["learning_rate"], validation_fraction=hps["validation_fraction"],
                           stop_after_epochs=hps["stop_after_epochs"], show_train_summary=False)
        train_sec = time.perf_counter() - t0
        vl = list(inf.summary.get("validation_log_probs", []))
        if not vl and inf.summary.get("validation_loss"):
            vl = [-float(v) for v in inf.summary["validation_loss"]]
        print(f"  trained: epochs={len(vl)}  best_epoch={int(np.argmax(vl)) if vl else -1}  {train_sec:.0f}s", flush=True)
        torch.save(de.state_dict(), out / "density_estimator_state.pt")
        posterior = inf.build_posterior(de)

        meta = {
            "seed": int(seed), "param_names": ["alpha", "beta", "r0"],
            "target": ["r0", "beta"], "n_train": int(len(th_tr)), "n_pad": N_PAD, "n_post_samples": N_POST,
            "learned_lambda_per_layer": emb.lambdas(), "hparams": hps,
            "training": {"train_sec": train_sec, "epochs_run": len(vl),
                         "best_epoch": int(np.argmax(vl)) if vl else -1,
                         "best_val_lp": float(np.max(vl)) if vl else float("nan")},
        }
        print(f"  inference on new-layout test set (n={x_te.shape[0]})", flush=True)
        samp, meta["ms_per_obs"] = sample_posterior(posterior, x_te, te, DEVICE, seed)
        np.savez_compressed(out / "posterior_new.npz", samples=samp,
                            param_names=np.array(["alpha", "beta", "r0"], dtype=object))
        with open(out / "run_meta.json", "w") as f:
            json.dump(meta, f, indent=2)


def mcmc_obs_idx(n_test):
    rng = np.random.default_rng(MCMC_SEED)
    return np.sort(rng.choice(n_test, size=min(N_MCMC_OBS, n_test), replace=False))


def _mcmc_chain(args):
    T_len, inner = args
    import sim_05_mcmc_da as m

    m.T = int(T_len)
    return m.run_chain(inner)


def stage_mcmc_one(obs_i, n_chains, n_iter, n_burnin):
    import sim_05_mcmc_da as m

    d = load_set(DATA_DIR / "test_new.npz")
    obs_id = int(mcmc_obs_idx(len(d["theta"]))[obs_i])
    M, T_len = int(d["M"][obs_id]), int(d["T"][obs_id])
    pos = d["pos"][obs_id, :M].astype(np.float64)
    seed_idx = d["seed_idx"][obs_id].astype(np.int64)
    z_obs = d["inf"][obs_id, :M].astype(np.int64)
    log_dist = log_dist_matrix(pos)
    lut_b = np.linspace(LUT_BETA_MIN, LUT_BETA_MAX, LUT_N_BETAS)
    lut_sr = seed_rowsum(lut_b, seed_log_dist(pos, seed_idx))
    true = np.array([d["alpha"][obs_id], d["theta"][obs_id, 1], d["theta"][obs_id, 0]])
    print(f"MCMC obs_i={obs_i} obs_id={obs_id}  M={M}  T={T_len}  n_inf={int((z_obs >= 0).sum())}  "
          f"true alpha={true[0]:.4f} beta={true[1]:.4f} r0={true[2]:.3f}", flush=True)

    rng = np.random.default_rng(MCMC_SEED + obs_id * 100 + 7)
    jobs = [(T_len, (SCENARIO, c, n_chains, z_obs, seed_idx, log_dist, lut_b, lut_sr, n_iter, n_burnin, 0,
                     int(rng.integers(1, 10**9)))) for c in range(n_chains)]
    w0 = time.perf_counter()
    with Pool(processes=max(1, min(n_chains, N_CPUS))) as pool:
        res = pool.map(_mcmc_chain, jobs)
    wall = time.perf_counter() - w0

    samples = np.stack([r["samples"] for r in res])
    loglik = np.stack([r["loglik"] for r in res])
    diag = {p: m.chain_diagnostics(samples[:, :, j]) for j, p in enumerate(("alpha", "beta"))}
    diag["loglik"] = m.chain_diagnostics(loglik)
    converged = all(v["rhat_rank"] < RHAT_THRESHOLD and v["ess_bulk"] > ESS_MIN and v["ess_tail"] > ESS_MIN
                    for v in diag.values())
    MCMC_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MCMC_DIR / f"obs_{obs_i:03d}.npz", samples=samples[:, ::MCMC_STORE_THIN].astype(np.float32),
                        theta=true.astype(np.float32), obs_id=np.int32(obs_id))
    with open(MCMC_DIR / f"obs_{obs_i:03d}_meta.json", "w") as f:
        json.dump({"obs_i": obs_i, "obs_id": obs_id, "M": M, "T": T_len,
                   "n_chains": n_chains, "n_iter": n_iter, "n_burnin": n_burnin, "store_thin": MCMC_STORE_THIN,
                   "wall_sec": wall, "cpu_sec": float(sum(r["cpu_sec"] for r in res)),
                   "acceptance": [r["acceptance"] for r in res], "diagnostics": diag,
                   "criterion": {"rhat_lt": RHAT_THRESHOLD, "ess_bulk_gt": ESS_MIN, "ess_tail_gt": ESS_MIN},
                   "converged": bool(converged)}, f, indent=2)
    print(f"  wall={wall:.0f}s  converged={converged}  " +
          "  ".join(f"{k}: R-hat={v['rhat_rank']:.3f} ESS={v['ess_bulk']:.0f}" for k, v in diag.items()), flush=True)


def stage_mcmc_aggregate():
    out = MCMC_DIR
    d = load_set(DATA_DIR / "test_new.npz")
    n_obs = len(mcmc_obs_idx(len(d["theta"])))
    missing = [i for i in range(n_obs) if not (out / f"obs_{i:03d}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} MCMC observation(s) missing in {out}: {missing}")
    samples, thetas, obs_idx, conv, wall = [], [], [], [], []
    for i in range(n_obs):
        z = np.load(out / f"obs_{i:03d}.npz")
        with open(out / f"obs_{i:03d}_meta.json") as f:
            meta = json.load(f)
        raw = z["samples"].astype(np.float64)
        pick = np.unique(np.linspace(0, raw.shape[1] - 1, min(MCMC_DRAWS_PER_CHAIN, raw.shape[1])).round().astype(int))
        raw = raw[:, pick]
        oid, M = int(z["obs_id"]), int(d["M"][int(z["obs_id"])])
        ld_seed = seed_log_dist(d["pos"][oid, :M].astype(np.float64), d["seed_idx"][oid])
        sr = seed_rowsum(raw[..., 1].ravel(), ld_seed).reshape(raw.shape[:2])
        r0 = raw[..., 0] * IP_FIXED * sr
        samples.append(np.concatenate([raw, r0[..., None]], axis=-1).astype(np.float32))
        thetas.append(z["theta"])
        obs_idx.append(int(z["obs_id"]))
        conv.append(bool(meta["converged"]))
        wall.append(meta["wall_sec"])
    np.savez_compressed(out / "mcmc_samples.npz", samples=np.stack(samples), theta=np.stack(thetas),
                        obs_idx=np.array(obs_idx, dtype=np.int32), converged=np.array(conv),
                        param_names=np.array(["alpha", "beta", "r0"], dtype=object))
    print(f"aggregated {n_obs} MCMC runs: converged {sum(conv)}/{n_obs}, "
          f"mean wall {np.mean(wall):.0f}s per epidemic")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["simulate", "train", "mcmc"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--obs_i", type=int, default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--n_chains", type=int, default=MCMC_N_CHAINS)
    parser.add_argument("--n_iter", type=int, default=MCMC_N_ITER)
    parser.add_argument("--n_burnin", type=int, default=MCMC_N_BURNIN)
    args = parser.parse_args()

    if args.stage == "simulate":
        stage_simulate()
    elif args.stage == "train":
        stage_train(args.seeds)
    elif args.aggregate:
        stage_mcmc_aggregate()
    elif args.obs_i is None:
        parser.error("--obs_i is required unless --aggregate is given")
    else:
        stage_mcmc_one(args.obs_i, args.n_chains, args.n_iter, args.n_burnin)


if __name__ == "__main__":
    main()
