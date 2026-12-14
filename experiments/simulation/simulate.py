"""Generate one simulated dataset from the critical-transition (tipping) scenario used in the paper.

The latent system is the cusp normal form driven by a slowly accumulating risk load (Methods, Eqs 13-14); see
src/node_tc/simulate/tipping.py. The two-dimensional latent trajectories are mapped to D observed variables, with
individual offsets, measurement noise, irregular visits and whole-visit missingness.

Example (from the repository root):
    python experiments/simulation/simulate.py --data_dir data/example --obs_dim 10 --num_clusters 4 --noise_std 0.1 \
        --missing_rate 0.1 --num_time_interval 3 6 --time_max 10 --seed 1101 --no_timestamp
Output: <data_dir>/tipping/tipping_seed<seed>/ with observations.csv (one row per visit: id, t, x0..x{D-1}),
meta.csv (true cluster label and static covariates), true_latent.csv, scenario.json and args.json.
"""
import argparse
import inspect
import json
from datetime import datetime
from pathlib import Path

from node_tc.simulate import tipping
from node_tc.simulate._scenario import save_extras

SCENARIOS = {"tipping": tipping}   # critical transition: cusp normal form + slowly accumulating risk load


def main():
    parser = argparse.ArgumentParser(description="Simulate irregular multivariate trajectories with known clusters.")
    parser.add_argument("--mechanism", type=str, default="tipping", choices=list(SCENARIOS),
                        help="data-generating scenario")
    parser.add_argument("--data_dir", type=str, default="./data/simulate/", help="base output directory")
    parser.add_argument("--num_patients", type=int, default=1000)
    parser.add_argument("--num_clusters", type=int, default=3, help="true number of clusters")
    parser.add_argument("--obs_dim", type=int, default=10, help="number of observed variables D (>= 2)")
    parser.add_argument("--static_dim", type=int, default=3, help="number of static covariates")
    parser.add_argument("--missing_rate", type=float, default=0.1, help="probability that a planned visit is missing")
    parser.add_argument("--noise_std", type=float, default=0.1, help="measurement noise SD, in signal-SD units")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_time_interval", type=int, nargs=2, default=[4, 12],
                        help="number of planned visits drawn from [min, max)")
    parser.add_argument("--time_max", type=float, default=10.0)
    parser.add_argument("--no_timestamp", action="store_true",
                        help="save to <mechanism>_seed<seed>/ instead of a time-stamped folder")

    g = parser.add_argument_group("scenario options (scenario defaults are used when omitted)")
    g.add_argument("--delta", type=float, help="between-cluster difference in dynamics; 1 = default, 0 = identical")
    g.add_argument("--z0_spread", type=float, help="multiplier of initial-state heterogeneity; default 1")
    g.add_argument("--static_r2", type=float,
                   help="share of initial-state heterogeneity explained by static covariates; default 0.5")
    g.add_argument("--shift_std", type=float, help="SD of individual constant offsets (standardized units); default 0.05")
    g.add_argument("--param_cv", type=float, help="within-cluster coefficient of variation of rate parameters; default 0")
    g.add_argument("--missing_mode", choices=["visit", "variable"],
                   help="visit = whole visits missing (default); variable = each variable missing separately")
    g.add_argument("--no_standardize", action="store_true", help="do not standardize each variable")

    args = parser.parse_args()

    base_dir = Path(args.data_dir) / args.mechanism
    if args.no_timestamp:
        save_path = base_dir / f"{args.mechanism}_seed{args.seed}"
    else:
        save_path = base_dir / f"{args.mechanism}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_path.mkdir(parents=True, exist_ok=True)

    print(f">>> Simulating scenario '{args.mechanism}'...")
    fn = SCENARIOS[args.mechanism].simulate
    accepted = inspect.signature(fn).parameters
    knobs = ("delta", "z0_spread", "static_r2", "shift_std", "param_cv", "missing_mode")
    extra = {k: getattr(args, k) for k in knobs if getattr(args, k) is not None and k in accepted}
    if args.no_standardize:
        extra["standardize"] = False
    dataset, pool = fn(
        num_patients=args.num_patients,
        num_clusters=args.num_clusters,
        obs_dim=args.obs_dim,
        static_dim=args.static_dim,
        noise_std=args.noise_std,
        missing_rate=args.missing_rate,
        seed=args.seed,
        num_time_interval=tuple(args.num_time_interval),
        time_max=args.time_max,
        **extra,
    )

    dataset.to_csv(save_path)
    save_extras(dataset, pool, save_path)     # true_latent.csv, scenario.json
    with open(save_path / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print(f"Successfully simulated {len(dataset)} samples via '{args.mechanism}' mechanism.")
    print(f"Data saved to: {save_path}")


if __name__ == "__main__":
    main()
