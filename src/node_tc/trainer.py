from copy import deepcopy

import logging
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from .model import NODETC

logger = logging.getLogger(__name__)


def compute_entropy(probabilities: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    res = -torch.sum(probabilities * torch.log(probabilities + 1e-6), dim=1)
    if normalize:
        res = res / torch.log(
            torch.tensor(probabilities.shape[1], dtype=torch.float32, device=probabilities.device)
        )
    return res


class EMTrainer:
    def __init__(
        self,
        model: NODETC,
        loader: DataLoader,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        lr: float = 1e-2,
        num_epochs: int = 50,
        update_nn_params_epochs_every_round: int = 1,
        temp_start: float = 5.0,
        temp_end: float = 1.0,
        checkpoint: str = "min_loss",
    ):
        self.model = model
        self.checkpoint = checkpoint
        self.loader = loader
        self.device = device
        self.lr = lr
        self.num_epochs = num_epochs
        self.update_nn_params_epochs_every_round = update_nn_params_epochs_every_round
        self.temp_start = temp_start
        self.temp_end = temp_end
        self._current_temp = temp_start

        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self._obs_start: np.ndarray | None = None
        self._obs_end: np.ndarray | None = None

        # Temperature annealing: a high initial temperature smooths the membership weights and is lowered linearly
        # to temp_end, which avoids an early collapse onto few clusters.

    def find_observation_range(self) -> None:
        """
        Records the global min/max of each observed dimension over the loader,
        used by plot_vector_field to set the plotting range.

        """
        all_obs = []
        for batch in self.loader:
            x = batch["x"]         # (B, T, D)
            if "feature_mask" in batch:
                time_mask = batch["feature_mask"].bool().any(dim=-1)
            else:
                time_mask = batch["mask"].bool()
            valid = x[time_mask] # (N_valid, D)
            all_obs.append(valid.cpu().numpy())

        if not all_obs:
            return

        all_obs_np = np.concatenate(all_obs, axis=0)  # (N_total, D)
        self._obs_start = all_obs_np.min(axis=0)
        self._obs_end = all_obs_np.max(axis=0)

    def e_step(self, loader: DataLoader) -> dict[str, torch.Tensor]:
        self.model.eval()
        all_respon, all_ids, all_y = [], [], []

        with torch.no_grad():
            for batch in tqdm(loader, desc="E-Step", leave=False):
                batch = {
                    k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(self.device)
                    for k, v in batch.items()
                }
                llk = self.model.get_log_likelihoods(batch)

                # Temperature scaling: at high temperature the responsibilities are more uniform, avoiding early collapse
                joint_log_prob = (llk + self.model.log_prior) / self._current_temp
                log_marginal_prob = torch.logsumexp(joint_log_prob, dim=1, keepdim=True)
                respon = torch.exp(joint_log_prob - log_marginal_prob)

                all_respon.append(respon)
                all_ids.append(batch["id"])
                if "y" in batch:
                    all_y.append(batch["y"])

        responsibilities = torch.cat(all_respon, dim=0)
        u_ids = torch.cat(all_ids, dim=0)
        sort_idx = torch.argsort(u_ids)

        res = {"resp": responsibilities[sort_idx]}
        if all_y:
            res["y"] = torch.cat(all_y, dim=0)[sort_idx]

        return res

    def update_nn_params(self, loader: DataLoader, responsibilities: torch.Tensor) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in tqdm(loader, desc="M-Step(NN)", leave=False):
            batch = {
                k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(self.device)
                for k, v in batch.items()
            }
            llk = self.model.get_log_likelihoods(batch)

            ids = batch["id"].long()
            ids = torch.clamp(ids, 0, responsibilities.shape[0] - 1)
            target_resp = responsibilities[ids]

            # Detach the responsibilities so that no gradient flows back into the E step
            loss = self.model.compute_loss(target_resp.detach(), llk)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(loader)

    def update_pi_and_cov(self, loader: DataLoader, responsibilities: torch.Tensor) -> None:
        """
        M step: update the mixing proportions π and the observation variances σ² of each cluster.

        log_prior and log_vars are buffers of the model and are set here in closed form (equation (11)); they are not
        updated by gradients.
        """
        # Update π
        pi_new = responsibilities.mean(dim=0).to(self.device)
        self.model.log_prior.data = torch.log(pi_new + 1e-6)

        # Update σ²: weighted residual variance
        res_sum = torch.zeros_like(self.model.log_vars)  # (K, D)
        w_sum = torch.zeros_like(self.model.log_vars)  # (K, D)

        with torch.no_grad():
            for batch in tqdm(loader, desc="M-Step(Cov)", leave=False):
                batch = {
                    k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(self.device)
                    for k, v in batch.items()
                }

                residue = self.model.get_residue(batch)  # (B, K, T, D)
                if "feature_mask" in batch:
                    feature_mask = batch["feature_mask"]   # (B, T, D)
                else:
                    feature_mask = batch["mask"][..., None].expand_as(batch["x"])

                ids = batch["id"].long()
                ids = torch.clamp(ids, 0, responsibilities.shape[0] - 1)
                target_resp = responsibilities[ids].to(self.device)  # (B, K)

                # combined_w: (B, K, T) = resp per cluster × mask per time
                combined_w = target_resp[:, :, None, None] * feature_mask[:, None, :, :]

                # Weighted sum of squared residuals: (B,K,T,D) * (B,K,T,1) -> sum over (B, T) -> (K, D)
                res_sum += (residue.pow(2) * combined_w).sum(dim=(0, 2))
                w_sum += combined_w.sum(dim=(0, 2))

        new_var = res_sum / w_sum.clamp(min=1e-6)
        new_var = torch.clamp(new_var, min=1e-6, max=1e3)
        self.model.log_vars.data = torch.log(new_var)

    def train(self) -> list[dict]:
        # Observation range used by plot_vector_field
        self.find_observation_range()

        history = []
        best_loss = float("inf")
        best_state = None

        e_output = self.e_step(self.loader)
        resp = e_output["resp"]

        for epoch in tqdm(range(self.num_epochs), desc="Training"):
            # Linear annealing from temp_start to temp_end
            progress = epoch / max(self.num_epochs - 1, 1)
            self._current_temp = self.temp_start + (self.temp_end - self.temp_start) * progress

            # Reset the clamp warning every epoch, so that model.py does not repeat it
            self.model._clamp_warned = set()
            self.update_pi_and_cov(self.loader, resp)

            epoch_loss = 0.0
            for _ in range(self.update_nn_params_epochs_every_round):
                epoch_loss = self.update_nn_params(self.loader, resp)

            e_output = self.e_step(self.loader)
            resp = e_output["resp"]

            metrics = {"epoch": epoch + 1, "loss": epoch_loss}
            metrics["entropy"] = compute_entropy(resp).mean().item()

            if "y" in e_output:   # true labels (simulated data): recorded for monitoring only
                true_y = e_output["y"].cpu().numpy()
                pred_y = resp.argmax(dim=1).cpu().numpy()
                metrics["ari"] = adjusted_rand_score(true_y, pred_y)
                metrics["nmi"] = normalized_mutual_info_score(true_y, pred_y)

            if self.checkpoint == "min_loss" and epoch_loss < best_loss:
                best_loss = epoch_loss
                best_state = deepcopy(self.model.state_dict())

            metrics["temp"] = self._current_temp
            log_str = (
                f"Epoch {epoch+1:02d} | Loss: {metrics['loss']:.4f} "
                f"| Entropy: {metrics['entropy']:.4f} "
                f"| Temp: {self._current_temp:.3f}"
            )
            if "ari" in metrics:
                log_str += f" | ARI: {metrics['ari']:.4f} | NMI: {metrics['nmi']:.4f}"
            tqdm.write(log_str)

            history.append(metrics)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored the parameters of the epoch with the lowest training loss.")

        print("\nTraining completed.")
        return history

    def plot_vector_field(self) -> Figure:
        """
        Plots the ODE vector field of each cluster in the first two observed dimensions.
        Uses _obs_start/_obs_end set by find_observation_range().
        """
        if self._obs_start is None or self._obs_end is None:
            raise RuntimeError("Call find_observation_range() before plot_vector_field().")

        obs_dim = self.model.obs_dim
        x_min, x_max = float(self._obs_start[0]), float(self._obs_end[0])
        y_min, y_max = float(self._obs_start[1]), float(self._obs_end[1])

        xs = np.linspace(x_min, x_max, 12)
        ys = np.linspace(y_min, y_max, 12)
        XX, YY = np.meshgrid(xs, ys)
        grid_pts = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (N, 2)

        K = self.model.num_clusters
        fig, axes = plt.subplots(1, K, figsize=(4 * K, 4), squeeze=False)

        self.model.eval()
        with torch.no_grad():
            for k in range(K):
                func = self.model.ode_funcs[k]
                # Remaining dimensions set to 0
                z_grid = torch.zeros(grid_pts.shape[0], obs_dim, device=self.device)
                z_grid[:, :2] = torch.tensor(grid_pts, dtype=torch.float32, device=self.device)

                dz = func(torch.tensor(0.0, device=self.device), z_grid).cpu().numpy()
                U = dz[:, 0].reshape(XX.shape)
                V = dz[:, 1].reshape(YY.shape)

                ax = axes[0][k]
                ax.streamplot(xs, ys, U, V, density=1.2, linewidth=0.8)
                ax.set_title(f"Cluster {k}")
                ax.set_xlabel("x₀")
                ax.set_ylabel("x₁")

        fig.tight_layout()
        return fig
