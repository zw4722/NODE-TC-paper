from typing import Type, Literal

import logging
import torch
import torch.nn as nn
import torchode as to

logger = logging.getLogger(__name__)


class MLP(nn.Module):
    def __init__(
        self,
        inpt_dim: int,
        oupt_dim: int = 1,
        hiddens: list[int] = [64, 64],
        activation: Type[nn.Module] = nn.Tanh,
        bn: bool = False,
        dropout: float = 0.0,
    ):
        super(MLP, self).__init__()

        net = []
        for i, o in zip([inpt_dim] + hiddens[:-1], hiddens):
            net.append(nn.Linear(i, o))
            if bn:
                net.append(nn.BatchNorm1d(o))
            net.append(activation())
            if dropout > 0:
                net.append(nn.Dropout(dropout))
        net.append(nn.Linear(hiddens[-1], oupt_dim))
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ODEFunc(nn.Module):
    def __init__(
        self,
        inpt_dim: int,
        oupt_dim: int = 1,
        hiddens: list[int] = [64, 64],
        activation: Type[nn.Module] = nn.Tanh,
        bn: bool = False,
        dropout: float = 0.0,
        autonomous: bool = True,
    ):
        super(ODEFunc, self).__init__()

        self.autonomous = autonomous
        self.net = MLP(
            inpt_dim if self.autonomous else inpt_dim + 1,
            oupt_dim,
            hiddens,
            activation,
            bn,
            dropout,
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.autonomous:
            return self.net(z)
        return self.net(torch.cat([z, t.unsqueeze(1)], dim=1))


# ── Encoder variants ──────────────────────────────────────────────────────────────

class MLPEncoder(nn.Module):
    """
    Multi-layer MLP map: x -> MLP -> z.
    Learns a non-linear representation of the input.
    """
    def __init__(
        self,
        obs_dim: int,
        static_dim: int,
        latent_dim: int,
        hiddens: list[int] = [64, 64],
        activation: Type[nn.Module] = nn.Tanh,
        bn: bool = False,
        dropout: float = 0.0,
        l1_lambda: float = 0.0,  # ignored; kept for a common interface
        **kwargs,
    ):
        super().__init__()
        self.net = MLP(
            obs_dim + static_dim,
            latent_dim,
            hiddens=hiddens,
            activation=activation,
            bn=bn,
            dropout=dropout,
        )

    def forward(self, first_obs: torch.Tensor, static_vars: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([first_obs, static_vars], dim=1))

    def get_l1_penalty(self) -> torch.Tensor:
        return torch.tensor(0.0)


class DenseLinearEncoder(nn.Module):
    """
    Single linear map without sparsity penalty: x -> Wx -> z.
    Linear dimension reduction, a neural-network analogue of PCA.
    """
    def __init__(
        self,
        obs_dim: int,
        static_dim: int,
        latent_dim: int,
        l1_lambda: float = 0.0,  # ignored; kept for a common interface
        **kwargs,
    ):
        super().__init__()
        self.linear = nn.Linear(obs_dim + static_dim, latent_dim, bias=True)

    def forward(self, first_obs: torch.Tensor, static_vars: torch.Tensor) -> torch.Tensor:
        x = torch.cat([first_obs, static_vars], dim=1)
        return self.linear(x)

    def get_l1_penalty(self) -> torch.Tensor:
        return torch.tensor(0.0)


class SparseLinearEncoder(nn.Module):
    """
    Single linear map with an L1 sparsity penalty: x -> Wx -> z.
    Analogous to sparse PCA: with sparse weights each latent dimension
    is a sparse linear combination of the input variables.
    """
    def __init__(
        self,
        obs_dim: int,
        static_dim: int,
        latent_dim: int,
        l1_lambda: float = 1e-3,
        **kwargs,
    ):
        super().__init__()
        self.linear = nn.Linear(obs_dim + static_dim, latent_dim, bias=True)
        self.l1_lambda = l1_lambda

    def forward(self, first_obs: torch.Tensor, static_vars: torch.Tensor) -> torch.Tensor:
        x = torch.cat([first_obs, static_vars], dim=1)
        return self.linear(x)

    def get_l1_penalty(self) -> torch.Tensor:
        """L1 norm of the weight matrix, added to the M-step loss as a sparsity penalty."""
        return self.l1_lambda * self.linear.weight.abs().sum()


# encoder_type string -> class
ENCODER_REGISTRY: dict[str, type] = {
    "mlp": MLPEncoder,
    "linear": DenseLinearEncoder,
    "sparse_linear": SparseLinearEncoder,
}


class NODETC(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        latent_dim: int,
        static_dim: int,
        num_clusters: int,
        hiddens: list[int] = [64, 64],
        activation: Type[nn.Module] = nn.Tanh,
        bn: bool = False,
        dropout: float = 0.0,
        autonomous: bool = True,
        adjoint: bool = True,
        init_state_encoder: bool = False,
        encoder_type: Literal["mlp", "linear", "sparse_linear"] = "mlp",
        l1_lambda: float = 1e-3,
        method: str | None = None,
        options: dict | None = None,
    ):
        super(NODETC, self).__init__()

        self.num_clusters = num_clusters
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.adjoint = adjoint
        self.init_state_encoder = init_state_encoder
        self.encoder_type = encoder_type
        self.method = method
        self.options = options or {}

        self.rtol = self.options.get("rtol", 1e-2)
        self.atol = self.options.get("atol", 1e-4)

        # reset every epoch, so the clamp warning is printed at most once per epoch
        self._clamp_warned: set[int] = set()

        self.ode_funcs = nn.ModuleList(
            [
                ODEFunc(
                    latent_dim, latent_dim, hiddens, activation, bn, dropout, autonomous
                )
                for _ in range(num_clusters)
            ]
        )

        if self.init_state_encoder:
            encoder_cls = ENCODER_REGISTRY[encoder_type]
            self.encoder = encoder_cls(
                obs_dim=obs_dim,
                static_dim=static_dim,
                latent_dim=latent_dim,
                hiddens=hiddens,
                activation=activation,
                bn=bn,
                dropout=dropout,
                l1_lambda=l1_lambda,
            )
        else:
            self.init_state = nn.Parameter(torch.randn(latent_dim))

        self.decoder = (
            nn.Linear(latent_dim, obs_dim)
            if obs_dim != latent_dim
            else nn.Identity()
        )

        self.register_buffer("log_prior", torch.log_softmax(torch.zeros(num_clusters), dim=0))

        # log_vars: buffer, updated only by the closed-form M step, not by gradients
        self.register_buffer("log_vars", torch.zeros(num_clusters, obs_dim))

    def get_encoder_l1_penalty(self) -> torch.Tensor:
        """L1 penalty of the encoder (non-zero only for sparse_linear)."""
        if self.init_state_encoder and hasattr(self.encoder, "get_l1_penalty"):
            return self.encoder.get_l1_penalty()
        return torch.tensor(0.0, device=self.log_prior.device)

    def solve_ivp(self, k: int, z0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        func = self.ode_funcs[k]
        term = to.ODETerm(func)

        step_method = to.Tsit5(term=term)
        controller = to.IntegralController(atol=self.atol, rtol=self.rtol, term=term)

        solver = (
            to.BacksolveAdjoint(step_method, controller)
            if self.adjoint
            else to.AutoDiffAdjoint(step_method, controller)
        )

        t_eval = t.unsqueeze(0).repeat(z0.shape[0], 1) if t.ndim == 1 else t

        sol = solver.solve(to.InitialValueProblem(y0=z0, t_eval=t_eval))
        pred_z = sol.ys

        # guard against blow-up of the ODE solution; warn once per cluster and epoch
        if (pred_z.abs() > 49).any() and k not in self._clamp_warned:
            logger.warning(f"solve_ivp cluster {k}: output near clamp boundary, ODE may be diverging.")
            self._clamp_warned.add(k)
        pred_z = torch.clamp(pred_z, -50.0, 50.0)

        return pred_z

    def forward(self, patient_data: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        t = patient_data["t"]
        obs = patient_data["x"]

        if self.init_state_encoder:
            z0 = self.encoder(obs[:, 0], patient_data["z"])
        else:
            z0 = self.init_state.repeat(obs.shape[0], 1)

        preds = []
        for k in range(self.num_clusters):
            pred = self.decoder(self.solve_ivp(k, z0, t))
            preds.append(pred)

        return preds

    def get_log_likelihoods(self, patient_data: dict[str, torch.Tensor]) -> torch.Tensor:
        obs = patient_data["x"]
        if "feature_mask" in patient_data:
            mask = patient_data["feature_mask"]
        else:
            mask = patient_data["mask"][..., None]
        preds = self.forward(patient_data)

        log_likelihoods_k = []
        for k, pred_obs in enumerate(preds):
            scale = torch.exp(0.5 * self.log_vars[k])
            dist = torch.distributions.Normal(loc=pred_obs, scale=scale)
            log_p = dist.log_prob(obs)
            log_p = log_p * mask
            log_p = log_p.sum(dim=(1, 2))
            log_likelihoods_k.append(log_p)

        return torch.stack(log_likelihoods_k, dim=1)

    def get_residue(self, patient_data: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Raw prediction residuals of each cluster (the mask is not applied here).
        The caller (update_pi_and_cov) applies the mask through combined_w.

        Returns:
            residue: (B, K, T, D)
        """
        obs = patient_data["x"]
        preds = self.forward(patient_data)
        pred_stack = torch.stack(preds, dim=1)
        return obs.unsqueeze(1) - pred_stack

    def compute_loss(
        self,
        responsibilities: torch.Tensor,
        log_likelihoods: torch.Tensor,
    ) -> torch.Tensor:
        """M-step loss (negative Q function) plus the encoder L1 penalty."""
        loss = -(responsibilities * log_likelihoods).sum(dim=1).mean()
        loss = loss + self.get_encoder_l1_penalty()
        return loss
