"""Official TabM with a sklearn-like interface and no loader/split of its own.

Uses https://github.com/yandex-research/tabm, distributed as tabm==0.0.3.
All members contribute separate losses; inference batches avoid panel-size RAM spikes.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import copy
import json
import time

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tabm_settings(config=None, quick=False):
    config = config or {}
    defaults = json.loads((Path(__file__).resolve().parents[2] / "configs/tabm_shared.json").read_text(encoding="utf-8"))
    settings = {**defaults, **config.get("tabm", {})}
    if quick:
        settings["candidates"] = [{**settings["candidates"][0], "max_epochs": 2, "patience": 2, "k": 4, "width": 32}]
    return settings


@contextmanager
def torch_runtime(threads):
    import torch
    previous = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        if previous != threads:
            torch.set_num_threads(previous)


class OfficialTabMRegressor:
    def __init__(self, params, seed=317, threads=2, device="cpu", predict_batch_size=2048):
        self.params = dict(params)
        self.seed, self.threads, self.device = seed, threads, device
        self.predict_batch_size = predict_batch_size

    def _make_network(self):
        import tabm
        factory = getattr(tabm, "TabM", None) or getattr(tabm, "Model")
        return factory.make(n_num_features=self.transformed_features_, d_out=1, k=int(self.params["k"]),
                            d_block=int(self.params["width"]), n_blocks=int(self.params["blocks"]),
                            dropout=float(self.params["dropout"]), arch_type="tabm")

    def _transform(self, frame):
        if list(frame.columns) != self.feature_names_in_:
            raise ValueError("TabM input feature names/order differ from the shared training contract")
        return np.clip(self.preprocessor_.transform(frame), -8, 8).astype(np.float32)

    def _decode(self, members):
        values = members * self.target_std_ + self.target_mean_
        if self.params.get("target", "log1p") == "log1p":
            values = np.expm1(np.clip(values, -20, 20))
        # Average predictions on the quantity scale, keeping member spread on
        # that same scale. This spread is not a calibrated prediction interval.
        return np.maximum(0, values)

    def _predict_members(self, network, values, device):
        import torch
        results = []
        network.eval()
        with torch.inference_mode():
            for start in range(0, len(values), self.predict_batch_size):
                x = torch.as_tensor(values[start:start + self.predict_batch_size], dtype=torch.float32, device=device)
                output = network(x).squeeze(-1).cpu().numpy()
                results.append(self._decode(output))
        return np.concatenate(results) if results else np.empty((0, int(self.params["k"])))

    def fit(self, frame, y, *, validation_frame=None, validation_y=None, epochs=None):
        import torch
        import torch.nn.functional as functional
        import tabm
        y = np.asarray(y, dtype=np.float32)
        if len(frame) != len(y) or not len(y) or not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("TabM fit requires paired known nonnegative supervised labels")
        if (validation_frame is None) != (validation_y is None):
            raise ValueError("Supply both validation features and labels")
        if validation_y is not None:
            validation_y = np.asarray(validation_y, dtype=float)
            if len(validation_frame) != len(validation_y) or not len(validation_y) or not np.isfinite(validation_y).all():
                raise ValueError("Invalid TabM validation labels")
        self.feature_names_in_ = list(frame.columns)
        self.preprocessor_ = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler())
        self.preprocessor_.fit(frame)
        x = self._transform(frame)
        self.transformed_features_ = x.shape[1]
        transformed_y = np.log1p(y) if self.params.get("target", "log1p") == "log1p" else y
        self.target_mean_ = float(transformed_y.mean())
        self.target_std_ = max(float(transformed_y.std()), 1e-6)
        z = (transformed_y - self.target_mean_) / self.target_std_
        validation_x = self._transform(validation_frame) if validation_frame is not None else None
        self.history_, self.best_epoch_ = [], 0
        self.fit_rows_, self.torch_version_, self.tabm_version_ = len(y), torch.__version__, tabm.__version__
        start_time = time.perf_counter()
        device = "cuda" if self.device == "auto" and torch.cuda.is_available() else "cpu" if self.device == "auto" else self.device
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use cpu or auto")
        with torch_runtime(self.threads):
            torch.manual_seed(self.seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(self.seed)
            network = self._make_network().to(device)
            optimizer = torch.optim.AdamW(network.parameters(), lr=float(self.params["lr"]), weight_decay=float(self.params["weight_decay"]))
            budget = int(self.params["max_epochs"])
            limit = int(epochs if epochs is not None else budget)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget, eta_min=1e-5)
            x_tensor = torch.as_tensor(x, device=device)
            y_tensor = torch.as_tensor(z, dtype=torch.float32, device=device)
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            best, stale, state = float("inf"), 0, None
            for epoch in range(1, limit + 1):
                network.train()
                order = torch.randperm(len(y), generator=generator)
                total_loss = 0.
                for batch in order.split(int(self.params["batch_size"])):
                    batch = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    members = network(x_tensor[batch]).squeeze(-1)
                    target = y_tensor[batch, None].expand_as(members)
                    loss_name = self.params.get("loss", "smooth_l1")
                    if loss_name == "smooth_l1":
                        loss = functional.smooth_l1_loss(members, target)
                    elif loss_name == "mae":
                        loss = functional.l1_loss(members, target)
                    elif loss_name == "mse":
                        loss = functional.mse_loss(members, target)
                    else:
                        raise ValueError(f"Unknown TabM loss: {loss_name}")
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite TabM training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 2.)
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(batch)
                scheduler.step()
                row = {"epoch": epoch, "training_loss": total_loss / len(y)}
                if validation_x is not None:
                    predictions = self._predict_members(network, validation_x, device).mean(axis=1)
                    score = float(np.mean(abs(predictions - validation_y)))
                    row["validation_mae"] = score
                    if score < best - 1e-5:
                        best, stale, self.best_epoch_ = score, 0, epoch
                        state = copy.deepcopy(network.state_dict())
                    else:
                        stale += 1
                else:
                    self.best_epoch_ = epoch
                self.history_.append(row)
                if epoch == 1 or epoch % 5 == 0:
                    print(f"    TabM epoch {epoch}/{limit}" + (f" Validation MAE={row['validation_mae']:.5f}" if validation_x is not None else " refit"), flush=True)
                if validation_x is not None and stale >= int(self.params["patience"]):
                    break
            if validation_x is not None:
                network.load_state_dict(state)
            self.state_ = {name: value.detach().cpu().numpy().copy() for name, value in network.state_dict().items()}
            self.parameter_count_ = sum(p.numel() for p in network.parameters())
        self.fit_seconds_ = time.perf_counter() - start_time
        self._network_ = None
        return self

    def predict_with_std(self, frame):
        import torch
        values = self._transform(frame)
        with torch_runtime(self.threads):
            if getattr(self, "_network_", None) is None:
                network = self._make_network()
                network.load_state_dict({name: torch.as_tensor(value) for name, value in self.state_.items()})
                self._network_ = network.cpu().eval()
            members = self._predict_members(self._network_, values, "cpu")
        return members.mean(axis=1).astype(float), members.std(axis=1, ddof=0).astype(float)

    def predict(self, frame):
        return self.predict_with_std(frame)[0]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_network_", None)
        return state
