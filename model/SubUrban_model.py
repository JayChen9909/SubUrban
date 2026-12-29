import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle as pkl
import os
from scipy.spatial import Delaunay, cKDTree
from torch_geometric.data import Data
import sys
from shapely.geometry import Point, Polygon, MultiPolygon, LineString, MultiPoint, MultiLineString
from tqdm import tqdm
import random
import copy
import math
import time
import json
import openai
import re

from torch_geometric.utils import subgraph
from torch_geometric.nn import GATConv, global_mean_pool
from shapely.prepared import prep

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
import warnings
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

if __package__:
    from .util_text import load_poi_txt
else:
    from util_text import load_poi_txt

from collections import Counter
from scipy.stats import multivariate_normal
import re

try:
    import shapely.io
except ImportError:
    import shapely
    from shapely import wkt, wkb

    class ShapelyIO:
        @staticmethod
        def dumps(obj, **kwargs):
            if hasattr(wkt, "dumps"):
                return wkt.dumps(obj, **kwargs)
            else:
                return obj.wkt

        @staticmethod
        def loads(s, **kwargs):
            if hasattr(wkt, "loads"):
                return wkt.loads(s, **kwargs)
            else:
                return wkt.loads(s)

        @staticmethod
        def from_wkt(s):
            if hasattr(wkt, "loads"):
                return wkt.loads(s)
            else:
                return wkt.loads(s)

        @staticmethod
        def to_wkt(obj):
            if hasattr(wkt, "dumps"):
                return wkt.dumps(obj)
            else:
                return obj.wkt

        @staticmethod
        def from_wkb(s):
            if hasattr(wkb, "loads"):
                return wkb.loads(s)
            else:
                return wkb.loads(s)

        @staticmethod
        def to_wkb(obj):
            if hasattr(wkb, "dumps"):
                return wkb.dumps(obj)
            else:
                return obj.wkb

        # Add common geometry types
        Point = Point
        Polygon = Polygon
        LineString = LineString
        MultiPoint = MultiPoint
        MultiPolygon = MultiPolygon
        MultiLineString = MultiLineString

    # Inject simulated module
    shapely_io_module = ShapelyIO()
    shapely.io = shapely_io_module
    sys.modules["shapely.io"] = shapely_io_module

    # Ensure wkt and wkb submodules are also available
    if not hasattr(shapely, "wkt"):
        shapely.wkt = wkt
    if not hasattr(shapely, "wkb"):
        shapely.wkb = wkb


def get_suburban_dir():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.environ.get("SUBURBAN_INPUT_ROOT") or os.path.dirname(script_dir)


def get_output_dir():
    return os.environ.get("SUBURBAN_OUTPUT_DIR") or os.path.join(get_suburban_dir(), "tmp")


def city_abbr(city):
    return (
        "BJ"
        if city == "Beijing"
        else "SH"
        if city == "Shanghai"
        else "SG"
        if city == "Singapore"
        else "NYC"
        if city == "NYC"
        else None
    )


def load_poi_categories(poi_txt):
    categories = []
    for line in poi_txt:
        parts = line.strip().split(",")
        if len(parts) >= 2:
            categories.append(parts[1].strip())
        else:
            categories.append("Unknown")
    return categories


def create_subgraph_from_region(
    region_info, large_graph, poi_locations, buffer_value=0, original_to_filtered_mapping=None
):
    region_shape = region_info["region_shape"]
    poi_indices = [poi["index"] if isinstance(poi, dict) else poi for poi in region_info["pois"]]
    mapping_stats = {"total_pois": len(poi_indices), "failed_mappings": 0}

    # If mapping is provided, convert original indices to filtered indices
    if original_to_filtered_mapping is not None:
        original_poi_indices = poi_indices.copy()  # Save original indices for debugging

        # Check if each original index can find corresponding mapping
        unmapped_indices = []
        mapped_poi_indices = []

        for original_idx in poi_indices:
            if original_idx in original_to_filtered_mapping:
                filtered_idx = original_to_filtered_mapping[original_idx]
                mapped_poi_indices.append(filtered_idx)
            else:
                unmapped_indices.append(original_idx)

        mapping_stats["failed_mappings"] = len(unmapped_indices)
        mapping_stats["failed_indices"] = unmapped_indices  # Record specific failed indices
        poi_indices = mapped_poi_indices

    nodes_to_keep = set(poi_indices)
    if buffer_value > 0:
        buffered_region = region_shape.buffer(buffer_value)
        pt = None
        if hasattr(buffered_region, "exterior"):
            pt = list(buffered_region.exterior.coords)[0]
        elif (
            hasattr(buffered_region, "geoms")
            and len(buffered_region.geoms) > 0
            and hasattr(buffered_region.geoms[0], "exterior")
        ):
            pt = list(buffered_region.geoms[0].exterior.coords)[0]
        poi_pt = poi_locations[0]
        swap_needed = False
        if pt is not None and len(pt) == 2 and len(poi_pt) == 2:
            if abs(pt[0] - poi_pt[0]) > abs(pt[1] - poi_pt[0]):
                swap_needed = True

        def swap_coords(geom):
            if isinstance(geom, Polygon):
                return Polygon([(y, x) for x, y in geom.exterior.coords])
            elif isinstance(geom, MultiPolygon):
                return MultiPolygon(
                    [Polygon([(y, x) for x, y in poly.exterior.coords]) for poly in geom.geoms]
                )
            else:
                return geom

        if swap_needed:
            buffered_region = swap_coords(buffered_region)

        filtered_poi_indices = [
            i for i, loc in enumerate(poi_locations) if buffered_region.contains(Point(loc))
        ]
        nodes_to_keep.update(filtered_poi_indices)
    subset = list(nodes_to_keep)
    subset = [node for node in subset if node < large_graph.num_nodes]
    sub_edge_index, _ = subgraph(
        subset=subset,
        edge_index=large_graph.edge_index,
        relabel_nodes=True,
        num_nodes=large_graph.num_nodes,
    )
    sub_x = large_graph.x[subset]
    valid_edges_mask = (sub_edge_index[0] < sub_x.size(0)) & (sub_edge_index[1] < sub_x.size(0))
    sub_edge_index = sub_edge_index[:, valid_edges_mask]
    deg = torch.zeros(len(subset), dtype=torch.long, device=sub_edge_index.device).scatter_add_(
        0, sub_edge_index[0], torch.ones_like(sub_edge_index[0])
    )
    isolated_nodes = torch.arange(sub_x.size(0), device=sub_x.device)[deg == 0]
    if len(isolated_nodes) > 0:
        self_loops = torch.stack([isolated_nodes, isolated_nodes], dim=0)
        sub_edge_index = torch.cat([sub_edge_index, self_loops], dim=1)
    subgraph_data = Data(x=sub_x, edge_index=sub_edge_index)
    subgraph_data.orig_indices = subset
    return subgraph_data, mapping_stats


def compute_region_representation_avg(x):
    return torch.mean(x, dim=0)


def ret_cell_coverage(sg, grid_resolution=0.01):
    """Normalized occupied-cell coverage on a fixed, nonempty region grid."""
    if not hasattr(sg, "coverage_grid_bounds"):
        raise ValueError("Initialize the fixed region grid before evaluating coverage")
    low_y, low_x, high_y, high_x = sg.coverage_grid_bounds
    total_cells = (high_y - low_y + 1) * (high_x - low_x + 1)
    if total_cells <= 0:
        raise ValueError("Coverage grid must be nonempty")
    points = np.asarray(poi_locations)[sg.orig_indices]
    cells = np.floor(points / sg.coverage_grid_resolution).astype(np.int64)
    unique = set(map(tuple, cells))
    if any(not (low_y <= y <= high_y and low_x <= x <= high_x) for y, x in unique):
        raise ValueError(
            "Context POI lies outside the fixed grid; increase its declared maximum radius"
        )
    return float(len(unique) / total_cells)


def ret_saturation_reward_dynamic(sg, poi_categories, method="mean"):
    """Normalized category entropy. `method` remains for old caller compatibility."""
    category_count = len(set(poi_categories))
    if not sg.orig_indices or category_count <= 1:
        return 0.0
    counts = np.array(
        list(Counter(poi_categories[index] for index in sg.orig_indices).values()), dtype=float
    )
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)) / np.log(category_count))


def evaluate_mlp_5fold_single(embeddings, labels, random_state=42):
    X, y = np.asarray(embeddings, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if len(y) < 10 or len(X) != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("MLP feedback requires aligned finite labels and features")
    seed = random_state
    metrics = []
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(cv.split(X)):
        reg = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                random_state=seed * 10 + fold,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
            ),
        )
        model = TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X[train], y[train])
        for warning in w:
            warnings.warn(str(warning.message), warning.category)
        pred = model.predict(X[test])
        assert np.isfinite(pred).all()
        metrics.append(
            (
                r2_score(y[test], pred),
                mean_absolute_error(y[test], pred),
                np.sqrt(mean_squared_error(y[test], pred)),
            )
        )
    assert np.isfinite(metrics).all()
    return tuple(np.mean(metrics, axis=0))


def evaluate_rf_5fold_single(embeddings, labels, random_state=42):
    """Historical Shanghai feedback: vary the folds, keep the forest seed fixed."""
    X, y = np.asarray(embeddings), np.asarray(labels)
    if len(y) < 10:
        return (float("nan"),) * 3
    if len(X) != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("RF feedback requires aligned finite labels and features")
    metrics = []
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    for train, test in cv.split(X):
        model = RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=int(os.environ.get("SUBURBAN_RF_JOBS", "1"))
        )
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
        metrics.append(
            (
                r2_score(y[test], pred),
                mean_absolute_error(y[test], pred),
                np.sqrt(mean_squared_error(y[test], pred)),
            )
        )
    return tuple(np.mean(metrics, axis=0))


def evaluate_repeat_5fold(embeddings, labels, repeats=5, reward_model="mlp"):
    score = {"mlp": evaluate_mlp_5fold_single, "rf": evaluate_rf_5fold_single}[reward_model]
    # If not enough samples, return NaN for all metrics
    if len(labels) < 2:
        return {
            "r2_mean": float("nan"),
            "r2_std": float("nan"),
            "mae_mean": float("nan"),
            "mae_std": float("nan"),
            "rmse_mean": float("nan"),
            "rmse_std": float("nan"),
        }
    r2_list = []
    mae_list = []
    rmse_list = []

    for i in range(repeats):
        r2, mae, rmse = score(embeddings, labels, random_state=i)
        r2_list.append(r2)
        mae_list.append(mae)
        rmse_list.append(rmse)

    return {
        "r2_mean": np.mean(r2_list),
        "r2_std": np.std(r2_list),
        "mae_mean": np.mean(mae_list),
        "mae_std": np.std(mae_list),
        "rmse_mean": np.mean(rmse_list),
        "rmse_std": np.std(rmse_list),
    }


class RegionGAT_PReLU(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.5):
        super(RegionGAT_PReLU, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.ln1 = nn.LayerNorm(hidden_channels * heads)
        self.prelu1 = nn.PReLU()
        self.gat2 = GATConv(
            hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout
        )
        self.ln2 = nn.LayerNorm(out_channels)
        self.prelu2 = nn.PReLU()
        if in_channels != out_channels:
            self.res_proj = nn.Linear(in_channels, out_channels)
        else:
            self.res_proj = None

        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x1 = self.gat1(x, edge_index)
        x1 = self.ln1(x1)
        x1 = self.prelu1(x1)
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.gat2(x1, edge_index)
        x2 = self.ln2(x2)

        if self.res_proj is not None:
            res = self.res_proj(x)
        else:
            res = x
        x_out = x2 + res
        x_out = self.prelu2(x_out)
        region_emb = global_mean_pool(x_out, batch)
        return region_emb


class BufferController(nn.Module):
    def __init__(
        self, input_dim=3, hidden_dim=32, alpha_buf=0.1, beta_buf=0.2, ppo_clip=0.2, ppo_epochs=4
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, 1)
        self.fc_log_std = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc_log_std.weight)
        nn.init.zeros_(self.fc_log_std.bias)
        if not 0 <= alpha_buf or not 0 <= beta_buf <= 0.3 or not 0 < ppo_clip < 1 or ppo_epochs < 1:
            raise ValueError("Invalid buffer reward or PPO configuration")
        self.alpha_buf = float(alpha_buf)
        self.beta_buf = float(beta_buf)
        self.ppo_clip = float(ppo_clip)
        self.ppo_epochs = int(ppo_epochs)

    def distribution(self, state):
        hidden = F.relu(self.fc1(state))
        mean = self.fc_mean(hidden)
        log_std = self.fc_log_std(hidden).clamp(-5.0, 2.0)
        return torch.distributions.Normal(mean, log_std.exp())

    def log_prob(self, state, raw_action):
        # The same detached latent action is scored by old and new policies.
        # Softplus is bijective; include its Jacobian for the positive action.
        action = raw_action.detach()
        return self.distribution(state).log_prob(action) - F.logsigmoid(action)

    def sample_action(self, state):
        raw_action = self.distribution(state).sample().detach()
        return F.softplus(raw_action), raw_action, self.log_prob(state, raw_action)

    def forward(self, state):
        # Deterministic positive action for supervised warmup and frozen inference.
        distribution = self.distribution(state)
        raw_action = distribution.mean
        return F.softplus(raw_action), self.log_prob(state, raw_action)


# CandidateAttention module, receives candidate embeddings (projected to region_emb dimension by proj) and region_emb
class CandidateAttention(nn.Module):
    """Multihead query/key compatibility; no unused value/output parameters."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("Attention dimension must be divisible by the number of heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        # A key bias adds the same constant to every logit and cancels in softmax.
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, candidate_embs, region_emb, is_training=True):
        query = self.query(region_emb).reshape(self.num_heads, self.head_dim)
        keys = self.key(candidate_embs).reshape(-1, self.num_heads, self.head_dim)
        logits = (keys * query.unsqueeze(0)).sum(-1) / math.sqrt(self.head_dim)
        return torch.softmax(logits, dim=0).mean(dim=1)


# Graph connectivity update function
def update_connectivity(sg, poi_locations):
    indices = sg.orig_indices
    coords = np.array([[poi_locations[i][1], poi_locations[i][0]] for i in indices])

    try:
        tri = Delaunay(coords)
        edges = []
        for simplex in tri.simplices:
            for i in range(len(simplex)):
                for j in range(i + 1, len(simplex)):
                    edges.append((simplex[i], simplex[j]))
                    edges.append((simplex[j], simplex[i]))
        new_edge_index = torch.tensor(edges, dtype=torch.long, device=sg.x.device)
    except Exception as e:
        num_points = len(coords)
        if num_points == 0:
            new_edge_index = torch.empty((2, 0), dtype=torch.long, device=sg.x.device)
        elif num_points == 1:
            new_edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=sg.x.device)
        else:
            tree = cKDTree(coords)
            edges = []
            distances, nn_indices = tree.query(coords, k=2)
            for i in range(num_points):
                nearest = nn_indices[i][1]
                edges.append((i, nearest))
                edges.append((nearest, i))
            new_edge_index = torch.tensor(edges, dtype=torch.long, device=sg.x.device)

    if new_edge_index.dim() == 2:
        if new_edge_index.size(0) != 2:
            new_edge_index = new_edge_index.t().contiguous()
    else:
        raise ValueError("new_edge_index is not a 2D tensor.")

    num_nodes = sg.x.size(0)
    if new_edge_index.numel() > 0 and new_edge_index.max().item() >= num_nodes:
        new_edge_index = new_edge_index.clamp(max=num_nodes - 1)

    sg.edge_index = new_edge_index
    return sg


def compute_norm_stats(subgraphs, poi_categories, train_ids):
    states = []
    for region_id in train_ids:
        sg, _, region_info = subgraphs[region_id]
        cov = ret_cell_coverage(sg, grid_resolution=0.01)
        sat = ret_saturation_reward_dynamic(sg, poi_categories, method="mean")
        buffer_val = region_info["buffer"]
        state = np.array([cov, sat, buffer_val])
        states.append(state)
    states = np.stack(states, axis=0)
    norm_mean = np.mean(states, axis=0)
    norm_std = np.std(states, axis=0)
    norm_std[norm_std == 0] = 1.0
    return norm_mean, norm_std


def pretrain_buffer_controller(
    subgraphs, pretrain_ids, buffer_controller, poi_categories, device, num_epochs=20
):
    validate_region_roles(subgraphs, pretrain_ids, "training")
    mean, std = compute_norm_stats(subgraphs, poi_categories, pretrain_ids)
    mean = torch.as_tensor(mean[:2], dtype=torch.float32, device=device)
    std = torch.as_tensor(std[:2], dtype=torch.float32, device=device)
    states = torch.cat(
        [
            normalized_state(
                subgraphs[rid][0], subgraphs[rid][2], poi_categories, mean, std, device
            )
            for rid in pretrain_ids
        ]
    )
    targets = states.new_tensor([[0.2 * subgraphs[rid][2]["buffer"]] for rid in pretrain_ids])
    # Calibrate the output offset to avoid a saturated negative softplus at startup.
    with torch.no_grad():
        target_mean = targets.mean().clamp_min(1e-6)
        inverse_softplus = target_mean + torch.log(-torch.expm1(-target_mean))
        buffer_controller.fc_mean.bias.add_(
            inverse_softplus - buffer_controller.distribution(states).mean.mean()
        )
    optimizer = torch.optim.Adam(buffer_controller.parameters(), lr=0.001)
    for epoch in range(num_epochs):
        prediction, _ = buffer_controller(states)
        loss = F.mse_loss(prediction, targets)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite buffer warmup loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(buffer_controller.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"Buffer warmup {epoch + 1}/{num_epochs}: MSE={float(loss.detach()):.6f}")
    return buffer_controller


# New CEM optimizer class
class CEMOptimizer:
    def __init__(
        self,
        n_categories,
        category_names,
        elite_fraction=0.2,
        smoothing_factor=0.7,
        initial_mean=None,
        initial_std=None,
        min_weight=0.2,
        max_weight=2.0,
    ):
        # n_categories: Number of POI categories
        self.n_categories = n_categories
        self.elite_fraction = elite_fraction
        self.smoothing_factor = smoothing_factor
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.category_names = category_names

        # Initialize distribution parameters
        if initial_mean is None:
            self.mean = np.ones(n_categories)  # initial weights all 1.0
        else:
            self.mean = initial_mean

        if initial_std is None:
            self.std = np.ones(n_categories) * 0.5  # initial standard deviation
        else:
            self.std = initial_std

        self.best_weights = None
        self.best_reward = -float("inf")
        self.iteration_history = []

    def sample_weights(self, n_samples):
        # Sample weights from multivariate normal distribution
        samples = multivariate_normal.rvs(mean=self.mean, cov=np.diag(self.std**2), size=n_samples)
        # Limit weight range
        samples = np.clip(samples, self.min_weight, self.max_weight)
        return samples

    def update_distribution(self, weights, rewards, iteration):
        # Select elite samples
        n_elite = max(1, int(self.elite_fraction * len(weights)))
        elite_idx = np.argsort(rewards)[-n_elite:]
        elite_weights = weights[elite_idx]

        # Record current iteration results
        iter_result = {
            "iteration": iteration,
            "mean_reward": np.mean(rewards),
            "best_reward": np.max(rewards),
            "round_best_weights": weights[int(np.argmax(rewards))].copy(),
            "elite_mean_reward": np.mean(rewards[elite_idx]),
            "mean": self.mean.copy(),
            "std": self.std.copy(),
            "elite_weights": elite_weights.copy(),
            "rewards": rewards.copy(),
            "elite_idx": elite_idx.copy(),
        }
        self.iteration_history.append(iter_result)

        # Update distribution parameters
        new_mean = np.mean(elite_weights, axis=0)
        new_std = np.std(elite_weights, axis=0)

        # Smooth update
        self.mean = self.smoothing_factor * self.mean + (1 - self.smoothing_factor) * new_mean
        self.std = self.smoothing_factor * self.std + (1 - self.smoothing_factor) * new_std

        # Update best weights
        best_idx = np.argmax(rewards)
        if rewards[best_idx] > self.best_reward:
            self.best_reward = rewards[best_idx]
            self.best_weights = weights[best_idx]

        return self.best_weights, self.best_reward

    def summarize_training_info(self, start_iteration, end_iteration, save_path):
        summary = []
        summary.append(
            f"=== CEM Optimization Phase Summary (Rounds {start_iteration + 1} to {end_iteration + 1}) ===\n"
        )

        # Record initial round information
        start_round_info = self.iteration_history[start_iteration]
        start_best_reward = start_round_info["best_reward"]
        start_elite_rewards = start_round_info["rewards"][start_round_info["elite_idx"]]
        start_elite_weights = start_round_info["elite_weights"]

        # Record final round information
        end_round_info = self.iteration_history[end_iteration]
        end_best_reward = end_round_info["best_reward"]
        end_elite_rewards = end_round_info["rewards"][end_round_info["elite_idx"]]
        end_elite_weights = end_round_info["elite_weights"]

        # 1. Overall performance change - updated for triple-task description
        summary.append(f"1. Performance Change:")
        summary.append(
            f"   Starting round {start_iteration + 1} best mixed reward: {start_best_reward:.4f}"
        )
        summary.append(
            f"   Ending round {end_iteration + 1} best mixed reward: {end_best_reward:.4f}"
        )
        summary.append(f"   Mixed reward change: {end_best_reward - start_best_reward:.4f}")
        summary.append(
            f"   Elite sample average mixed reward change: {np.mean(end_elite_rewards) - np.mean(start_elite_rewards):.4f}\n"
        )

        # 2. Weight distribution changes
        summary.append(f"2. Weight Distribution Changes:")
        # Calculate average weight changes
        weight_changes = {}
        for cat_idx, cat_name in enumerate(self.category_names):
            start_weights = np.array(
                [weights[cat_idx] for weights in start_round_info["elite_weights"]]
            )
            end_weights = np.array(
                [weights[cat_idx] for weights in end_round_info["elite_weights"]]
            )
            weight_changes[cat_name] = {
                "start_mean": np.mean(start_weights),
                "end_mean": np.mean(end_weights),
                "change": np.mean(end_weights) - np.mean(start_weights),
                "start_std": np.std(start_weights),
                "end_std": np.std(end_weights),
            }

        # Sort and display categories with largest weight changes
        sorted_increases = sorted(weight_changes.items(), key=lambda x: -x[1]["change"])
        sorted_decreases = sorted(weight_changes.items(), key=lambda x: x[1]["change"])

        summary.append("   Top 5 categories with most weight increase:")
        for cat_name, info in sorted_increases[:5]:
            summary.append(
                f"   - {cat_name}: {info['start_mean']:.4f} to {info['end_mean']:.4f} (change: +{info['change']:.4f})"
            )

        summary.append("\n   Top 5 categories with most weight decrease:")
        for cat_name, info in sorted_decreases[:5]:
            summary.append(
                f"   - {cat_name}: {info['start_mean']:.4f} to {info['end_mean']:.4f} (change: {info['change']:.4f})"
            )

        # 3. Current weight rankings
        summary.append("\n3. Current Weight Rankings:")

        current_weights = {
            self.category_names[i]: end_round_info["mean"][i]
            for i in range(len(self.category_names))
        }
        sorted_high = sorted(current_weights.items(), key=lambda x: -x[1])
        sorted_low = sorted(current_weights.items(), key=lambda x: x[1])

        summary.append("   Top 10 categories with highest weights:")
        for cat_name, weight in sorted_high[:10]:
            summary.append(f"   - {cat_name}: {weight:.4f}")

        summary.append("\n   Top 10 categories with lowest weights:")
        for cat_name, weight in sorted_low[:10]:
            summary.append(f"   - {cat_name}: {weight:.4f}")

        # 4. Iteration process stability
        summary.append("\n4. Optimization Process Stability Analysis:")
        rewards = [
            info["best_reward"]
            for info in self.iteration_history[start_iteration : end_iteration + 1]
        ]
        reward_deltas = [rewards[i + 1] - rewards[i] for i in range(len(rewards) - 1)]

        summary.append(f"   Average reward change: {np.mean(reward_deltas):.4f}")
        summary.append(f"   Reward change standard deviation: {np.std(reward_deltas):.4f}")
        summary.append(
            f"   Is optimization converging: {'Yes' if np.std(reward_deltas) < 0.01 else 'No'}"
        )

        # 5. Category correlation analysis
        summary.append("\n5. Category Weight and Performance Correlation Analysis:")

        # Collect all sample weights and corresponding rewards
        all_weights = np.vstack(
            [
                info["elite_weights"]
                for info in self.iteration_history[start_iteration : end_iteration + 1]
            ]
        )
        all_rewards = np.concatenate(
            [
                info["rewards"][info["elite_idx"]]
                for info in self.iteration_history[start_iteration : end_iteration + 1]
            ]
        )

        # Calculate correlation between each category's weight and rewards
        correlations = {}
        for i, cat_name in enumerate(self.category_names):
            cat_weights = all_weights[:, i]
            if np.std(cat_weights) > 1e-8:  # Only calculate for categories with sufficient variance
                # Add smoothing factor to avoid division by zero
                x_std = np.std(cat_weights) + 1e-8
                y_std = np.std(all_rewards) + 1e-8
                corr = np.mean(
                    (cat_weights - np.mean(cat_weights)) * (all_rewards - np.mean(all_rewards))
                ) / (x_std * y_std)
                correlations[cat_name] = corr
            else:
                # Standard deviation too small, consider no correlation
                correlations[cat_name] = 0.0

        # Sort and display categories with highest and lowest correlations
        sorted_corrs = sorted(correlations.items(), key=lambda x: -abs(x[1]))

        summary.append("   Top 5 categories with strongest weight-performance correlation:")
        for cat_name, corr in sorted_corrs[:5]:
            summary.append(
                f"   - {cat_name}: {corr:.4f} {'(positive correlation)' if corr > 0 else '(negative correlation)'}"
            )

        # Save summary to file
        with open(save_path, "w") as f:
            f.write("\n".join(summary))

        return summary


def track_category_growth(subgraphs, region_ids, poi_categories, round_num, phase="train"):
    WEIGHTED_CATEGORIES = [
        "Automotive Sales",
        "Motorcycle Services",
        "Events and Activities",
        "Road Auxiliary Facilities",
        "Automotive Services",
        "Automotive Repair",
    ]

    total_poi_count = 0
    priority_poi_count = 0
    unique_poi_indices = set()

    for region_id in region_ids:
        sg, _, _ = subgraphs[region_id]
        indices = sg.orig_indices
        unique_poi_indices.update(sg.orig_indices)

        # Count POIs by category
        for idx in indices:
            total_poi_count += 1
            if idx < len(poi_categories) and poi_categories[idx] in WEIGHTED_CATEGORIES:
                priority_poi_count += 1

    total_unique_poi_count = len(unique_poi_indices)

    print(f"\n--- {phase.capitalize()} Round {round_num} Category Statistics ---")
    print(f"Total POIs (with duplications): {total_poi_count}")
    print(f"Total POIs (w/o duplications): {total_unique_poi_count}")
    print(
        f"Priority category POIs: {priority_poi_count} ({priority_poi_count / total_poi_count * 100:.2f}%)"
    )

    return total_poi_count, priority_poi_count


def compute_dynamic_threshold(scores, strategy="dynamic_mean", percentile=70, std_factor=0.5):
    if scores.numel() == 0:
        return 0.0

    if strategy == "dynamic_mean":
        # Use score mean as threshold
        threshold = scores.mean().item()

    elif strategy == "dynamic_adaptive":
        # Adaptive threshold: dynamically adjust based on score distribution characteristics
        mean_score = scores.mean()
        std_score = scores.std()

        # If score distribution is concentrated, use higher threshold
        if std_score < 0.1:
            threshold = (mean_score + 0.1).item()
        # If score distribution is moderately dispersed, use medium threshold
        elif std_score < 0.3:
            threshold = mean_score.item()
        # If score distribution is highly dispersed, use lower threshold
        else:
            threshold = (mean_score - 0.1 * std_score).item()

    else:  # fixed threshold
        threshold = 0.1  # Fixed threshold

    return threshold


def track_expansion_statistics(subgraphs, region_ids, round_num, phase="train"):
    zero_expansion_count = 0
    expansion_stats = []
    total_pois_added = 0

    for region_id in region_ids:
        sg, _, region_info = subgraphs[region_id]
        if "last_expansion_count" in region_info:
            expansion_count = region_info["last_expansion_count"]  # Changed to dictionary operation
        else:
            expansion_count = 0  # Default to 0 if no record exists

        expansion_stats.append(expansion_count)
        total_pois_added += expansion_count

        if expansion_count == 0:
            zero_expansion_count += 1

    total_regions = len(region_ids)
    zero_expansion_ratio = zero_expansion_count / total_regions * 100 if total_regions > 0 else 0
    avg_expansion = np.mean(expansion_stats) if expansion_stats else 0
    max_expansion = np.max(expansion_stats) if expansion_stats else 0

    print(f" {phase.capitalize()} Round {round_num} Expansion Details:")
    print(
        f"   Non-expanded regions: {zero_expansion_count}/{total_regions} ({zero_expansion_ratio:.1f}%)"
    )
    print(
        f"   Successfully expanded regions: {total_regions - zero_expansion_count}/{total_regions} ({100 - zero_expansion_ratio:.1f}%)"
    )
    print(f"   Total new POIs added: {total_pois_added}")
    print(f"   Average expansion count: {avg_expansion:.2f}")
    print(f"   Maximum expansion count: {max_expansion}")

    return zero_expansion_count, expansion_stats


def rl_expand_region(
    sg,
    region_shape,
    candidate_buffer,
    topk,
    region_gnn,
    large_graph,
    poi_locations,
    poi_tree,
    proj,
    candidate_attention,
    is_training=True,
    poi_categories=None,
    category_weights=None,
):
    # CEM and RL use exactly the same two-stage action construction.
    return rl_expand_region_with_dynamic_threshold(
        sg,
        region_shape,
        candidate_buffer,
        topk,
        region_gnn,
        large_graph,
        poi_locations,
        poi_tree,
        proj,
        candidate_attention,
        is_training,
        poi_categories,
        category_weights,
        threshold_strategy="dynamic_mean",
    )


def sample_hard_selection(logits, eligible, topk, deterministic=False):
    """Independent inclusion actions over threshold-eligible, top-K candidates.

    Positive inclusion logits make inclusion the deterministic policy mode,
    matching threshold-and-cap inference. During training the Bernoulli action
    vector explores subsets; its exact joint log probability supplies the
    encoder policy-gradient loss. The detached eligibility mask is fixed while
    scoring the sampled action.
    """
    if topk < 1 or logits.ndim != 1 or eligible.ndim != 1:
        raise ValueError("Invalid hard-selection inputs")
    eligible = eligible.detach().to(dtype=torch.long)
    if eligible.numel() == 0:
        return [], None
    order = torch.argsort(logits.detach()[eligible], descending=True)[:topk]
    candidates = eligible[order]
    scaled = logits[candidates] / math.sqrt(float(logits.numel()))
    inclusion_logits = F.softplus(scaled)
    distribution = torch.distributions.Bernoulli(logits=inclusion_logits)
    actions = torch.ones_like(inclusion_logits) if deterministic else distribution.sample()
    positions = candidates[actions.to(dtype=torch.bool)].cpu().tolist()
    return positions, -distribution.log_prob(actions.detach()).sum()


def rl_expand_region_with_dynamic_threshold(
    sg,
    region_shape,
    candidate_buffer,
    topk,
    region_gnn,
    large_graph,
    poi_locations,
    poi_tree,
    proj,
    candidate_attention,
    is_training=True,
    poi_categories=None,
    category_weights=None,
    threshold_strategy="dynamic_mean",
):
    if topk < 1:
        raise ValueError("Selection budget must be positive")
    if sg.x.size(0) == 0:
        return sg, None, None, None, None
    batch = torch.zeros(sg.x.size(0), dtype=torch.long, device=sg.x.device)
    region_emb = region_gnn(sg.x.detach(), sg.edge_index, batch).squeeze(0)
    buffered = region_shape.buffer(candidate_buffer)
    min_x, min_y, max_x, max_y = buffered.bounds
    center = [(min_x + max_x) / 2, (min_y + max_y) / 2]
    radius = math.hypot(max_x - min_x, max_y - min_y) / 2
    existing = set(sg.orig_indices)
    prepared = prep(buffered)
    candidate_pool = [
        int(index)
        for index in sorted(poi_tree.query_ball_point(center, radius))
        if index not in existing
        and prepared.contains(Point(poi_locations[index][1], poi_locations[index][0]))
        and not region_shape.contains(Point(poi_locations[index][1], poi_locations[index][0]))
    ]
    if not candidate_pool:
        return sg, region_emb, compute_region_representation_avg(sg.x), None, None
    projected = proj(large_graph.x[candidate_pool].detach())
    # Only MHA receives gradients from its downstream-advantage loss.
    attention = candidate_attention(
        projected.detach(), region_emb.detach(), is_training=is_training
    )
    weights = projected.new_tensor(
        [
            float((category_weights or {}).get(poi_categories[index], 1.0))
            if poi_categories is not None
            else 1.0
            for index in candidate_pool
        ]
    )
    if not torch.isfinite(weights).all() or torch.any(weights <= 0):
        raise ValueError("Category weights must be positive and finite")
    weighted_attention = attention * weights
    threshold = compute_dynamic_threshold(
        weighted_attention.detach(), threshold_strategy, percentile=70, std_factor=0.0
    )
    soft = torch.where(weighted_attention.detach() >= threshold)[0]
    soft_cap = max(1, int(1.5 * topk))
    if soft.numel() > soft_cap:
        soft = soft[torch.topk(weighted_attention.detach()[soft], soft_cap).indices]
    if not soft.numel():
        return sg, region_emb, compute_region_representation_avg(sg.x), None, None
    similarity = torch.mv(projected, region_emb) * weights
    similarity_threshold = compute_dynamic_threshold(
        similarity.detach()[soft], threshold_strategy, percentile=60, std_factor=0.0
    )
    hard = soft[similarity.detach()[soft] >= similarity_threshold]
    if is_training:
        positions, encoder_ce = sample_hard_selection(similarity, hard, topk)
        _, attention_ce = selection_proxy_losses(
            region_emb, projected, attention, weights, positions
        )
    else:
        positions, _ = sample_hard_selection(similarity, hard, topk, deterministic=True)
        encoder_ce, attention_ce = None, None
    selected = [candidate_pool[position] for position in positions]
    if not selected:
        return sg, region_emb, compute_region_representation_avg(sg.x), encoder_ce, attention_ce
    expanded = sg.clone()  # Preserve the fixed grid as the context grows.
    expanded.x = torch.cat([sg.x, large_graph.x[selected].detach()], dim=0)
    expanded.orig_indices = list(sg.orig_indices) + selected
    return (
        expanded,
        region_emb,
        compute_region_representation_avg(expanded.x),
        encoder_ce,
        attention_ce,
    )


def get_llm_analysis(current_summary_path, global_history_path, previous_analyses, llm_type="GPT"):
    if llm_type == "GPT":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("OPENAI_API_KEY is not set. Set it in the environment to use GPT.")
            return {
                "analysis": "Missing OPENAI_API_KEY",
                "suggestions": json.dumps({}),
                "applied_changes": "",
            }
        base_url = None
        model_name = os.environ["SUBURBAN_OPENAI_MODEL"]
    elif llm_type == "DeepSeek":
        base_url = "https://api.deepseek.com/v1"
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            print("DEEPSEEK_API_KEY is not set. Set it in the environment to use DeepSeek.")
            return {
                "analysis": "Missing DEEPSEEK_API_KEY",
                "suggestions": json.dumps({}),
                "applied_changes": "",
            }
        model_name = "deepseek-reasoner"
    else:
        print("LLM choices are only GPT or DeepSeek.")
        return {
            "analysis": f"Unsupported LLM type: {llm_type}",
            "suggestions": json.dumps({}),
            "applied_changes": "",
        }

    with open(current_summary_path, "r") as f:
        current_summary = f.read()

    with open(global_history_path, "r") as f:
        full_history = f.read()

    sections = full_history.split("\n\n===")

    if len(sections) <= 3:
        limited_history = full_history
    else:
        limited_history = sections[0] + "\n\n===" + "\n\n===".join(sections[-2:])

    print(f"Original history length: {len(full_history)} characters")
    print(f"Processed history length: {len(limited_history)} characters")

    prompt = f"""
Analyze the CEM optimization process and provide improvement suggestions.

**Important Background**: The current system uses a triple-task mixed reward for optimization, where mixed reward = Population prediction task R² * weight + Housing price prediction task R² * weight + GDP prediction task R² * weight. All "rewards" and "performance" metrics refer to this mixed reward value.

Current 3-round optimization summary:
{current_summary}

Global optimization history summary:
{limited_history}

Please provide the following content:
1. Analysis of the current triple-task mixed reward optimization state, particularly focusing on whether local optimum problems exist
2. Identify which POI categories significantly affect triple-task mixed performance (positive or negative)
3. Specific suggestions on how to adjust CEM parameters:
   - For 3-5 categories with the greatest weight impact, suggest significant adjustments (±0.5 or more)
   - For 5-8 categories with moderate weight impact, suggest moderate adjustments (±0.2 to ±0.4)
   - Whether smoothing_factor needs adjustment, considering more aggressive exploration strategies
   - Whether elite_fraction needs adjustment
   - Provide larger standard deviation (0.2-0.5) for specific categories to increase exploration
4. If optimization stagnates, suggest restarting distribution parameters for at least 3 categories

Please provide specific parameter adjustment suggestions in JSON format as follows:
{{
  "category_adjustments": [
    {{"name": "category_name", "mean_adjustment": 0.5, "std_adjustment": 0.3}}
  ],
  "global_adjustments": {{
    "smoothing_factor": 0.1,
    "elite_fraction": 0.05
  }},
  "restart_categories": ["category1", "category2", "category3"]
}}
"""

    try:
        print(f"\n=== Starting {llm_type} API call ===")

        if base_url:
            client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            client = openai.OpenAI(api_key=api_key)

        print(f"Using {llm_type} API...")
        if base_url:
            print(f"Base URL: {base_url}")
        print(f"Model: {model_name}")

        if llm_type == "DeepSeek":
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that analyzes CEM optimization data and provides suggestions in JSON format.",
                },
                {"role": "user", "content": prompt},
            ]
            temperature = 0.0
        else:  # GPT
            messages = [{"role": "user", "content": prompt}]
            temperature = 0.0

        print(f"Sending request to {llm_type}...")
        if llm_type == "GPT":
            # Reasoning models use a shared reasoning/output token budget.
            request_options = dict(
                max_completion_tokens=20000,
                reasoning_effort=os.environ.get("SUBURBAN_OPENAI_REASONING_EFFORT", "low"),
            )
        else:
            request_options = dict(max_tokens=20000, temperature=temperature)
        response = client.chat.completions.create(
            model=model_name, messages=messages, stream=False, **request_options
        )

        llm_response = response.choices[0].message.content
        print(f"Received {llm_type} response, length: {len(llm_response)} characters")

        if not llm_response or len(llm_response.strip()) < 10:
            print(f"Warning: {llm_type} response is empty or too short")
            return {
                "analysis": f"{llm_type} response is empty or too short, API call may have failed",
                "suggestions": json.dumps({}),
                "applied_changes": f"{llm_type} API call may have failed, no valid response received",
            }

        print(f"{llm_type} response content preview: {llm_response[:300]}...")

        suggestions_json = {}
        try:
            json_start = llm_response.find("{")
            if json_start != -1:
                json_text = llm_response[json_start:]
                bracket_count = 0
                for i, char in enumerate(json_text):
                    if char == "{":
                        bracket_count += 1
                    elif char == "}":
                        bracket_count -= 1
                        if bracket_count == 0:
                            json_text = json_text[: i + 1]
                            break

                json_text = re.sub(r"//.*$", "", json_text, flags=re.MULTILINE)

                json_text = re.sub(r",\s*}", "}", json_text)
                json_text = re.sub(r",\s*]", "]", json_text)

                # print(f"JSON after cleaning comments: {json_text[:200]}...")
                suggestions_json = json.loads(json_text)
                print("JSON parsing successful")
            else:
                print("No JSON format suggestions found in LLM response")
        except json.JSONDecodeError as e:
            print(f"Unable to parse JSON suggestions: {e}")
            print(
                f"JSON text attempted to parse: {json_text if 'json_text' in locals() else 'No JSON text extracted'}"
            )

    except Exception as e:
        print(f"Error calling {llm_type} API")
        print(f"Error type: {type(e).__name__}")

        llm_response = f"{llm_type} API call failed: {type(e).__name__}"
        suggestions_json = {}

    return {
        "analysis": llm_response,
        "suggestions": json.dumps(suggestions_json, indent=2),
        "applied_changes": "",
    }


def apply_llm_suggestions(cem, llm_analysis):
    """
    Apply CEM optimizer parameter adjustments based on LLM suggestions - supports larger magnitude adjustments
    """
    applied_changes = []
    all_applied_successfully = True
    total_suggestions = 0
    successful_applications = 0

    try:
        suggestions = json.loads(llm_analysis["suggestions"])
        if "global_adjustments" in suggestions:
            globals_adj = suggestions["global_adjustments"]
            total_suggestions += len(globals_adj)

            if "smoothing_factor" in globals_adj:
                try:
                    old_val = cem.smoothing_factor
                    new_val = float(globals_adj["smoothing_factor"])
                    new_val = max(0.05, min(0.9, new_val))
                    cem.smoothing_factor = new_val
                    applied_changes.append(
                        f"Adjusted smoothing_factor: {old_val} -> {cem.smoothing_factor}"
                    )
                    successful_applications += 1
                except Exception as e:
                    applied_changes.append(f"Failed to adjust smoothing_factor: {str(e)}")
                    all_applied_successfully = False

            if "elite_fraction" in globals_adj:
                try:
                    old_val = cem.elite_fraction
                    new_val = float(globals_adj["elite_fraction"])
                    new_val = max(0.01, min(0.3, new_val))
                    cem.elite_fraction = new_val
                    applied_changes.append(
                        f"Adjusted elite_fraction: {old_val} -> {cem.elite_fraction}"
                    )
                    successful_applications += 1
                except Exception as e:
                    applied_changes.append(f"Failed to adjust elite_fraction: {str(e)}")
                    all_applied_successfully = False

        if "category_adjustments" in suggestions:
            category_adjustments = suggestions["category_adjustments"]
            total_suggestions += len(category_adjustments)

            for adj in category_adjustments:
                try:
                    cat_name = adj["name"]
                    if cat_name in cem.category_names:
                        idx = cem.category_names.index(cat_name)
                        category_success = True

                        if "mean_adjustment" in adj:
                            try:
                                old_mean = cem.mean[idx]
                                adjustment = float(adj["mean_adjustment"])
                                noise = np.random.normal(0, 0.05)
                                cem.mean[idx] += adjustment + noise
                                cem.mean[idx] = np.clip(
                                    cem.mean[idx], cem.min_weight, cem.max_weight
                                )
                                applied_changes.append(
                                    f"Adjusted '{cat_name}' mean: {old_mean:.4f} -> {cem.mean[idx]:.4f} (with random noise)"
                                )
                            except Exception as e:
                                applied_changes.append(
                                    f"Failed to adjust '{cat_name}' mean: {str(e)}"
                                )
                                category_success = False

                        if "std_adjustment" in adj:
                            try:
                                old_std = cem.std[idx]
                                adjustment = float(adj["std_adjustment"])
                                cem.std[idx] += adjustment
                                cem.std[idx] = max(0.05, min(0.8, cem.std[idx]))
                                applied_changes.append(
                                    f"Adjusted '{cat_name}' standard deviation: {old_std:.4f} -> {cem.std[idx]:.4f}"
                                )
                            except Exception as e:
                                applied_changes.append(
                                    f"Failed to adjust '{cat_name}' standard deviation: {str(e)}"
                                )
                                category_success = False

                        if category_success:
                            successful_applications += 1
                        else:
                            all_applied_successfully = False
                    else:
                        applied_changes.append(
                            f"Category '{cat_name}' does not exist in category list"
                        )
                        all_applied_successfully = False

                except Exception as e:
                    applied_changes.append(f"Error processing category adjustment: {str(e)}")
                    all_applied_successfully = False

        if "restart_categories" in suggestions:
            restart_categories = suggestions["restart_categories"]
            total_suggestions += len(restart_categories)

            for cat_name in restart_categories:
                try:
                    if cat_name in cem.category_names:
                        idx = cem.category_names.index(cat_name)
                        old_mean = cem.mean[idx]
                        old_std = cem.std[idx]

                        cem.mean[idx] = np.random.uniform(0.8, 1.2)
                        cem.std[idx] = np.random.uniform(0.4, 0.6)

                        applied_changes.append(
                            f"Restarted '{cat_name}' distribution: mean {old_mean:.4f}->{cem.mean[idx]:.4f}, std {old_std:.4f}->{cem.std[idx]:.4f}"
                        )
                        successful_applications += 1
                    else:
                        applied_changes.append(
                            f"Failed to restart category '{cat_name}': category does not exist"
                        )
                        all_applied_successfully = False
                except Exception as e:
                    applied_changes.append(f"Failed to restart '{cat_name}' distribution: {str(e)}")
                    all_applied_successfully = False

    except Exception as e:
        applied_changes.append(f"Error applying LLM suggestions: {str(e)}")
        all_applied_successfully = False

    llm_analysis["applied_changes"] = "\n".join(applied_changes)

    print(f"\n=== LLM Suggestion Application Results ===")
    print(f"Total suggestions: {total_suggestions}")
    print(f"Successfully applied: {successful_applications}")
    print(
        f"Application success rate: {successful_applications / total_suggestions * 100:.1f}%"
        if total_suggestions > 0
        else "Application success rate: 0.0%"
    )

    if all_applied_successfully and total_suggestions > 0:
        print("All LLM suggestions applied successfully!")
    elif successful_applications > 0:
        print(
            f"Partial LLM suggestions applied successfully ({successful_applications}/{total_suggestions})"
        )
    else:
        print("LLM suggestion application failed")

    return applied_changes


def optimize_category_weights_with_cem_city_adaptive(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    device,
    candidate_attention,
    expand_steps=5,
    fixed_buffer=200.0,
    n_iterations=20,
    n_samples=50,
    cem_samples=10,
    population_weight=0.33,
    housing_weight=0.33,
    gdp_weight=0.34,
    city=None,
    rl_topk=10,
    llm_type=None,
    llm_instruct=True,
    reward_model="mlp",
):

    # Determine if city uses single-task (population only) or triple-task reward
    is_single_task = city in ["Singapore", "NYC"]

    if is_single_task:
        print(
            f"\n--- Optimizing {len(set(poi_categories))} POI category weights using CEM (single-task population R² signal) for {city} ---"
        )
        return optimize_category_weights_with_cem_single_task(
            subgraphs,
            train_ids,
            region_gnn,
            projection_layer,
            large_graph,
            poi_locations,
            poi_tree,
            poi_categories,
            device,
            candidate_attention,
            expand_steps,
            fixed_buffer,
            n_iterations,
            n_samples,
            cem_samples,
            city,
            rl_topk,
            llm_type,
            llm_instruct,
            reward_model=reward_model,
        )
    else:
        print(
            f"\n--- Optimizing {len(set(poi_categories))} POI category weights using CEM (triple-task R² mixed signal) for {city} ---"
        )
        return optimize_category_weights_with_cem_triple_task(
            subgraphs,
            train_ids,
            region_gnn,
            projection_layer,
            large_graph,
            poi_locations,
            poi_tree,
            poi_categories,
            device,
            candidate_attention,
            expand_steps,
            fixed_buffer,
            n_iterations,
            n_samples,
            cem_samples,
            population_weight,
            housing_weight,
            gdp_weight,
            city,
            rl_topk,
            llm_type,
            llm_instruct,
            reward_model=reward_model,
        )


def optimize_category_weights_with_cem_single_task(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    device,
    candidate_attention,
    expand_steps=5,
    fixed_buffer=200.0,
    n_iterations=20,
    n_samples=50,
    cem_samples=10,
    city=None,
    rl_topk=10,
    llm_type=None,
    llm_instruct=True,
    reward_model="mlp",
):
    validate_region_roles(subgraphs, train_ids, "training")
    start_time = time.time()
    region_gnn.eval()
    projection_layer.eval()
    candidate_attention.eval()

    unique_categories = sorted(set(poi_categories))
    n_categories = len(unique_categories)
    category_to_idx = {cat: i for i, cat in enumerate(unique_categories)}

    print(f"Population task only for {city}")
    print(f"Fixed expansion steps: {expand_steps}, Fixed expansion distance: {fixed_buffer}m")
    print(f"CEM iterations: {n_iterations}, samples per round: {n_samples}")
    print(f"Early stopping: stop when population reward change < 0.001 for 4 consecutive rounds")

    cem = CEMOptimizer(
        n_categories=n_categories,
        category_names=unique_categories,
        elite_fraction=0.15,
        smoothing_factor=0.6,
        min_weight=1.0,
        max_weight=2.0,
    )

    early_stop_threshold = 0.001
    early_stop_patience = 3
    reward_history = []
    no_improvement_count = 0
    early_stopped = False

    if llm_instruct:
        if city is None:
            raise ValueError("City parameter must be specified when LLM guidance is enabled")
        if llm_type is None:
            raise ValueError("llm_type parameter must be specified when LLM guidance is enabled")

        suburban_dir = get_suburban_dir()
        llm_folder = os.path.join(get_output_dir(), city, llm_type)
        os.makedirs(llm_folder, exist_ok=True)

        global_history_path = os.path.join(
            llm_folder,
            f"cem_global_history_single_task_sample{cem_samples}_{n_iterations}_trainingOnly.txt",
        )
        with open(global_history_path, "w") as f:
            f.write("=== CEM Optimization Global History (Single-Task Population) ===\n\n")

        llm_analyses = []
        print(f"LLM type: {llm_type}")
        print(f"LLM analysis files will be saved to: {llm_folder}")
    else:
        llm_folder = None
        global_history_path = None
        llm_analyses = None
        print("Will execute pure CEM optimization without LLM guidance")

    # Execute CEM iterations
    for iteration in range(n_iterations):
        print(f"\nCEM iteration {iteration + 1}/{n_iterations}")

        sampled_weights_arr = cem.sample_weights(n_samples)
        rewards = []

        for sample_idx, weights_arr in enumerate(sampled_weights_arr):
            category_weights = {unique_categories[i]: weights_arr[i] for i in range(n_categories)}

            temp_subgraphs = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
            for region_id in train_ids:
                sg, region_shape, region_info = temp_subgraphs[region_id]
                orig_buffer = region_info["buffer"]
                region_info["buffer"] = fixed_buffer
                current_sg = sg
                for step in range(expand_steps):
                    current_sg, _, _, _, _ = rl_expand_region(
                        current_sg,
                        region_shape,
                        region_info["buffer"],
                        rl_topk,
                        region_gnn,
                        large_graph,
                        poi_locations,
                        poi_tree,
                        projection_layer,
                        candidate_attention,
                        is_training=False,
                        poi_categories=poi_categories,
                        category_weights=category_weights,
                    )
                    current_sg = update_connectivity(current_sg, poi_locations)

                temp_subgraphs[region_id] = (current_sg, region_shape, region_info)
                region_info["buffer"] = orig_buffer

            population_results = compute_population_r2(
                temp_subgraphs,
                train_ids,
                use_weights=True,
                category_weights=category_weights,
                poi_categories=poi_categories,
                city=city,
                reward_model=reward_model,
            )

            population_r2 = mixed_task_score(population_results, {"population_r2": 1.0})
            rewards.append(population_r2)

            if (sample_idx + 1) % 10 == 0 or sample_idx == n_samples - 1:
                print(f"  Samples {sample_idx + 1}/{n_samples}: Population R²={population_r2:.4f}")

        best_weights, best_reward = cem.update_distribution(
            sampled_weights_arr, np.array(rewards), iteration
        )

        current_round_best_idx = np.argmax(rewards)
        current_round_best_reward = rewards[current_round_best_idx]
        print(
            f"Iteration {iteration + 1} current round best reward: {current_round_best_reward:.4f}"
        )
        print(
            f"Iteration {iteration + 1} historical best weights current performance: {best_reward:.4f}"
        )

        reward_history.append(best_reward)

        if len(reward_history) >= 4:
            reward_change = reward_history[-1] - reward_history[-2]

            if reward_change < early_stop_threshold:
                no_improvement_count += 1
            else:
                no_improvement_count = 0

            if no_improvement_count >= early_stop_patience:
                print(f"Early stopping at iteration {iteration + 1} due to convergence")
                early_stopped = True
                break

        best_category_weights = {unique_categories[i]: best_weights[i] for i in range(n_categories)}

        temp_subgraphs_best = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
        for region_id in train_ids:
            sg, region_shape, region_info = temp_subgraphs_best[region_id]
            orig_buffer = region_info["buffer"]
            region_info["buffer"] = fixed_buffer

            current_sg = sg
            for step in range(expand_steps):
                current_sg, _, _, _, _ = rl_expand_region(
                    current_sg,
                    region_shape,
                    region_info["buffer"],
                    rl_topk,
                    region_gnn,
                    large_graph,
                    poi_locations,
                    poi_tree,
                    projection_layer,
                    candidate_attention,
                    is_training=False,
                    poi_categories=poi_categories,
                    category_weights=best_category_weights,
                )
                current_sg = update_connectivity(current_sg, poi_locations)

            temp_subgraphs_best[region_id] = (current_sg, region_shape, region_info)
            region_info["buffer"] = orig_buffer

        best_population_results = compute_population_r2(
            temp_subgraphs_best,
            train_ids,
            use_weights=True,
            category_weights=best_category_weights,
            poi_categories=poi_categories,
            city=city,
            reward_model=reward_model,
        )

        print("Top 10 category weights from historical best sample:")
        sorted_cats = sorted(best_category_weights.items(), key=lambda x: x[1], reverse=True)[:10]
        for cat, weight in sorted_cats:
            print(f"  {cat}: {weight:.4f}")

        if early_stopped:
            break
        if llm_instruct:
            if (iteration + 1) % 3 == 0:
                print(f"\n=== Round {iteration + 1}: LLM Analysis and Parameter Adjustment ===")
                current_summary_path = os.path.join(
                    llm_folder, f"cem_summary_round_{iteration + 1}_single_task.txt"
                )
                cem.summarize_training_info(max(0, iteration - 2), iteration, current_summary_path)

                llm_analysis = get_llm_analysis(
                    current_summary_path, global_history_path, llm_analyses, llm_type
                )
                llm_analyses.append(llm_analysis)

                print("LLM Analysis:")
                print(
                    llm_analysis["analysis"][:500] + "..."
                    if len(llm_analysis["analysis"]) > 500
                    else llm_analysis["analysis"]
                )

                if llm_analysis["suggestions"]:
                    applied_changes = apply_llm_suggestions(cem, llm_analysis)
                    print(f"Applied {len(applied_changes)} LLM suggestions")

                with open(global_history_path, "a") as f:
                    f.write(f"\n\n=== Round {iteration + 1} Analysis Summary ===\n")
                    f.write(llm_analysis["analysis"])
                    f.write(f"\n\nApplied Changes:\n{llm_analysis['applied_changes']}\n")
        else:
            print("LLM guidance disabled")

    print("\n=== CEM Optimization Complete (Single-Task Population) ===")
    if early_stopped:
        print(f"Optimization ended at round {iteration + 1} through early stopping mechanism")
        print(f"Best population reward: {cem.best_reward:.4f}")
        print(f"Reward history: {[f'{r:.4f}' for r in reward_history]}")
    else:
        print(f"Completed all {n_iterations} iterations")
        print(f"Best population reward: {cem.best_reward:.4f}")

    optimized_weights = {
        unique_categories[i]: cem.iteration_history[-1]["round_best_weights"][i]
        for i in range(n_categories)
    }

    temp_subgraphs_final = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
    for region_id in train_ids:
        sg, region_shape, region_info = temp_subgraphs_final[region_id]
        orig_buffer = region_info["buffer"]
        region_info["buffer"] = fixed_buffer

        current_sg = sg
        for step in range(expand_steps):
            current_sg, _, _, _, _ = rl_expand_region(
                current_sg,
                region_shape,
                region_info["buffer"],
                rl_topk,
                region_gnn,
                large_graph,
                poi_locations,
                poi_tree,
                projection_layer,
                candidate_attention,
                is_training=False,
                poi_categories=poi_categories,
                category_weights=optimized_weights,
            )
            current_sg = update_connectivity(current_sg, poi_locations)

        temp_subgraphs_final[region_id] = (current_sg, region_shape, region_info)
        region_info["buffer"] = orig_buffer

    final_population_results = compute_population_r2(
        temp_subgraphs_final,
        train_ids,
        use_weights=True,
        category_weights=optimized_weights,
        poi_categories=poi_categories,
        city=city,
        reward_model=reward_model,
    )

    print("Results using weights from the last completed CEM iteration:")
    print(
        f"  Population R² = {final_population_results['population_r2']:.4f} ± {final_population_results['population_r2_std']:.4f}"
    )
    print(
        f"  Population MAE = {final_population_results['population_mae']:.4f} ± {final_population_results['population_mae_std']:.4f}"
    )
    print(
        f"  Population RMSE = {final_population_results['population_rmse']:.4f} ± {final_population_results['population_rmse_std']:.4f}"
    )

    cem_duration = time.time() - start_time
    print(f"\nCEM optimization total time: {cem_duration:.2f}s ({cem_duration / 60:.2f}min)")

    suburban_dir = get_suburban_dir()
    if llm_instruct:
        save_path = os.path.join(
            get_output_dir(), city, f"optimized_category_weights_single_task_{llm_type}.pkl"
        )
    else:
        save_path = os.path.join(
            get_output_dir(), city, "optimized_category_weights_single_task_noLLM.pkl"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pkl.dump(
            {
                "optimized_weights": optimized_weights,
                "history": cem.iteration_history,
                "openai_model": os.environ["SUBURBAN_OPENAI_MODEL"]
                if llm_instruct and llm_type == "GPT"
                else None,
                "openai_reasoning_effort": os.environ.get("SUBURBAN_OPENAI_REASONING_EFFORT", "low")
                if llm_instruct and llm_type == "GPT"
                else None,
                "best_reward": cem.best_reward,
                "selection_rule": "final_iteration_best",
                "selected_iteration": len(cem.iteration_history),
                "selected_reward": float(cem.iteration_history[-1]["best_reward"]),
                "reward_history": reward_history,
                "final_results": final_population_results,
                "cem_params": {
                    "n_iterations": n_iterations,
                    "n_samples": n_samples,
                    "expand_steps": expand_steps,
                    "fixed_buffer": fixed_buffer,
                },
            },
            f,
        )
    print(f"Optimized category weights saved to: {save_path}")

    return optimized_weights


def optimize_category_weights_with_cem_triple_task(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    device,
    candidate_attention,
    expand_steps=5,
    fixed_buffer=200.0,
    n_iterations=20,
    n_samples=50,
    cem_samples=10,
    population_weight=0.33,
    housing_weight=0.33,
    gdp_weight=0.34,
    city=None,
    rl_topk=10,
    llm_type=None,
    llm_instruct=True,
    reward_model="mlp",
):
    validate_region_roles(subgraphs, train_ids, "training")
    start_time = time.time()
    region_gnn.eval()
    projection_layer.eval()
    candidate_attention.eval()

    unique_categories = sorted(set(poi_categories))
    n_categories = len(unique_categories)
    category_to_idx = {cat: i for i, cat in enumerate(unique_categories)}

    print(
        f"\n--- Optimizing {n_categories} POI category weights using CEM (triple-task R² mixed signal) ---"
    )
    print(
        f"Population task weight: {population_weight}, Housing task weight: {housing_weight}, GDP task weight: {gdp_weight}"
    )

    total_weight = population_weight + housing_weight + gdp_weight
    if abs(total_weight - 1.0) > 1e-6:
        print(f"Warning: weight sum is {total_weight:.6f}, not equal to 1.0, will normalize")
        population_weight = population_weight / total_weight
        housing_weight = housing_weight / total_weight
        gdp_weight = gdp_weight / total_weight
        print(
            f"Weights normalized: population task={population_weight:.3f}, housing task={housing_weight:.3f}, GDP task={gdp_weight:.3f}"
        )

    print(f"Fixed expansion steps: {expand_steps}, Fixed expansion distance: {fixed_buffer}m")
    print(f"CEM iterations: {n_iterations}, samples per round: {n_samples}")
    print(f"Early stopping: stop when mixed reward change < 0.001 for 4 consecutive rounds")

    cem = CEMOptimizer(
        n_categories=n_categories,
        category_names=unique_categories,
        elite_fraction=0.15,
        smoothing_factor=0.6,
        min_weight=1.0,
        max_weight=2.0,
    )

    early_stop_threshold = 0.001
    early_stop_patience = 3
    reward_history = []
    no_improvement_count = 0
    early_stopped = False

    if llm_instruct:
        if city is None:
            raise ValueError("City parameter must be specified when LLM guidance is enabled")
        if llm_type is None:
            raise ValueError("llm_type parameter must be specified when LLM guidance is enabled")

        suburban_dir = get_suburban_dir()
        llm_folder = os.path.join(get_output_dir(), city, llm_type)
        os.makedirs(llm_folder, exist_ok=True)

        global_history_path = os.path.join(
            llm_folder,
            f"cem_global_history_triple_task_sample{cem_samples}_{n_iterations}_trainingOnly.txt",
        )
        with open(global_history_path, "w") as f:
            f.write("=== CEM Optimization Global History (Triple-Task) ===\n\n")

        llm_analyses = []
        print(f"LLM type: {llm_type}")
        print(f"LLM analysis files will be saved to: {llm_folder}")
    else:
        llm_folder = None
        global_history_path = None
        llm_analyses = None
        print("Will execute pure CEM optimization without LLM guidance")

    # Execute CEM iterations
    for iteration in range(n_iterations):
        print(f"\nCEM iteration {iteration + 1}/{n_iterations}")

        sampled_weights_arr = cem.sample_weights(n_samples)
        rewards = []

        for sample_idx, weights_arr in enumerate(sampled_weights_arr):
            category_weights = {unique_categories[i]: weights_arr[i] for i in range(n_categories)}

            temp_subgraphs = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
            for region_id in train_ids:
                sg, region_shape, region_info = temp_subgraphs[region_id]
                orig_buffer = region_info["buffer"]
                region_info["buffer"] = fixed_buffer
                current_sg = sg
                for step in range(expand_steps):
                    new_sg, _, updated_region_emb, _, _ = rl_expand_region_with_dynamic_threshold(
                        current_sg,
                        region_shape,
                        fixed_buffer,
                        rl_topk,
                        region_gnn,
                        large_graph,
                        poi_locations,
                        poi_tree,
                        projection_layer,
                        candidate_attention,
                        is_training=False,
                        poi_categories=poi_categories,
                        category_weights=category_weights,
                        threshold_strategy="dynamic_mean",
                    )
                    if updated_region_emb is None:
                        break

                    current_sg = new_sg
                current_sg = update_connectivity(current_sg, poi_locations)
                temp_subgraphs[region_id] = (current_sg, region_shape, region_info)

                region_info["buffer"] = orig_buffer

            triple_task_results = compute_triple_task_r2(
                temp_subgraphs,
                train_ids,
                use_weights=True,
                category_weights=category_weights,
                poi_categories=poi_categories,
                reward_model=reward_model,
            )

            population_r2 = triple_task_results["population_r2"]
            housing_r2 = triple_task_results["housing_r2"]
            gdp_r2 = triple_task_results["gdp_r2"]
            mixed_reward = mixed_task_score(
                triple_task_results,
                dict(population_r2=population_weight, housing_r2=housing_weight, gdp_r2=gdp_weight),
            )

            rewards.append(mixed_reward)

            if (sample_idx + 1) % 10 == 0 or sample_idx == n_samples - 1:
                print(
                    f"Sample {sample_idx + 1}/{n_samples}: Population R²={population_r2:.4f}, Housing R²={housing_r2:.4f}, GDP R²={gdp_r2:.4f}, Mixed reward={mixed_reward:.4f}"
                )

        best_weights, best_reward = cem.update_distribution(
            sampled_weights_arr, np.array(rewards), iteration
        )

        current_round_best_idx = np.argmax(rewards)
        current_round_best_reward = rewards[current_round_best_idx]
        print(
            f"Iteration {iteration + 1} current round best reward: {current_round_best_reward:.4f}"
        )
        print(
            f"Iteration {iteration + 1} historical best weights current performance: {best_reward:.4f}"
        )

        reward_history.append(best_reward)

        if len(reward_history) >= 4:
            reward_change = reward_history[-1] - reward_history[-2]

            if reward_change < early_stop_threshold:
                no_improvement_count += 1
                print(
                    f"Round {iteration + 1}: mixed reward change {reward_change:.6f} < {early_stop_threshold} (consecutive no improvement rounds: {no_improvement_count}/{early_stop_patience})"
                )
            else:
                no_improvement_count = 0
                print(
                    f"Round {iteration + 1}: mixed reward change {reward_change:.6f} >= {early_stop_threshold} (reset consecutive count)"
                )

            if no_improvement_count >= early_stop_patience:
                print(
                    f"\nEarly stopping triggered! {early_stop_patience} consecutive rounds with mixed reward change < {early_stop_threshold}"
                )
                print(f"Early termination of CEM optimization at round {iteration + 1}")
                early_stopped = True

        best_category_weights = {unique_categories[i]: best_weights[i] for i in range(n_categories)}

        temp_subgraphs_best = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
        for region_id in train_ids:
            sg, region_shape, region_info = temp_subgraphs_best[region_id]
            orig_buffer = region_info["buffer"]
            region_info["buffer"] = fixed_buffer

            current_sg = sg
            for step in range(expand_steps):
                new_sg, _, updated_region_emb, _, _ = rl_expand_region_with_dynamic_threshold(
                    current_sg,
                    region_shape,
                    fixed_buffer,
                    rl_topk,
                    region_gnn,
                    large_graph,
                    poi_locations,
                    poi_tree,
                    projection_layer,
                    candidate_attention,
                    is_training=False,
                    poi_categories=poi_categories,
                    category_weights=best_category_weights,
                    threshold_strategy="dynamic_mean",
                )
                if updated_region_emb is None:
                    break
                current_sg = new_sg

            current_sg = update_connectivity(current_sg, poi_locations)
            temp_subgraphs_best[region_id] = (current_sg, region_shape, region_info)
            region_info["buffer"] = orig_buffer

        best_triple_results = compute_triple_task_r2(
            temp_subgraphs_best,
            train_ids,
            use_weights=True,
            category_weights=best_category_weights,
            poi_categories=poi_categories,
            reward_model=reward_model,
        )

        print("Top 10 category weights from historical best sample:")
        sorted_cats = sorted(best_category_weights.items(), key=lambda x: x[1], reverse=True)[:10]
        for cat, weight in sorted_cats:
            print(f"  {cat}: {weight:.4f}")

        if early_stopped:
            break
        if llm_instruct:
            if (iteration + 1) % 2 == 0 and iteration >= 3:
                print(f"\nLLM Analysis begins: ...")
                current_summary_path = os.path.join(
                    llm_folder,
                    f"cem_summary_triple_task_rounds_{iteration - 1}_to_{iteration + 1}_sample{cem_samples}_{n_iterations}_trainingOnly.txt",
                )
                summary = cem.summarize_training_info(
                    iteration - 2, iteration, current_summary_path
                )

                llm_analysis = get_llm_analysis(
                    current_summary_path, global_history_path, llm_analyses, llm_type
                )
                llm_analyses.append(llm_analysis)

                apply_llm_suggestions(cem, llm_analysis)

                with open(global_history_path, "a") as f:
                    f.write(
                        f"\n\n=== LLM Analysis #{(iteration + 1) // 2} (Rounds {iteration - 1} to {iteration + 1}) ===\n"
                    )
                    f.write(f"Current best mixed reward: {cem.best_reward:.4f}\n\n")
                    f.write("LLM Analysis:\n")
                    f.write(llm_analysis["analysis"])
                    f.write("\n\nLLM Suggestions:\n")
                    f.write(llm_analysis["suggestions"])
                    f.write("\n\nApplied Changes:\n")
                    f.write(llm_analysis["applied_changes"])
        else:
            llm_folder = None
            global_history_path = None
            llm_analyses = None

    print("\n=== CEM Optimization Complete (Triple-task) ===")
    if early_stopped:
        print(f"Optimization ended at round {iteration + 1} through early stopping mechanism")
        print(f"Best mixed reward: {cem.best_reward:.4f}")
        print(f"Reward history: {[f'{r:.4f}' for r in reward_history]}")
    else:
        print(f"Completed all {n_iterations} iterations")
        print(f"Best mixed reward: {cem.best_reward:.4f}")

    optimized_weights = {
        unique_categories[i]: cem.iteration_history[-1]["round_best_weights"][i]
        for i in range(n_categories)
    }

    temp_subgraphs_final = copy.deepcopy({rid: subgraphs[rid] for rid in train_ids})
    for region_id in train_ids:
        sg, region_shape, region_info = temp_subgraphs_final[region_id]
        orig_buffer = region_info["buffer"]
        region_info["buffer"] = fixed_buffer

        current_sg = sg
        for step in range(expand_steps):
            new_sg, _, updated_region_emb, _, _ = rl_expand_region_with_dynamic_threshold(
                current_sg,
                region_shape,
                fixed_buffer,
                rl_topk,
                region_gnn,
                large_graph,
                poi_locations,
                poi_tree,
                projection_layer,
                candidate_attention,
                is_training=False,
                poi_categories=poi_categories,
                category_weights=optimized_weights,
                threshold_strategy="dynamic_mean",
            )

            if updated_region_emb is None:
                break
            current_sg = new_sg

        current_sg = update_connectivity(current_sg, poi_locations)
        temp_subgraphs_final[region_id] = (current_sg, region_shape, region_info)
        region_info["buffer"] = orig_buffer

    final_triple_results = compute_triple_task_r2(
        temp_subgraphs_final,
        train_ids,
        use_weights=True,
        category_weights=optimized_weights,
        poi_categories=poi_categories,
        reward_model=reward_model,
    )

    print("Results using weights from the last completed CEM iteration:")
    print_triple_task_results(final_triple_results, "    ")
    print(f"  Selected iteration reward = {cem.iteration_history[-1]['best_reward']:.4f}")

    cem_duration = time.time() - start_time
    print(f"\nCEM optimization total time: {cem_duration:.2f}s ({cem_duration / 60:.2f}min)")

    suburban_dir = get_suburban_dir()
    if llm_instruct:
        save_path = os.path.join(
            get_output_dir(), city, f"optimized_category_weights_triple_task_{llm_type}.pkl"
        )
    else:
        save_path = os.path.join(
            get_output_dir(), city, "optimized_category_weights_triple_task_noLLM.pkl"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pkl.dump(
            {
                "weights": optimized_weights,
                "openai_model": os.environ["SUBURBAN_OPENAI_MODEL"]
                if llm_instruct and llm_type == "GPT"
                else None,
                "openai_reasoning_effort": os.environ.get("SUBURBAN_OPENAI_REASONING_EFFORT", "low")
                if llm_instruct and llm_type == "GPT"
                else None,
                "history": cem.iteration_history,
                "best_reward": cem.best_reward,
                "selection_rule": "final_iteration_best",
                "selected_iteration": len(cem.iteration_history),
                "selected_reward": float(cem.iteration_history[-1]["best_reward"]),
                "final_triple_results": final_triple_results,
                "population_weight": population_weight,
                "housing_weight": housing_weight,
                "early_stopped": early_stopped,
                "early_stop_iteration": iteration + 1 if early_stopped else None,
                "reward_history": reward_history,
                "early_stop_threshold": early_stop_threshold,
                "early_stop_patience": early_stop_patience,
            },
            f,
        )
    print(f"Optimized category weights saved to: {save_path}")

    return optimized_weights


def train_rl_rounds_with_city_adaptive_weights(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    rl_topk,
    rl_rounds,
    poi_categories,
    device,
    candidate_attention,
    category_weights,
    city=None,
    population_weight=0.33,
    housing_weight=0.33,
    gdp_weight=0.34,
    w1=1,
    w2=1,
    early_rounds=7,
    threshold_strategy="dynamic_adaptive",
    reward_model="mlp",
):

    # Determine if city uses single-task or triple-task evaluation
    is_single_task = city in ["Singapore", "NYC"]

    if is_single_task:
        print(f"\n--- Training RL rounds with single-task population reward for {city} ---")
        return train_rl_rounds_with_single_task_weights(
            subgraphs,
            train_ids,
            region_gnn,
            projection_layer,
            buffer_controller,
            large_graph,
            poi_locations,
            poi_tree,
            rl_topk,
            rl_rounds,
            poi_categories,
            device,
            candidate_attention,
            category_weights,
            w1,
            w2,
            early_rounds,
            threshold_strategy,
            city=city,
            reward_model=reward_model,
        )
    else:
        print(f"\n--- Training RL rounds with triple-task mixed reward for {city} ---")
        return train_rl_rounds_with_triple_task_weights(
            subgraphs,
            train_ids,
            region_gnn,
            projection_layer,
            buffer_controller,
            large_graph,
            poi_locations,
            poi_tree,
            rl_topk,
            rl_rounds,
            poi_categories,
            device,
            candidate_attention,
            category_weights,
            population_weight,
            housing_weight,
            gdp_weight,
            w1,
            w2,
            early_rounds,
            threshold_strategy,
            city=city,
            reward_model=reward_model,
        )


def train_rl_rounds_with_single_task_weights(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    rl_topk,
    rl_rounds,
    poi_categories,
    device,
    candidate_attention,
    category_weights,
    w1=1,
    w2=1,
    early_rounds=7,
    threshold_strategy="dynamic_mean",
    city=None,
    reward_model="mlp",
):
    validate_region_roles(subgraphs, train_ids, "training")
    return train_context_policy(
        subgraphs,
        train_ids,
        region_gnn,
        projection_layer,
        buffer_controller,
        large_graph,
        poi_locations,
        poi_tree,
        rl_topk,
        rl_rounds,
        poi_categories,
        device,
        candidate_attention,
        category_weights,
        {"population_r2": 1.0},
        city,
        threshold_strategy,
        reward_model=reward_model,
    )


def train_rl_rounds_with_triple_task_weights(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    rl_topk,
    rl_rounds,
    poi_categories,
    device,
    candidate_attention,
    category_weights,
    population_weight=0.33,
    housing_weight=0.33,
    gdp_weight=0.34,
    w1=1,
    w2=1,
    early_rounds=7,
    threshold_strategy="dynamic_mean",
    city=None,
    reward_model="mlp",
):
    validate_region_roles(subgraphs, train_ids, "training")
    return train_context_policy(
        subgraphs,
        train_ids,
        region_gnn,
        projection_layer,
        buffer_controller,
        large_graph,
        poi_locations,
        poi_tree,
        rl_topk,
        rl_rounds,
        poi_categories,
        device,
        candidate_attention,
        category_weights,
        dict(population_r2=population_weight, housing_r2=housing_weight, gdp_r2=gdp_weight),
        city,
        threshold_strategy,
        reward_model=reward_model,
    )


def compute_population_r2(
    subgraphs, region_ids, use_weights=False, category_weights=None, poi_categories=None,
    city=None, reward_model="mlp",
):
    # Legacy weight arguments affect selection upstream; they do not reweight BERT pooling.
    return evaluate_region_contexts(
        subgraphs, region_ids, city=city, single_task=True, reward_model=reward_model
    )


def compute_triple_task_r2(
    subgraphs, region_ids, use_weights=False, category_weights=None, poi_categories=None,
    reward_model="mlp",
):
    return evaluate_region_contexts(subgraphs, region_ids, reward_model=reward_model)


def compute_triple_task_r2_final_test(
    subgraphs, region_ids, use_weights=False, category_weights=None, poi_categories=None
):
    return evaluate_region_contexts(subgraphs, region_ids)


def print_triple_task_results(triple_results, prefix=""):
    print(f"{prefix}Population prediction:")
    print(
        f"  R² = {triple_results['population_r2']:.4f}(±{triple_results['population_r2_std']:.4f})"
    )
    print(
        f"  MAE = {triple_results['population_mae']:.4f}(±{triple_results['population_mae_std']:.4f})"
    )
    print(
        f"  RMSE = {triple_results['population_rmse']:.4f}(±{triple_results['population_rmse_std']:.4f})"
    )
    print(f"{prefix}Housing price prediction:")
    print(f"  R² = {triple_results['housing_r2']:.4f}(±{triple_results['housing_r2_std']:.4f})")
    print(f"  MAE = {triple_results['housing_mae']:.4f}(±{triple_results['housing_mae_std']:.4f})")
    print(
        f"  RMSE = {triple_results['housing_rmse']:.4f}(±{triple_results['housing_rmse_std']:.4f})"
    )

    if "gdp_r2" in triple_results:
        print(f"{prefix}GDP prediction:")
        print(f"  R² = {triple_results['gdp_r2']:.4f}(±{triple_results['gdp_r2_std']:.4f})")
        print(f"  MAE = {triple_results['gdp_mae']:.4f}(±{triple_results['gdp_mae_std']:.4f})")
        print(f"  RMSE = {triple_results['gdp_rmse']:.4f}(±{triple_results['gdp_rmse_std']:.4f})")


def testing_phase_with_triple_tasks_enhanced(
    subgraphs,
    test_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    norm_mean_12,
    norm_std_12,
    device,
    category_weights,
    population_weight=0.33,
    housing_weight=0.33,
    gdp_weight=0.34,
    test_rounds=10,
    rl_topk=10,
    candidate_attention=None,
    city=None,
    mode=None,
):
    validate_region_roles(subgraphs, test_ids, "evaluation")
    return fixed_policy_inference(
        subgraphs,
        test_ids,
        region_gnn,
        projection_layer,
        buffer_controller,
        large_graph,
        poi_locations,
        poi_tree,
        poi_categories,
        norm_mean_12,
        norm_std_12,
        device,
        category_weights,
        test_rounds,
        rl_topk,
        candidate_attention,
        city,
        dict(population_r2=population_weight, housing_r2=housing_weight, gdp_r2=gdp_weight),
        False,
    )


def test_openai_api(llm_type="GPT"):
    print(f"Testing {llm_type} API connection...")
    try:
        if llm_type == "GPT":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                print("OPENAI_API_KEY is not set. Skipping GPT API test.")
                return False
            client = openai.OpenAI(api_key=api_key)
            model_name = os.environ["SUBURBAN_OPENAI_MODEL"]
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": "Simple test: Reply 'API working normally'."}
                ],
                max_completion_tokens=1024,
                reasoning_effort=os.environ.get("SUBURBAN_OPENAI_REASONING_EFFORT", "low"),
            )
            result = response.choices[0].message.content
            print(f"GPT API test successful! Response: {result}")
        elif llm_type == "DeepSeek":
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                print("DEEPSEEK_API_KEY is not set. Skipping DeepSeek API test.")
                return False
            client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com/v1")
            response = client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[
                    {
                        "role": "system",
                        "content": "You are DeepSeek-R1, I am trying to call you via API for simple question answering",
                    },
                    {
                        "role": "user",
                        "content": "Simple test: Please reply 'DeepSeek-R1 API working normally'",
                    },
                ],
                max_tokens=200,
                stream=False,
            )
            result = response.choices[0].message.content
            print(f"DeepSeek API test successful! Response: {result}")
        return True
    except Exception as e:
        print(
            f"{llm_type} API test failed: {type(e).__name__}, status={getattr(e, 'status_code', None)}"
        )
        return False


def testing_phase_with_single_task_enhanced(
    subgraphs,
    test_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    norm_mean_tensor,
    norm_std_tensor,
    device,
    optimized_weights,
    test_rounds=10,
    rl_topk=40,
    candidate_attention=None,
    city="Singapore",
    mode="total",
):
    validate_region_roles(subgraphs, test_ids, "evaluation")
    return fixed_policy_inference(
        subgraphs,
        test_ids,
        region_gnn,
        projection_layer,
        buffer_controller,
        large_graph,
        poi_locations,
        poi_tree,
        poi_categories,
        norm_mean_tensor,
        norm_std_tensor,
        device,
        optimized_weights,
        test_rounds,
        rl_topk,
        candidate_attention,
        city,
        {"population_r2": 1.0},
        True,
    )


def make_region_split(region_ids, manifest_path, seed=42):
    """One persisted partition, independent of POI retention and task labels."""
    ids = [value.item() if isinstance(value, np.generic) else value for value in region_ids]
    if len(ids) != len(set(ids)) or len(ids) < 10:
        raise ValueError("Region splitting requires at least ten unique region IDs")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("seed") != seed or manifest.get("training_fraction") != 0.1:
            raise ValueError("Existing split has different settings; select another split manifest")
        training = manifest["training_region_ids"]
        evaluation = manifest["evaluation_region_ids"]
    else:
        ordered = sorted(ids, key=lambda value: (type(value).__name__, repr(value)))
        random.Random(seed).shuffle(ordered)
        training, evaluation = ordered[: len(ids) // 10], ordered[len(ids) // 10 :]
        manifest = dict(
            seed=seed,
            training_fraction=0.1,
            training_region_ids=training,
            evaluation_region_ids=evaluation,
            purpose="Same training IDs for buffer warmup, RL and CEM; evaluation IDs never supply policy feedback",
        )
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        with open(manifest_path, "x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    if (
        len(training) != len(ids) // 10
        or len(evaluation) != len(ids) - len(training)
        or len(training) != len(set(training))
        or len(evaluation) != len(set(evaluation))
        or set(training) & set(evaluation)
        or set(training) | set(evaluation) != set(ids)
    ):
        raise ValueError(
            "Invalid/stale split: groups must be disjoint and cover exactly the current region IDs"
        )
    return training, evaluation


def validate_region_roles(subgraphs, region_ids, expected):
    if not region_ids or len(region_ids) != len(set(region_ids)):
        raise ValueError("Region subset must be nonempty and contain unique IDs")
    wrong = [rid for rid in region_ids if subgraphs[rid][2].get("protocol_role") != expected]
    if wrong:
        raise ValueError(
            f"{expected} operation received regions outside its partition: {wrong[:5]}"
        )


def update_buffer_ppo(
    controller,
    optimizer,
    states,
    raw_actions,
    old_log_probs,
    advantages,
    clip_epsilon=0.2,
    epochs=4,
):
    """PPO-style clipped actor objective with the paper's EMA advantage (no critic)."""
    if not 0.0 < clip_epsilon < 1.0 or epochs < 1:
        raise ValueError("Invalid PPO clipping interval or number of update epochs")
    states, raw_actions = states.detach(), raw_actions.detach()
    old_log_probs, advantages = old_log_probs.detach(), advantages.detach()
    if any(tensor.shape != old_log_probs.shape for tensor in (raw_actions, advantages)):
        raise ValueError(
            "Buffer actions, behavior log probabilities and advantages must have identical shapes"
        )
    if any(
        not torch.isfinite(tensor).all()
        for tensor in (states, raw_actions, old_log_probs, advantages)
    ):
        raise ValueError("Non-finite buffer rollout")
    losses = []
    if not torch.any(advantages != 0):
        optimizer.zero_grad(set_to_none=True)
        return 0.0
    for _ in range(epochs):
        new_log_probs = controller.log_prob(states, raw_actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        unclipped = ratio * advantages
        clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
        loss = -torch.minimum(unclipped, clipped).mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite PPO loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            controller.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def initialize_spatial_states(subgraphs, initial_buffer, max_rounds, grid_size=100.0):
    """Fix each region's grid before learning; projected coordinates are in metres."""
    if initial_buffer <= 0 or grid_size <= 0 or max_rounds < 0:
        raise ValueError("Invalid fixed-grid configuration")
    max_radius = initial_buffer * 1.3**max_rounds
    for sg, shape, info in subgraphs.values():
        min_x, min_y, max_x, max_y = shape.bounds
        # The fixed rectangular neighborhood contains every possible capped expansion.
        low = np.floor(np.array([min_y - max_radius, min_x - max_radius]) / grid_size).astype(
            np.int64
        )
        high = np.floor(np.array([max_y + max_radius, max_x + max_radius]) / grid_size).astype(
            np.int64
        )
        sg.coverage_grid_bounds = tuple(int(value) for value in (*low, *high))
        sg.coverage_grid_resolution = float(grid_size)
        info["fixed_grid_size"] = float(grid_size)
        info["initial_buffer"] = float(info["buffer"])


def selection_proxy_losses(
    region_emb, projected_candidates, attention_scores, category_weights, selected_positions
):
    """CE proxies for a deterministic selected set, not sampled-action log probabilities.

    Encoding inputs to attention are detached by the caller. Thus its CE has no
    GAT/projection path; encoder CE uses only the weighted dot-product logits.
    Both losses normalize over ALL candidates, including when one is selected.
    """
    if not selected_positions:
        return None, None
    target = attention_scores.new_zeros(attention_scores.shape)
    target[selected_positions] = 1.0 / len(selected_positions)
    target = target.detach()
    weighted_attention = attention_scores * category_weights
    probability = weighted_attention / weighted_attention.sum().clamp_min(1e-12)
    attention_ce = -(target * probability.clamp_min(1e-12).log()).sum()
    encoder_logits = torch.mv(projected_candidates, region_emb) * category_weights
    encoder_ce = -(target * torch.log_softmax(encoder_logits, dim=0)).sum()
    return encoder_ce, attention_ce


class ModuleRewardBaseline:
    def __init__(self):
        self.history = []
        self.value = 0.0

    def advantages(self, rewards):
        rewards = np.asarray(rewards, dtype=float)
        if not np.isfinite(rewards).all():
            raise ValueError("Non-finite module reward")
        gamma = 0.5
        if len(self.history) >= 2:
            ratio = abs(self.history[-1] - self.history[-2]) / (abs(self.history[-1]) + 1e-8)
            gamma = 1.0 / (1.0 + math.exp(-min(ratio, 700.0)))
        self.value = gamma * self.value + (1.0 - gamma) * float(rewards.mean())
        self.history.append(float(rewards.mean()))
        return rewards - self.value


def historical_std(history):
    sigma = float(np.std(history)) if len(history) >= 2 else 1.0
    return sigma if sigma > 1e-8 else 1.0


def mixed_task_score(results, weights):
    if (
        any(value < 0 or not math.isfinite(value) for value in weights.values())
        or sum(weights.values()) <= 0
    ):
        raise ValueError("Task weights must be finite, nonnegative, and not all zero")
    active = [(key, weight) for key, weight in weights.items() if weight > 0]
    if any(not math.isfinite(float(results[key])) for key, _ in active):
        raise ValueError(
            "An active feedback task has invalid CV results; at least ten labeled regions are needed"
        )
    return sum(float(results[key]) * weight for key, weight in active) / sum(
        weight for _, weight in active
    )


def module_proxy_step(optimizer, parameters, losses, advantages):
    """Weight negative trajectory log probability or cross-entropy by detached advantage."""
    parameters = list(parameters)
    if len(losses) != len(advantages):
        raise ValueError("Each regional proxy loss requires its matching advantage")
    optimizer.zero_grad(set_to_none=True)
    terms = [
        loss * float(advantage)
        for loss, advantage in zip(losses, advantages)
        if loss is not None and float(advantage) != 0.0
    ]
    if not terms:
        return 0.0
    loss = torch.stack(terms).mean()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite advantage-weighted proxy loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if float(norm) > 0:
        optimizer.step()
    return float(loss.detach())


def normalized_state(sg, info, poi_categories, mean, std, device):
    raw = torch.tensor(
        [
            [
                ret_cell_coverage(sg),
                ret_saturation_reward_dynamic(sg, poi_categories),
                info["buffer"],
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    reference_buffer = float(info.get("initial_buffer", 500.0))
    if reference_buffer <= 0:
        raise ValueError("Initial buffer scale must be positive")
    return torch.cat(((raw[:, :2] - mean) / (std + 1e-8), raw[:, 2:] / reference_buffer), dim=1)


def train_context_policy(
    subgraphs,
    train_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    rl_topk,
    rl_rounds,
    poi_categories,
    device,
    candidate_attention,
    category_weights,
    task_weights,
    city=None,
    threshold_strategy="dynamic_mean",
    reward_model="mlp",
):
    validate_region_roles(subgraphs, train_ids, "training")
    if rl_rounds < 1:
        raise ValueError("RL requires at least one round")
    enc_params = list(region_gnn.parameters()) + list(projection_layer.parameters())
    optimizer_encoder = torch.optim.Adam(enc_params, lr=0.001)
    optimizer_attention = torch.optim.Adam(candidate_attention.parameters(), lr=0.001)
    optimizer_buffer = torch.optim.Adam(buffer_controller.parameters(), lr=0.001)
    mean, std = compute_norm_stats(subgraphs, poi_categories, train_ids)
    mean = torch.as_tensor(mean[:2], dtype=torch.float32, device=device)
    std = torch.as_tensor(std[:2], dtype=torch.float32, device=device)
    histories = {key: [] for key in ("coverage", "saturation", "downstream", "buffer")}
    baselines = {key: ModuleRewardBaseline() for key in ("encoder", "attention", "buffer")}

    def feedback():
        validate_region_roles(subgraphs, train_ids, "training")
        with torch.no_grad():
            if city in ("Singapore", "NYC"):
                result = compute_population_r2(
                    subgraphs, train_ids, True, category_weights, poi_categories, city,
                    reward_model=reward_model,
                )
            else:
                result = compute_triple_task_r2(
                    subgraphs, train_ids, True, category_weights, poi_categories,
                    reward_model=reward_model,
                )
        return mixed_task_score(result, task_weights)

    previous_score = feedback()
    training_log = []
    for round_index in range(rl_rounds):
        for module in (region_gnn, projection_layer, candidate_attention, buffer_controller):
            module.train()
        encoder_losses, attention_losses = [], []
        states, actions, behavior_log_probs = [], [], []
        delta_cov, delta_sat, delta_buf, buffer_before = [], [], [], []
        for rid in train_ids:
            sg, shape, info = subgraphs[rid]
            old_cov = ret_cell_coverage(sg)
            old_sat = ret_saturation_reward_dynamic(sg, poi_categories)
            old_buffer = float(info["buffer"])
            state = normalized_state(sg, info, poi_categories, mean, std, device)
            with torch.no_grad():
                positive_action, raw_action, old_log_prob = buffer_controller.sample_action(state)
            # The sampled buffer action is executed BEFORE measuring its consequences.
            growth = float(positive_action.item())
            if not math.isfinite(growth):
                raise ValueError("Non-finite sampled buffer growth")
            growth = min(max(growth, 0.0), 0.3 * old_buffer)
            info["buffer"] = old_buffer + growth
            expanded, _, _, encoder_ce, attention_ce = rl_expand_region_with_dynamic_threshold(
                sg,
                shape,
                info["buffer"],
                rl_topk,
                region_gnn,
                large_graph,
                poi_locations,
                poi_tree,
                projection_layer,
                candidate_attention,
                True,
                poi_categories,
                category_weights,
                threshold_strategy,
            )
            expanded = update_connectivity(expanded, poi_locations)
            info["last_expansion_count"] = len(expanded.orig_indices) - len(sg.orig_indices)
            subgraphs[rid] = (expanded, shape, info)
            encoder_losses.append(encoder_ce)
            attention_losses.append(attention_ce)
            states.append(state.detach())
            actions.append(raw_action.detach())
            behavior_log_probs.append(old_log_prob.detach())
            delta_cov.append(ret_cell_coverage(expanded) - old_cov)
            delta_sat.append(ret_saturation_reward_dynamic(expanded, poi_categories) - old_sat)
            delta_buf.append(growth)
            buffer_before.append(old_buffer)

        current_score = feedback()
        downstream_delta = current_score - previous_score
        # Statistics use preceding TRAINING history only, never evaluation labels.
        spatial_reward = np.asarray(delta_cov) / historical_std(histories["coverage"]) + np.asarray(
            delta_sat
        ) / historical_std(histories["saturation"])
        task_reward = downstream_delta / historical_std(histories["downstream"])
        growth = np.asarray(delta_buf)
        buffer_reward = (
            task_reward
            + buffer_controller.alpha_buf * growth / historical_std(histories["buffer"])
            - np.maximum(growth - buffer_controller.beta_buf * np.asarray(buffer_before), 0.0)
        )
        encoder_advantage = baselines["encoder"].advantages(spatial_reward)
        attention_advantage = baselines["attention"].advantages(
            np.full(len(train_ids), task_reward)
        )
        buffer_advantage = baselines["buffer"].advantages(buffer_reward)

        buffer_loss = update_buffer_ppo(
            buffer_controller,
            optimizer_buffer,
            torch.cat(states),
            torch.cat(actions),
            torch.cat(behavior_log_probs),
            torch.tensor(buffer_advantage, dtype=torch.float32, device=device).reshape(-1, 1),
            buffer_controller.ppo_clip,
            buffer_controller.ppo_epochs,
        )
        attention_loss = module_proxy_step(
            optimizer_attention,
            candidate_attention.parameters(),
            attention_losses,
            attention_advantage,
        )
        encoder_loss = module_proxy_step(
            optimizer_encoder, enc_params, encoder_losses, encoder_advantage
        )
        histories["coverage"].extend(delta_cov)
        histories["saturation"].extend(delta_sat)
        histories["buffer"].extend(delta_buf)
        histories["downstream"].append(downstream_delta)
        previous_score = current_score
        record = dict(
            round=round_index + 1,
            training_score=current_score,
            downstream_delta=downstream_delta,
            buffer_loss=buffer_loss,
            attention_loss=attention_loss,
            encoder_loss=encoder_loss,
            encoder_reward_mean=float(np.mean(spatial_reward)),
            attention_reward=task_reward,
            buffer_reward_mean=float(np.mean(buffer_reward)),
        )
        training_log.append(record)
        print(json.dumps(record))

    if city:
        output = os.path.join(get_output_dir(), city)
        os.makedirs(output, exist_ok=True)
        tag = "_".join(
            f"{name.replace('_r2', '')}{weight:g}" for name, weight in task_weights.items()
        )
        with open(os.path.join(output, f"rl_training_{tag}.json"), "w", encoding="utf-8") as handle:
            json.dump(training_log, handle, indent=2)
        torch.save(
            dict(
                region_gnn=region_gnn.state_dict(),
                projection=projection_layer.state_dict(),
                attention=candidate_attention.state_dict(),
                buffer=buffer_controller.state_dict(),
                training_region_ids=list(train_ids),
                norm_mean=mean,
                norm_std=std,
                task_weights=task_weights,
                reward_model=reward_model,
                alpha_buf=buffer_controller.alpha_buf,
                beta_buf=buffer_controller.beta_buf,
                ppo_clip=buffer_controller.ppo_clip,
                ppo_epochs=buffer_controller.ppo_epochs,
            ),
            os.path.join(output, f"rl_policy_{tag}.pt"),
        )
    return subgraphs, mean, std


def evaluate_region_contexts(subgraphs, region_ids, city=None, single_task=False, reward_model="mlp"):
    tasks = [("population", "population", "pop")]
    if not single_task:
        tasks += [("housing", "house_price", "house"), ("gdp", "gdp", "gdp")]
    outputs = {}
    for task, label_key, embedding_key in tasks:
        features, labels = [], []
        for rid in region_ids:
            sg, _, info = subgraphs[rid]
            label = info.get(label_key)
            if (
                label is None
                or not math.isfinite(float(label))
                or float(label) <= 0
                or not sg.x.size(0)
            ):
                continue
            # Category weights alter actions, not the final frozen BERT average.
            embedding = compute_region_representation_avg(sg.x).detach().cpu().numpy()
            if not np.isfinite(embedding).all():
                raise ValueError(f"Non-finite region embedding for {rid}")
            features.append(embedding)
            labels.append(
                float(label) * (1000 if city == "Singapore" and task == "population" else 1)
            )
        if features:
            features = np.stack(features)
            statistics = evaluate_repeat_5fold(
                features, np.array(labels), repeats=5, reward_model=reward_model
            )
        else:
            statistics = {
                f"{metric}_{stat}": float("nan")
                for metric in ("r2", "mae", "rmse")
                for stat in ("mean", "std")
            }
        for metric in ("r2", "mae", "rmse"):
            outputs[f"{task}_{metric}"] = statistics[f"{metric}_mean"]
            outputs[f"{task}_{metric}_std"] = statistics[f"{metric}_std"]
        outputs[f"{embedding_key}_embeddings"] = features if len(features) else None
    return outputs


def fixed_policy_inference(
    subgraphs,
    test_ids,
    region_gnn,
    projection_layer,
    buffer_controller,
    large_graph,
    poi_locations,
    poi_tree,
    poi_categories,
    norm_mean,
    norm_std,
    device,
    category_weights,
    test_rounds,
    rl_topk,
    candidate_attention,
    city,
    task_weights,
    single_task,
):
    validate_region_roles(subgraphs, test_ids, "evaluation")
    if test_rounds < 0:
        raise ValueError("Inference round count cannot be negative")
    for module in (region_gnn, projection_layer, buffer_controller, candidate_attention):
        module.eval()

    def evaluate():
        if single_task:
            return compute_population_r2(
                subgraphs, test_ids, True, category_weights, poi_categories, city
            )
        return compute_triple_task_r2_final_test(
            subgraphs, test_ids, True, category_weights, poi_categories
        )

    round_results = []
    with torch.no_grad():
        initial_results = evaluate()
        for round_index in range(test_rounds):
            # Neither task labels nor evaluation metrics feed this action loop.
            for rid in test_ids:
                sg, shape, info = subgraphs[rid]
                state = normalized_state(sg, info, poi_categories, norm_mean, norm_std, device)
                delta, _ = buffer_controller(state)
                value = float(delta.item())
                if not math.isfinite(value):
                    raise ValueError("Non-finite deterministic buffer action")
                info["buffer"] += min(max(value, 0.0), 0.3 * info["buffer"])
                expanded, _, _, _, _ = rl_expand_region_with_dynamic_threshold(
                    sg,
                    shape,
                    info["buffer"],
                    rl_topk,
                    region_gnn,
                    large_graph,
                    poi_locations,
                    poi_tree,
                    projection_layer,
                    candidate_attention,
                    False,
                    poi_categories,
                    category_weights,
                    threshold_strategy="dynamic_mean",
                )
                info["last_expansion_count"] = len(expanded.orig_indices) - len(sg.orig_indices)
                subgraphs[rid] = (update_connectivity(expanded, poi_locations), shape, info)
            result = evaluate()
            round_results.append(dict(round=round_index + 1, results_with_weights=result))
            print(f"Fixed-policy inference round {round_index + 1}/{test_rounds}")
        final_results = (
            round_results[-1]["results_with_weights"] if round_results else initial_results
        )

        embeddings = {}
        for rid in test_ids:
            sg, _, info = subgraphs[rid]
            if not sg.x.size(0):
                continue
            # Same frozen, unweighted BERT average as downstream evaluation.
            embedding = compute_region_representation_avg(sg.x)
            embeddings[rid] = dict(
                embedding=embedding.cpu().numpy(),
                num_pois=len(sg.orig_indices),
                buffer=info["buffer"],
                population=info.get("population"),
                house_price=info.get("house_price"),
                gdp=info.get("gdp"),
            )

    output = dict(
        initial_results_with_weights=initial_results,
        final_results_with_weights=final_results,
        round_by_round_results=round_results,
        category_weights=category_weights,
        task_weights=task_weights,
        evaluation_region_ids=list(test_ids),
        fixed_expansion_rounds=test_rounds,
        policy_updated_during_inference=False,
    )
    if city:
        directory = os.path.join(get_output_dir(), city)
        os.makedirs(directory, exist_ok=True)
        kind = "single_task" if single_task else "triple_task"
        tag = "_".join(
            f"{key.replace('_r2', '')}{weight:g}" for key, weight in task_weights.items()
        )
        # Distinct task runs in run_SubUrban.sh must not overwrite each other.
        for filename, contents in (
            (f"enhanced_{kind}_test_results_{tag}.pkl", output),
            (f"SubUrban_{kind}_emb_{tag}.pkl", embeddings),
        ):
            with open(os.path.join(directory, filename), "wb") as handle:
                pkl.dump(contents, handle)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--city", type=str, default="Beijing", choices=["Beijing", "Shanghai", "Singapore", "NYC"]
    )
    # parser.add_argument('--dataset', type=str, default='Gaode', choices=['Meituan', 'Gaode','OSM'])
    parser.add_argument("--top_k", type=int, default=8000, help="number of top-k POIs to consider")
    parser.add_argument("--drop", type=str, choices=["BM25", "random"], default="BM25")
    parser.add_argument("--version", type=str, default="keywords_kmeans")
    parser.add_argument(
        "--filter_mode", type=str, choices=["bm25", "info_gain", "random"], default="bm25"
    )
    parser.add_argument("--ig_ratio", type=float, default=0.3)
    parser.add_argument("--ig_alpha", type=float, default=1.0)
    parser.add_argument("--ig_beta", type=float, default=1.0)
    parser.add_argument(
        "--candidate_buffer", type=float, default=500, help="Initial Candidate buffer distance (m)"
    )
    parser.add_argument(
        "--rl_topk", type=int, default=50, help="Number of candidate POIs to add in each expansion"
    )
    parser.add_argument("--rl_rounds", type=int, default=10, help="Number of RL rounds")
    parser.add_argument(
        "--test_rounds",
        type=int,
        default=10,
        help="Fixed inference expansion rounds, independent of RL training rounds",
    )
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument(
        "--region_split_path",
        default=None,
        help="Persist/reuse the same 10/90 region ID manifest across tasks",
    )
    parser.add_argument("--alpha_buf", type=float, default=0.1)
    parser.add_argument("--beta_buf", type=float, default=0.2)
    parser.add_argument("--ppo_clip", type=float, default=0.2)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument(
        "--grid_size", type=float, default=100.0, help="Fixed grid cell width in projected metres"
    )

    parser.add_argument(
        "--w1",
        type=float,
        default=1,
        help="Legacy compatibility; paper rewards use historical-standard-deviation normalization",
    )
    parser.add_argument(
        "--w2",
        type=float,
        default=1.0,
        help="Legacy compatibility; local rewards use unit normalized coverage/entropy terms",
    )
    parser.add_argument(
        "--cem_iterations",
        type=int,
        default=15,
        help="Maximum CEM iterations (early stopping may end sooner)",
    )
    parser.add_argument(
        "--cem_samples", type=int, default=30, help="Number of CEM samples per iteration"
    )
    parser.add_argument(
        "--expand_steps", type=int, default=1, help="Fixed number of expansion steps for CEM"
    )
    parser.add_argument(
        "--fixed_buffer", type=float, default=500.0, help="Fixed buffer distance for CEM"
    )
    parser.add_argument(
        "--population_weight",
        type=float,
        default=0.33,
        help="Weight for population task in mixed reward",
    )
    parser.add_argument(
        "--housing_weight", type=float, default=0.33, help="Weight for housing task in mixed reward"
    )
    parser.add_argument(
        "--gdp_weight", type=float, default=0.34, help="Weight for GDP task in mixed reward"
    )
    parser.add_argument("--llm_type", type=str, choices=["GPT", "DeepSeek"], default="GPT")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["total", "no_train", "no_cem"],
        default="total",
        help="Execution mode: total=all stages, no_train=skip CEM and RL training",
    )
    parser.add_argument(
        "--disable_llm",
        action="store_true",
        default=False,
        help="Disable LLM instruction during CEM optimization",
    )
    parser.add_argument(
        "--reward-model", choices=("mlp", "rf"), default="mlp",
        help="Regressor for CEM and RL feedback. Frozen vectors are always evaluated with an MLP.",
    )
    args = parser.parse_args()
    print(f"Policy reward model: {args.reward_model}")
    if args.w1 != 1 or args.w2 != 1:
        parser.error(
            "Legacy w1/w2 scaling is incompatible with the normalized paper rewards; use alpha_buf/beta_buf for buffer control"
        )
    random.seed(args.split_seed)
    np.random.seed(args.split_seed)
    torch.manual_seed(args.split_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    city = args.city
    city_short = city_abbr(city)
    # dataset = args.dataset
    top_k = args.top_k
    drop = args.drop
    version = args.version
    filter_mode = args.filter_mode
    ig_ratio = args.ig_ratio
    ig_alpha = args.ig_alpha
    ig_beta = args.ig_beta
    initial_candidate_buffer = args.candidate_buffer
    rl_topk = args.rl_topk
    rl_rounds = args.rl_rounds
    w1 = args.w1
    w2 = args.w2
    llm_type = args.llm_type
    mode = args.mode

    # CEM-related parameters
    cem_iterations = args.cem_iterations
    cem_samples = args.cem_samples
    expand_steps = args.expand_steps
    fixed_buffer = args.fixed_buffer
    llm_instruct = not args.disable_llm

    # Triple Tasks parameters
    population_weight = args.population_weight
    housing_weight = args.housing_weight
    gdp_weight = args.gdp_weight

    if city in ["Beijing", "Shanghai"]:
        dataset = "Gaode"
    elif city in ["Singapore", "NYC"]:
        dataset = "OSM"
    total_start_time = time.time()

    total_weight = population_weight + housing_weight + gdp_weight
    if abs(total_weight - 1.0) > 1e-6:
        print(f"Weight sum is {total_weight:.6f}, will normalize")
        population_weight = population_weight / total_weight
        housing_weight = housing_weight / total_weight
        gdp_weight = gdp_weight / total_weight
        print(
            f"Weights normalized: Population task={population_weight:.3f}, Housing task={housing_weight:.3f}, GDP task={gdp_weight:.3f}"
        )
    else:
        print(
            f"Weight settings: Population task={population_weight:.3f}, Housing task={housing_weight:.3f}, GDP task={gdp_weight:.3f}"
        )

    print(f"\n=== Execution Mode: {mode} ===")
    if mode == "total":
        print("Will execute all phases: CEM optimization + RL training + Test")
    elif mode == "no_train":
        print(
            "Will skip CEM and RL training phases, only execute: Pre-train Buffer + Random expansion test"
        )
    elif mode == "no_cem":
        print("Will skip CEM phase, only execute: Pre-train Buffer + RL training + Expansion test")

    suburban_dir = get_suburban_dir()
    if filter_mode == "info_gain":
        poi_path = os.path.join(
            suburban_dir,
            "data",
            dataset,
            "projected",
            city,
            f"poi_infogain_ratio{ig_ratio}_alpha{ig_alpha}_beta{ig_beta}.txt",
        )
        poi_embeddings_path = os.path.join(
            suburban_dir,
            "embs",
            "BERT",
            city,
            f"poi_embeddings_infogain_ratio{ig_ratio}_alpha{ig_alpha}_beta{ig_beta}.npy",
        )
    elif filter_mode == "random":
        poi_path = os.path.join(
            suburban_dir, "data", dataset, "projected", city, f"poi_random_top{top_k}.txt"
        )
        poi_embeddings_path = os.path.join(
            suburban_dir, "embs", "BERT", city, f"poi_embeddings_random_top{top_k}.npy"
        )
    else:
        if city in ["Beijing", "Shanghai"]:
            poi_path = os.path.join(
                suburban_dir,
                "data",
                dataset,
                "projected",
                city,
                f"poi_{drop}_{version}_{top_k}.txt",
            )
        elif city in ["Singapore", "NYC"]:
            poi_path = os.path.join(
                suburban_dir, "data", dataset, "projected", city, f"poi_{version}_filtered.txt"
            )
        poi_embeddings_path = os.path.join(
            suburban_dir, "embs", "BERT", city, f"poi_embeddings_{drop}_{version}.npy"
        )
    poi_embeddings = np.load(poi_embeddings_path)

    poi_txt, poi_locations_loaded, _ = load_poi_txt(poi_path)

    if (
        poi_embeddings.ndim != 2
        or len(poi_embeddings) != len(poi_txt)
        or not np.isfinite(poi_embeddings).all()
    ):
        raise ValueError("Expected one finite BERT vector per filtered POI row")
    poi_embeddings = torch.tensor(poi_embeddings, dtype=torch.float32).to(device)
    print(f"Loaded {poi_embeddings.shape[0]} POIs, each with {poi_embeddings.shape[1]} dimensions")

    original_to_filtered_mapping = {}
    with open(poi_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            fields = line.strip().split("\t")
            # For BJ/SH: last field is original index; for SG/NYC: assume first field is original index or fallback to line_idx
            if len(fields) >= 4:
                try:
                    original_index = int(fields[-1])
                except Exception:
                    original_index = line_idx
            elif len(fields) >= 1:
                try:
                    original_index = int(fields[0])
                except Exception:
                    original_index = line_idx
            else:
                original_index = line_idx
            original_to_filtered_mapping[original_index] = line_idx
    print(
        f"Created {len(original_to_filtered_mapping)} original index to filtered index mappings (all cities)"
    )

    global poi_locations
    poi_locations = np.array(poi_locations_loaded)

    if city in ["Singapore", "NYC"]:
        poi_locations = poi_locations[:, [1, 0]]
        print(f"[SG/NYC] Applied coordinate transformation for {city} (swapped lat/lon)")
    points_for_tree = np.column_stack((poi_locations[:, 1], poi_locations[:, 0]))

    if poi_locations.shape[1] != 2:
        raise ValueError("POI locations must be 2D for Delaunay triangulation")

    poi_categories = load_poi_categories(poi_txt)

    category_counter = Counter(poi_categories)
    print(f"Total {len(category_counter)} different POI categories")
    print("POI category distribution (Top 10):")
    for cat, count in category_counter.most_common(10):
        print(f"  {cat}: {count} ({count / len(poi_categories) * 100:.2f}%)")

    if mode == "total" and llm_instruct:
        if llm_type == "GPT" and not os.getenv("SUBURBAN_OPENAI_MODEL"):
            raise ValueError("Set SUBURBAN_OPENAI_MODEL to a compatible chat model")
        api_working = test_openai_api(llm_type)
        if not api_working:
            raise RuntimeError(
                "LLM preflight failed. Check the provider or explicitly pass --disable_llm."
            )
    else:
        print("No LLM guidance requested.")
    # --- Build large graph and KDTree ---
    tri = Delaunay(poi_locations)
    edges = set()
    for simplex in tri.simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                edges.add((simplex[i], simplex[j]))
                edges.add((simplex[j], simplex[i]))
    edge_index = torch.tensor(list(edges), dtype=torch.long).t().contiguous().to(device)
    large_graph = Data(x=poi_embeddings, edge_index=edge_index)
    print(
        f"Created large graph with {large_graph.num_nodes} nodes and {large_graph.num_edges} edges"
    )

    poi_tree = cKDTree(points_for_tree)

    if filter_mode == "info_gain":
        suburban_dir = get_suburban_dir()
        region_data_path = os.path.join(
            suburban_dir,
            "data",
            dataset,
            "processed",
            "Integral",
            f"{city_short}_data_infogain_ratio{ig_ratio}_alpha{ig_alpha}_beta{ig_beta}.pkl",
        )
    elif filter_mode == "random":
        suburban_dir = get_suburban_dir()
        region_data_path = os.path.join(
            suburban_dir,
            "data",
            dataset,
            "processed",
            "Integral",
            f"{city_short}_data_random_top{top_k}.pkl",
        )
    elif city in ["Beijing", "Shanghai"]:
        suburban_dir = get_suburban_dir()
        region_data_path = os.path.join(
            suburban_dir,
            "data",
            dataset,
            "processed",
            "Integral",
            f"{city_short}_data_{drop}_{version}_{top_k}.pkl",
        )
    elif city in ["Singapore", "NYC"]:
        suburban_dir = get_suburban_dir()
        region_data_path = os.path.join(
            suburban_dir,
            "data",
            dataset,
            "processed",
            "Integral",
            f"{city_short}_data_{drop}_{version}.pkl",
        )
    else:
        print("Please choose cities from: Beijing, Shanghai, Singapore, NYC")

    print(f"Loading region data from: {region_data_path}")
    with open(region_data_path, "rb") as f:
        region_data = pkl.load(f)
    sorted_region_data = dict(sorted(region_data.items(), key=lambda item: item[0]))
    toy_keys = list(sorted_region_data.keys())
    toy_regions = {k: sorted_region_data[k] for k in toy_keys}

    subgraphs = {}
    total_mapping_stats = {"total_pois": 0, "failed_mappings": 0, "total_regions": 0}
    all_failed_indices = set()

    for region_id in tqdm(toy_regions, desc="Creating subgraphs"):
        region_info = toy_regions[region_id]
        if region_info["pois"]:
            # Always use mapping for all cities
            sg, mapping_stats = create_subgraph_from_region(
                region_info,
                large_graph,
                poi_locations,
                buffer_value=0,
                original_to_filtered_mapping=original_to_filtered_mapping,
            )
            region_info["buffer"] = initial_candidate_buffer
            subgraphs[region_id] = (sg, region_info["region_shape"], region_info)

            total_mapping_stats["total_pois"] += mapping_stats["total_pois"]
            total_mapping_stats["failed_mappings"] += mapping_stats["failed_mappings"]
            total_mapping_stats["total_regions"] += 1
            if "failed_indices" in mapping_stats:
                all_failed_indices.update(mapping_stats["failed_indices"])

    if total_mapping_stats["failed_mappings"]:
        raise ValueError(
            f"Unmapped POIs: {total_mapping_stats['failed_mappings']}. Check POI identifiers."
        )
    split_path = args.region_split_path or os.path.join(
        get_output_dir(), city, f"region_split_seed{args.split_seed}.json"
    )
    rl_train_ids, test_ids = make_region_split(list(subgraphs), split_path, args.split_seed)
    pretrain_ids = list(rl_train_ids)
    training_id_set = set(rl_train_ids)
    for region_id, (_, _, info) in subgraphs.items():
        info["protocol_role"] = "training" if region_id in training_id_set else "evaluation"
    print(f"Region partition saved/reused at {split_path}; unrelated to initial POI retention")

    print(f"Pre-training regions: {len(pretrain_ids)}")
    print(f"RL training regions: {len(rl_train_ids)}")
    print(f"Test regions: {len(test_ids)}")

    initialize_spatial_states(
        subgraphs,
        max(initial_candidate_buffer, fixed_buffer),
        max(rl_rounds, args.test_rounds),
        args.grid_size,
    )

    # Initialize models and components
    in_dim = poi_embeddings.shape[1]
    hidden_dim = 128
    out_dim = 128

    region_gnn = RegionGAT_PReLU(in_dim, hidden_dim, out_dim, heads=8, dropout=0.5).to(device)
    projection_layer = torch.nn.Linear(in_dim, out_dim).to(device)
    buffer_controller = BufferController(
        input_dim=3,
        hidden_dim=32,
        alpha_buf=args.alpha_buf,
        beta_buf=args.beta_buf,
        ppo_clip=args.ppo_clip,
        ppo_epochs=args.ppo_epochs,
    ).to(device)
    candidate_attention = CandidateAttention(embed_dim=out_dim, num_heads=8).to(device)

    # Pre-train BufferController
    pretrain_buffer_controller(
        subgraphs, pretrain_ids, buffer_controller, poi_categories, device, num_epochs=10
    )

    # Choose mode of execution
    if mode == "total":
        # Complete execution path: CEM optimization + RL training + testing
        print(f"\n=== Phase 1: Optimize POI Category Weights using CEM ({city}) ===")
        optimized_weights = optimize_category_weights_with_cem_city_adaptive(
            subgraphs,
            rl_train_ids,
            region_gnn,
            projection_layer,
            large_graph,
            poi_locations,
            poi_tree,
            poi_categories,
            device,
            candidate_attention,
            expand_steps=expand_steps,
            fixed_buffer=fixed_buffer,
            n_iterations=cem_iterations,
            n_samples=cem_samples,
            cem_samples=cem_samples,
            population_weight=population_weight,
            housing_weight=housing_weight,
            gdp_weight=gdp_weight,
            city=city,
            rl_topk=rl_topk,
            llm_type=llm_type,
            llm_instruct=llm_instruct,
            reward_model=args.reward_model,
        )

        print(f"\n=== Evaluate Optimized Performance ({city}) ===")
        if city in ["Singapore", "NYC"]:
            # Single-task evaluation for SG/NYC
            initial_pop_with_weights = compute_population_r2(
                subgraphs,
                rl_train_ids,
                use_weights=True,
                category_weights=optimized_weights,
                poi_categories=poi_categories,
                city=city,
                reward_model=args.reward_model,
            )

            print(f"Training set single-task (population) evaluation:")
            print(
                f"  Population R² = {initial_pop_with_weights['population_r2']:.4f} ± {initial_pop_with_weights['population_r2_std']:.4f}"
            )
            print(
                f"  Population MAE = {initial_pop_with_weights['population_mae']:.4f} ± {initial_pop_with_weights['population_mae_std']:.4f}"
            )
            print(
                f"  Population RMSE = {initial_pop_with_weights['population_rmse']:.4f} ± {initial_pop_with_weights['population_rmse_std']:.4f}"
            )
        else:
            # Triple-task evaluation for BJ/SH
            initial_triple_with_weights = compute_triple_task_r2(
                subgraphs,
                rl_train_ids,
                use_weights=True,
                category_weights=optimized_weights,
                poi_categories=poi_categories,
                reward_model=args.reward_model,
            )

            print(f"Training set triple-task evaluation:")
            print_triple_task_results(initial_triple_with_weights, "    ")

        print(f"\n=== Phase 2: RL Training with Optimized Weights ({city}) ===")
        subgraphs, norm_mean_tensor, norm_std_tensor = train_rl_rounds_with_city_adaptive_weights(
            subgraphs,
            rl_train_ids,
            region_gnn,
            projection_layer,
            buffer_controller,
            large_graph,
            poi_locations,
            poi_tree,
            rl_topk,
            rl_rounds,
            poi_categories,
            device,
            candidate_attention,
            optimized_weights,
            city=city,
            population_weight=population_weight,
            housing_weight=housing_weight,
            gdp_weight=gdp_weight,
            w1=w1,
            w2=w2,
            threshold_strategy="dynamic_mean",
            reward_model=args.reward_model,
        )

        avg_buffer = np.mean([subgraphs[rid][2]["buffer"] for rid in rl_train_ids])
        print("Training completed. Global average Buffer value =", avg_buffer)

        print(f"\n=== Stage 3: Testing Phase ({city} - training mode) ===")
        if city in ["Singapore", "NYC"]:
            testing_phase_with_single_task_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                optimized_weights,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )
        else:
            testing_phase_with_triple_tasks_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                optimized_weights,
                population_weight=population_weight,
                housing_weight=housing_weight,
                gdp_weight=gdp_weight,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )

    elif mode == "no_train":
        print("\n=== Skipping CEM and RL training phases ===")

        unique_categories = sorted(set(poi_categories))
        default_weights = {cat: 1.0 for cat in unique_categories}
        print(f"Using default weights (all {len(unique_categories)} category weights set to 1.0)")

        norm_mean_all, norm_std_all = compute_norm_stats(subgraphs, poi_categories, rl_train_ids)
        norm_mean_tensor = torch.tensor(norm_mean_all[:2], dtype=torch.float32).to(device)
        norm_std_tensor = torch.tensor(norm_std_all[:2], dtype=torch.float32).to(device)
        print(
            "Normalization statistics calculated from training data (coverage & Steiner): mean",
            norm_mean_all[:2],
            "std",
            norm_std_all[:2],
        )

        print(f"\n=== Initial Evaluation (Untrained Model - {city}) ===")
        if city in ["Singapore", "NYC"]:
            # Single-task evaluation for SG/NYC
            initial_pop_default_weights = compute_population_r2(
                subgraphs,
                test_ids,
                use_weights=True,
                category_weights=default_weights,
                poi_categories=poi_categories,
                city=city,
            )

            print(f"Test set single-task (population) evaluation (initial state):")
            print(f"  Using default weights: {initial_pop_default_weights:.4f}")
        else:
            # Triple-task evaluation for BJ/SH
            initial_triple_default_weights = compute_triple_task_r2(
                subgraphs,
                test_ids,
                use_weights=True,
                category_weights=default_weights,
                poi_categories=poi_categories,
            )

            print(f"Test set triple-task evaluation (initial state):")
            print("Using default weights:")
            print_triple_task_results(initial_triple_default_weights, "    ")

        print(f"\n=== Testing Phase ({city} - random expansion mode) ===")
        print("Note: Using untrained model, expansion behavior is close to random")
        if city in ["Singapore", "NYC"]:
            testing_phase_with_single_task_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                default_weights,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )
        else:
            testing_phase_with_triple_tasks_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                default_weights,
                population_weight=population_weight,
                housing_weight=housing_weight,
                gdp_weight=gdp_weight,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )
    elif mode == "no_cem":
        unique_categories = sorted(set(poi_categories))
        default_weights = {cat: 1.0 for cat in unique_categories}
        print(
            f"Skipping CEM, using default weights directly (all {len(unique_categories)} category weights set to 1.0)"
        )

        print(f"\n=== Evaluating Default Performance ({city}) ===")
        if city in ["Singapore", "NYC"]:
            # Single-task evaluation for SG/NYC
            initial_pop_with_weights = compute_population_r2(
                subgraphs,
                rl_train_ids,
                use_weights=True,
                category_weights=default_weights,
                poi_categories=poi_categories,
                city=city,
                reward_model=args.reward_model,
            )

            print(f"Training set single-task (population) evaluation:")
            print(
                f"  Population R² = {initial_pop_with_weights['population_r2']:.4f} ± {initial_pop_with_weights['population_r2_std']:.4f}"
            )
            print(
                f"  Population MAE = {initial_pop_with_weights['population_mae']:.4f} ± {initial_pop_with_weights['population_mae_std']:.4f}"
            )
            print(
                f"  Population RMSE = {initial_pop_with_weights['population_rmse']:.4f} ± {initial_pop_with_weights['population_rmse_std']:.4f}"
            )
        else:
            # Triple-task evaluation for BJ/SH
            initial_triple_with_weights = compute_triple_task_r2(
                subgraphs,
                rl_train_ids,
                use_weights=True,
                category_weights=default_weights,
                poi_categories=poi_categories,
                reward_model=args.reward_model,
            )

            print(f"Training set triple-task evaluation:")
            print_triple_task_results(initial_triple_with_weights, "    ")

        print(f"\n=== Stage 2: RL Training with Default Weights ({city}) ===")
        subgraphs, norm_mean_tensor, norm_std_tensor = train_rl_rounds_with_city_adaptive_weights(
            subgraphs,
            rl_train_ids,
            region_gnn,
            projection_layer,
            buffer_controller,
            large_graph,
            poi_locations,
            poi_tree,
            rl_topk,
            rl_rounds,
            poi_categories,
            device,
            candidate_attention,
            default_weights,
            city=city,
            population_weight=population_weight,
            housing_weight=housing_weight,
            gdp_weight=gdp_weight,
            w1=w1,
            w2=w2,
            threshold_strategy="dynamic_mean",
            reward_model=args.reward_model,
        )

        avg_buffer = np.mean([subgraphs[rid][2]["buffer"] for rid in rl_train_ids])
        print("Training completed. Global average Buffer value =", avg_buffer)

        print(f"\n=== Stage 3: Testing Phase ({city} - training mode) ===")
        if city in ["Singapore", "NYC"]:
            testing_phase_with_single_task_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                default_weights,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )
        else:
            testing_phase_with_triple_tasks_enhanced(
                subgraphs,
                test_ids,
                region_gnn,
                projection_layer,
                buffer_controller,
                large_graph,
                poi_locations,
                poi_tree,
                poi_categories,
                norm_mean_tensor,
                norm_std_tensor,
                device,
                default_weights,
                population_weight=population_weight,
                housing_weight=housing_weight,
                gdp_weight=gdp_weight,
                test_rounds=args.test_rounds,
                rl_topk=rl_topk,
                candidate_attention=candidate_attention,
                city=city,
                mode=mode,
            )

    total_duration = time.time() - total_start_time
    print(
        f"\n=== Total duration: {total_duration:.2f} seconds ({total_duration / 60:.2f} minutes) ==="
    )
    print(f"=== Execution mode: {mode} completed ===")


if __name__ == "__main__":
    main()
