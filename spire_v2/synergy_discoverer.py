"""二阶 Shapley 协同胜率增益矩阵计算 + 归一化拉普拉斯谱聚类自动流派发现器."""
from __future__ import annotations

from typing import Any
import numpy as np
import torch


def compute_shapley_synergy_matrix(
    present: np.ndarray,
    won_arr: np.ndarray,
    min_samples: int = 20,
) -> np.ndarray:
    """
    计算二阶交互协同增益:
      Interaction(i, j) = [P(W | i, j) - P(W | i, ~j)] - [P(W | ~i, j) - P(W | ~i, ~j)]
    剥离单卡自身普遍强弱，纯粹提取跨组件组合爆发的额外胜率化学反应。
    """
    m = present.shape[1]
    lift = np.zeros((m, m), dtype=np.float32)
    for i in range(m):
        pi = present[:, i]
        for j in range(i + 1, m):
            pj = present[:, j]
            m11, m10, m01, m00 = (pi & pj), (pi & ~pj), (~pi & pj), (~pi & ~pj)
            if min(m11.sum(), m10.sum(), m01.sum(), m00.sum()) >= min_samples:
                syn = (won_arr[m11].mean() - won_arr[m10].mean()) - (won_arr[m01].mean() - won_arr[m00].mean())
                lift[i, j] = lift[j, i] = float(syn)
    return lift


def discover_archetype_anchors(
    items: list[str],
    item_sem_vecs: np.ndarray,
    present: np.ndarray,
    won_arr: np.ndarray,
    hp_losses: np.ndarray,
    k_archetypes: int = 5,
) -> dict[str, Any]:
    """融合实战二阶协同增益矩阵与静态去均值语义相似度，经谱聚类自动生成 K 套获胜流派锚点."""
    m = len(items)
    lift_matrix = compute_shapley_synergy_matrix(present, won_arr)

    global_mean = item_sem_vecs.mean(axis=0, keepdims=True)
    sem_c = item_sem_vecs - global_mean
    sem_c = sem_c / np.maximum(np.linalg.norm(sem_c, axis=1, keepdims=True), 1e-8)
    sem_sim = np.maximum(0.0, sem_c @ sem_c.T)
    np.fill_diagonal(sem_sim, 0.0)

    w_mat = np.maximum(0.0, lift_matrix) * 3.5 + 0.35 * sem_sim + 1e-4
    np.fill_diagonal(w_mat, 0.0)

    deg = w_mat.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    lap = np.eye(m) - (d_inv_sqrt[:, None] * w_mat * d_inv_sqrt[None, :])
    _, eigvecs = np.linalg.eigh(lap)
    u_spec = eigvecs[:, :k_archetypes]
    u_spec = u_spec / np.maximum(np.linalg.norm(u_spec, axis=1, keepdims=True), 1e-8)

    centers = [u_spec[0]]
    for _ in range(1, k_archetypes):
        dists = np.min([np.sum((u_spec - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(u_spec[int(np.argmax(dists))])
    centers_arr = np.stack(centers, axis=0)

    labels = np.zeros(m, dtype=np.int64)
    for _ in range(40):
        labels = np.argmin(((u_spec[:, None, :] - centers_arr[None, :, :]) ** 2).sum(axis=-1), axis=1)
        for k in range(k_archetypes):
            if np.any(labels == k):
                centers_arr[k] = u_spec[labels == k].mean(axis=0)

    anchors: dict[str, Any] = {}
    for k in range(k_archetypes):
        members_idx = np.where(labels == k)[0]
        hub_order = sorted(members_idx, key=lambda idx: w_mat[idx, members_idx].sum(), reverse=True)
        ordered_members = [items[idx] for idx in hub_order]

        hub_w = np.array([max(1e-3, w_mat[idx, members_idx].sum()) for idx in members_idx], dtype=np.float32)
        hub_w = hub_w / hub_w.sum()
        z_star = ((item_sem_vecs[members_idx] - global_mean) * hub_w[:, None]).sum(axis=0)
        z_star = (z_star / max(float(np.linalg.norm(z_star)), 1e-8)).astype(np.float32)

        match_cnt = present[:, members_idx].sum(axis=1)
        win_mask = (match_cnt >= 2) & (won_arr > 0.5)
        safe_hp = int(np.percentile(hp_losses[win_mask], 80) + 5) if np.any(win_mask) else 35
        wr = float(won_arr[match_cnt >= 2].mean() * 100) if np.any(match_cnt >= 2) else 0.0

        anchors[f"archetype_{k}"] = {
            "hub": ordered_members[0],
            "members": ordered_members,
            "z_star": torch.tensor(z_star),
            "safe_hp_threshold": safe_hp,
            "cluster_win_rate": round(wr, 1),
        }

    return {
        "items": items,
        "single_wr": {items[i]: float(won_arr[present[:, i]].mean()) for i in range(m)},
        "lift_matrix": torch.tensor(lift_matrix),
        "global_sem_mean": torch.tensor(global_mean.squeeze(0).astype(np.float32)),
        "anchors": anchors,
    }
