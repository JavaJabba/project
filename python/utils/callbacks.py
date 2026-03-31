"""
python/utils/callbacks.py — shared TensorBoard logging helpers for all agents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


def log_step_metrics(
    writer: "SummaryWriter",
    info: dict[str, Any],
    global_step: int,
) -> None:
    """Write the 5 mandatory KPIs from a WifiSpectrumEnv info dict at every decision step."""
    writer.add_scalar("metrics/throughput",        info["throughput"],        global_step)
    writer.add_scalar("metrics/mean_latency",      info["mean_delay"],        global_step)
    writer.add_scalar("metrics/fairness",          info["fairness"],          global_step)
    writer.add_scalar("metrics/packet_loss",       info["packet_loss"],       global_step)
    writer.add_scalar("metrics/mean_interference", info["mean_interference"], global_step)


def log_episode_summary(
    writer: "SummaryWriter",
    episode_rewards: list[float],
    episode_infos: list[dict[str, Any]],
    episode: int,
) -> None:
    """Write aggregated reward and KPI stats for a completed episode."""
    if not episode_rewards or not episode_infos:
        return

    ep_return = sum(episode_rewards)
    ep_length = len(episode_rewards)

    def _mean(key: str) -> float:
        return sum(d[key] for d in episode_infos) / ep_length

    def _mean_nested(outer: str, inner: str) -> float:
        return sum(d[outer][inner] for d in episode_infos) / ep_length

    writer.add_scalar("charts/episodic_return",          ep_return,                          episode)
    writer.add_scalar("charts/episodic_length",          ep_length,                          episode)
    writer.add_scalar("charts/mean_throughput",          _mean("throughput"),                episode)
    writer.add_scalar("charts/mean_latency",             _mean("mean_delay"),                episode)
    writer.add_scalar("charts/mean_fairness",            _mean("fairness"),                  episode)
    writer.add_scalar("charts/mean_packet_loss",         _mean("packet_loss"),               episode)
    writer.add_scalar("charts/mean_interference",        _mean("mean_interference"),         episode)
    writer.add_scalar("charts/reward_throughput_term",   _mean_nested("reward_components", "throughput_term"),   episode)
    writer.add_scalar("charts/reward_fairness_term",     _mean_nested("reward_components", "fairness_term"),     episode)
    writer.add_scalar("charts/reward_interference_term", _mean_nested("reward_components", "interference_term"), episode)
