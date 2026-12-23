"""Health and Prometheus KV-cache metrics client for the vLLM server.

Example:
    >>> from lib.config.settings import get_settings
    >>> from lib.metrics import VLLMMetricsClient
    >>> metrics = VLLMMetricsClient(get_settings())
    >>> metrics.is_healthy()
    True
"""

from __future__ import annotations

import requests

from lib.config.settings import ServingSettings, get_settings

TRACKED_KV_METRICS: tuple[str, ...] = (
    "vllm:gpu_cache_usage_perc",
    "vllm:cpu_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:gpu_prefix_cache_hit_rate",
)


class VLLMMetricsClient:
    """Queries vLLM ``/health`` and Prometheus ``/metrics`` endpoints.

    Example:
        >>> client = VLLMMetricsClient(get_settings())
        >>> snapshot = client.fetch_kv_cache_metrics()
        >>> print(snapshot.get("vllm:gpu_cache_usage_perc", 0.0))
    """

    def __init__(self, settings: ServingSettings | None = None) -> None:
        """Initialize the metrics client with ``ServingSettings``.

        Args:
            settings: Optional ``ServingSettings``. Loaded from ``serving/.env`` if omitted.
        """
        self.settings = settings or get_settings()

    def is_healthy(self) -> bool:
        """Check whether the vLLM ``/health`` endpoint responds HTTP 200.

        Returns:
            ``True`` if healthy, ``False`` otherwise.
        """
        try:
            resp = requests.get(self.settings.health_url, timeout=3.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def fetch_kv_cache_metrics(self) -> dict[str, float]:
        """Scrape PagedAttention KV-cache metrics from vLLM ``/metrics``.

        Returns:
            Mapping of Prometheus metric name to current float value.
        """
        resp = requests.get(self.settings.metrics_url, timeout=5.0)
        resp.raise_for_status()

        parsed: dict[str, float] = {}
        for line in resp.text.splitlines():
            if not line or line.startswith("#"):
                continue
            for prefix in TRACKED_KV_METRICS:
                if line.startswith(prefix):
                    try:
                        parsed[prefix] = float(line.rsplit(" ", 1)[-1])
                    except ValueError:
                        continue
        return parsed
