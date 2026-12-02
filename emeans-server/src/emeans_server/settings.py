from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMEANS_")

    api_key: str | None = None
    auth_disabled: bool = False
    max_vectors: int = 50_000
    max_dim: int = 4096
    max_body_bytes: int = 256 * 1024 * 1024
    # Only `cpu` and `auto`; a typo such as `CPU ` is normalised and anything else (`off`,
    # `none`, `gpu`) fails at startup instead of silently enabling GPU mode.
    device: Literal["cpu", "auto"] = "cpu"
    gpu_min_n: int = 20_000
    gpu_cooldown_s: float = Field(300.0, ge=0)
    gpu_vram_fraction: float = Field(0.5, gt=0, le=1)
    dedup_block: int = 1024
    # deprecated, unused since auto is always exact; kept so existing
    # EMEANS_DEDUP_HYBRID_MIN_N settings still parse
    dedup_hybrid_min_n: int = 5000
    dedup_cluster_size: int = 50
    dedup_neighbor_clusters: int = 16

    @field_validator("device", mode="before")
    @classmethod
    def _normalise_device(cls, v):
        if isinstance(v, str):
            v = v.strip().lower()
            if v not in ("cpu", "auto"):
                raise ValueError(f"EMEANS_DEVICE must be 'cpu' or 'auto', got {v!r}")
        return v

    @model_validator(mode="after")
    def _need_key(self):
        if not self.auth_disabled and not self.api_key:
            raise ValueError(
                "EMEANS_API_KEY is required (or set EMEANS_AUTH_DISABLED=true explicitly)"
            )
        return self

    @model_validator(mode="after")
    def _gpu_gate_reachable(self):
        if self.device != "cpu" and self.gpu_min_n > self.max_vectors:
            raise ValueError(
                f"EMEANS_GPU_MIN_N ({self.gpu_min_n}) must be at most EMEANS_MAX_VECTORS "
                f"({self.max_vectors}), otherwise the GPU path is unreachable; lower "
                "EMEANS_GPU_MIN_N or raise EMEANS_MAX_VECTORS"
            )
        return self
