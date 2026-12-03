"""Only multimodal options that determine exported processor artifacts.

This is deliberately not a fingerprint of a complete service configuration.
Cache sizes, IPC mechanisms, scheduling and encoder placement are applied by
the native runtime and may differ while consuming the same native dummy inputs.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass

MM_ARTIFACT_FIELDS = (
    "language_model_only",
    "limit_per_prompt",
    "enable_mm_embeds",
    "interleave_mm_strings",
    "mm_processor_kwargs",
    "media_io_kwargs",
    "mm_device_do_normalize",
    "mm_hasher_algorithm",
    "allow_missing_mm_embeddings",
)


def _plain(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("multimodal artifact options must be native JSON values")


def semantic_mm_options(config) -> dict | None:
    """Project a resolved MultiModalConfig to processor/dummy dependencies.

    Full nested limits are needed: count alone misses dummy width/height/frame
    settings. Native ModelConfig has already folded mm_processor_device into
    mm_processor_kwargs. media_io_kwargs is retained because some native dummy
    builders (for example NanoNemotronVL) read video.num_frames there.

    Native hashing is included since processed dummy packets contain mm_hashes.
    Pruning changes Qwen-style placeholder lengths. Encoder cache capacity,
    shared-memory cache size, tensor IPC and scheduling do not change export:
    the exporter explicitly uses cache=None and no scheduler_config.
    """
    if config is None:
        return None

    def get(name, default=None):
        return (
            config.get(name, default)
            if isinstance(config, dict)
            else getattr(config, name, default)
        )

    result = {name: _plain(get(name)) for name in MM_ARTIFACT_FIELDS}
    rate = get("video_pruning_rate")
    result["video_pruning"] = (
        [get("video_pruning_method", "evs"), float(rate)]
        if rate is not None and rate > 0
        else None
    )
    return result
