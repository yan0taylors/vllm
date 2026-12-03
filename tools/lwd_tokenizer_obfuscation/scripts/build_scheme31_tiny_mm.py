"""Create an independent random Qwen3.5 image/video smoke model and processor.

This model has no trained visual/language quality and no MTP layers. Its full
original tokenizer ID space is retained; native and mixed runs use exactly the
same saved weight file. This does not overwrite the earlier text-only model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.tiny_model import make_config


def build(source: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    original = json.loads((source / "config.json").read_text())
    text = make_config(original)
    text.pop("architectures", None)
    vision = dict(original["vision_config"])
    vision.update(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=1,
        out_hidden_size=32,
        num_position_embeddings=16,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    vision.pop("deepstack_visual_indexes", None)
    config = Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=original["image_token_id"],
        video_token_id=original["video_token_id"],
        vision_start_token_id=original["vision_start_token_id"],
        vision_end_token_id=original["vision_end_token_id"],
        tie_word_embeddings=False,
        dtype="float32",
    )
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    config.language_model_only = False
    config._attn_implementation = "sdpa"
    torch.set_num_threads(2)
    torch.manual_seed(20261118)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    model.save_pretrained(output, safe_serialization=True)
    del model
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copyfile(source / name, output / name)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    image = Qwen2VLImageProcessor(
        size={"shortest_edge": 1024, "longest_edge": 4096},
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
    )
    video = Qwen3VLVideoProcessor(
        size={"shortest_edge": 1024, "longest_edge": 4096},
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        do_sample_frames=False,
    )
    processor = Qwen3VLProcessor(
        image_processor=image,
        tokenizer=tokenizer,
        video_processor=video,
        chat_template=tokenizer.chat_template,
    )
    processor.save_pretrained(output)
    # Saving a processor may rewrite tokenizer metadata. The test model must
    # retain the exact pinned tokenizer files used to build mixed artifacts.
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copyfile(source / name, output / name)
    manifest = {
        "format": "scheme31-random-tiny-mm-v1",
        "seed": 20261118,
        "trained_model": False,
        "mtp_layers": 0,
        "text_layers": 1,
        "vision_layers": 1,
        "hidden_size": 32,
        "modalities": ["image", "video"],
        "audio_model": False,
        "files_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in output.iterdir()
            if path.is_file()
        },
    }
    (output / "tiny-mm-build.json").write_bytes(canonical_json(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
