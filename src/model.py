from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
from reasoning_from_scratch.ch02 import get_device
from reasoning_from_scratch.qwen3 import (
    QWEN_CONFIG_06_B,
    Qwen3Model,
    Qwen3Tokenizer,
    download_qwen3_small,
)

ModelKind = Literal["base", "reasoning"]

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "qwen3"

_MODEL_FILES = {
    "base": ("qwen3-0.6B-base.pth", "tokenizer-base.json"),
    "reasoning": (
        "qwen3-0.6B-reasoning.pth",
        "tokenizer-reasoning.json",
    ),
}


def _ensure_model_files(
    which_model: ModelKind,
    model_dir: Path,
) -> tuple[Path, Path]:
    """Return local asset paths, downloading the assets only when missing."""
    try:
        model_filename, tokenizer_filename = _MODEL_FILES[which_model]
    except KeyError as exc:
        choices = ", ".join(_MODEL_FILES)
        raise ValueError(
            f"Unknown model {which_model!r}; choose one of: {choices}"
        ) from exc

    model_path = model_dir / model_filename
    tokenizer_path = model_dir / tokenizer_filename
    required_files = (model_path, tokenizer_path)

    missing_files = [
        path
        for path in required_files
        if not path.is_file() or path.stat().st_size == 0
    ]

    if missing_files:
        model_dir.mkdir(parents=True, exist_ok=True)
        print(
            "Missing Qwen3 assets: "
            + ", ".join(path.name for path in missing_files)
            + ". Downloading them..."
        )
        download_qwen3_small(
            kind=which_model,
            tokenizer_only=False,
            out_dir=model_dir,
        )

    missing_after_download = [
        path
        for path in required_files
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_after_download:
        missing_names = ", ".join(
            path.name for path in missing_after_download
        )
        raise FileNotFoundError(
            f"Could not find or download the required files: {missing_names}"
        )

    return model_path, tokenizer_path


def load_model_and_tokenizer(
    which_model: ModelKind = "base",
    device: str | torch.device | None = None,
    use_compile: bool = False,
    model_dir: str | Path | None = None,
):
    """Load Qwen3 from disk, downloading missing assets into ``model_dir``."""
    resolved_model_dir = (
        Path(model_dir).expanduser().resolve()
        if model_dir is not None
        else DEFAULT_MODEL_DIR
    )
    resolved_device = (
        torch.device(device) if device is not None else get_device()
    )

    model_path, tokenizer_path = _ensure_model_files(
        which_model,
        resolved_model_dir,
    )

    tokenizer_options = {"tokenizer_file_path": tokenizer_path}
    if which_model == "reasoning":
        tokenizer_options.update(
            apply_chat_template=True,
            add_generation_prompt=True,
            add_thinking=True,
        )
    tokenizer = Qwen3Tokenizer(**tokenizer_options)

    model = Qwen3Model(QWEN_CONFIG_06_B)
    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(resolved_device)

    if use_compile:
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
        model = torch.compile(model)

    return model, tokenizer


@lru_cache(maxsize=None)
def get_model_and_tokenizer(
    which_model: ModelKind = "base",
    device: str | torch.device | None = None,
    use_compile: bool = False,
    model_dir: str | Path | None = None,
):
    """Load once per configuration and reuse the model and tokenizer."""
    return load_model_and_tokenizer(
        which_model=which_model,
        device=device,
        use_compile=use_compile,
        model_dir=model_dir,
    )
