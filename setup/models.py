"""The MiniMax H3 files the workflow needs, and which of them are missing.

The names, folder included, are the ones written in the workflow: ComfyUI
refuses a render whose model name it cannot find exactly. They are also the
names EasyAI Setup uses, so whichever installer runs second has nothing to do.
A test holds this list and the workflow together.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_H3 = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"
_TURBO = "https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/main"

#: Every render needs these.
CORE = "core"
#: Only a render with a reference picture or voice needs this one.
REFERENCES = "references"


@dataclass(frozen=True)
class Model:
    group: str
    folder: str                  # inside ComfyUI's models folder
    filename: str
    url: str
    bytes: int
    sha256: str

    @property
    def name(self) -> str:
        """As the workflow writes it."""
        return f"minimax h3\\{self.filename}"

    def under(self, base: Path) -> Path:
        return base / "minimax h3" / self.filename


def _h3(group: str, folder: str, source: str, filename: str, size: int, sha: str) -> Model:
    return Model(group, folder, filename, f"{_H3}/{source}/{filename}", size, sha)


MODELS = (
    _h3(CORE, "diffusion_models", "diffusion_models",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20_970_379_616,
        "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
    _h3(CORE, "clip", "text_encoders",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15_687_142_551,
        "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
    _h3(CORE, "vae", "vae", "minimax_h3_video_vae_fp16.safetensors", 5_207_808_496,
        "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
    _h3(CORE, "vae", "vae", "minimax_h3_audio_vae_fp32.safetensors", 605_254_808,
        "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    Model(CORE, "loras", "minimax_h3_turbo_4step_ema_ckpt500_pruned_comfyui.safetensors",
          f"{_TURBO}/minimax_h3_turbo_4step_ema_ckpt500_pruned_comfyui.safetensors",
          620_285_648, "1ad5c813e23c8575bbfa16e7404c0c7f5ef274fb68665f61c860366b3ddd7211"),
    _h3(REFERENCES, "diffusion_models", "diffusion_models",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20_970_379_616,
        "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"),
)

#: Folders ComfyUI treats as one.
_SAME = {"clip": ("clip", "text_encoders"), "diffusion_models": ("diffusion_models", "unet")}


def in_groups(groups) -> list[Model]:
    return [m for m in MODELS if m.group in groups]


def comfyui_root(comfyui_dir: Path | str) -> Path:
    """The ComfyUI folder itself: one level down in the portable layout."""
    root = Path(comfyui_dir)
    return root / "ComfyUI" if (root / "ComfyUI").is_dir() else root


def target(model: Model, comfyui_dir: Path | str) -> Path:
    return model.under(comfyui_root(comfyui_dir) / "models" / model.folder)


def _bases(folder: str, comfyui_dir: Path | str) -> list[Path]:
    """Everywhere this ComfyUI looks for one kind of model.

    extra_model_paths.yaml included: EasyAI Setup writes it when models are
    kept on another drive, and missing it would mean another 60 GB.
    """
    root = comfyui_root(comfyui_dir)
    names = _SAME.get(folder, (folder,))
    bases = [root / "models" / name for name in names]
    try:
        import yaml
        sections = yaml.safe_load(
            (root / "extra_model_paths.yaml").read_text(encoding="utf-8-sig")) or {}
    except Exception:                    # no such file, or not one we can read
        return bases
    for section in sections.values() if isinstance(sections, dict) else ():
        if not isinstance(section, dict):
            continue
        start = Path(os.path.expandvars(os.path.expanduser(str(section.get("base_path") or ""))))
        for name in names:
            bases += [root / start / line.strip()
                      for line in str(section.get(name) or "").splitlines() if line.strip()]
    return bases


def present(model: Model, comfyui_dir: Path | str) -> bool:
    """There, whole, and under the name the workflow asks for."""
    for base in _bases(model.folder, comfyui_dir):
        try:
            if model.under(base).stat().st_size == model.bytes:
                return True
        except OSError:
            continue
    return False


def missing(groups, comfyui_dir: Path | str) -> list[Model]:
    return [m for m in in_groups(groups) if not present(m, comfyui_dir)]


def still_to_fetch(models: list[Model], comfyui_dir: Path | str) -> int:
    """Bytes left to download, less whatever a stopped download already has."""
    total = 0
    for model in models:
        part = target(model, comfyui_dir)
        part = part.with_suffix(part.suffix + ".part")
        have = part.stat().st_size if part.is_file() else 0
        total += max(0, model.bytes - have)
    return total
