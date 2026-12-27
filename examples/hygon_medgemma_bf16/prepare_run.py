# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check inputs and stage a private VERL training tree for the pinned BF16 run."""

import argparse
import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from prepare_tables import restore

VERSIONS = {
    "torch-fl": "2.10.0+dtk2604.glibc228.g22ba11d2.r9boxing",
    "flagtree": "0.7.0rc2+hcu3.6.glibc228.compat1.git76201fd9",
    "transformers": "4.54.0",
    "tokenizers": "0.21.4",
    "numpy": "1.26.4",
    "pillow": "12.3.0",
    "pyarrow": "25.0.1",
    "datasets": "3.6.0",
    "torchdata": "0.11.0",
}

INPUTS = {
    "sft_trainer.yaml": "aee29d2b12500df38f5a5012422b5c155b15285b744fbf754b7658ce7799d2a3",
    "model.safetensors.index.json": "77f4b67de084c31c7bcd373b039908108eee6c6181607e6d53da730e5f0bc659",
    "tokenizer.model": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c",
    "tokenizer_config.json": "31e860fdfa360fa5aa58fe93252799facde5a52d1352f77d45978ab2a7e9eeb1",
    "chat_template.jinja": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
    "added_tokens.json": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
    "processor_config.json": "3ffd5f11778dc73e2b69b3c00535e4121e1badf7018136263cd17b5b34fbaa53",
    "special_tokens_map.json": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
    "generation_config.json": "3fd266fac5b39a46ddeb721536ed699ef10d8fac86301af7bc3eaef31f46c195",
    "fsdp_sft_trainer.py": "37adea6622f4a6e7faca0b70b4a87ae8c488d65cd7297811b416f81af6536b22",
    "nct_multimodal_sft_dataset.py": "d3e9efffa84be5c5163e6f127669417fa4510e86f638b95acf0ada6e484668e8",
    "config.json": "d718c800cdb5f40322010f57c6489944ab202b4622dc5f63e61b2a57d5df3b8e",
    "tokenizer.json": "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c",
    "preprocessor_config.json": "f688d6bb20c5017601c4011de7ca656da8485b540b05013efdaf986c0fcc918d",
    "train.parquet": "984d1043667ff50e11c41aee891aec807170f13d5542a727372912a3523705ed",
    "validation.parquet": "8c6736c52264657ed9e5da42082a8cfc376f50bc4ec88f65b1aa8ea498f46dc7",
    "model-00001-of-00002.safetensors": "acd1c5fbeda43edbd93f164edc23844da1cb6136d0af5120c7ece561be8fbd01",
    "model-00002-of-00002.safetensors": "1bed82e64597da81b1e663c59c4dae77df93edf8af95221054b541225d4f0313",
}

ORIGINAL = (
    "            self.model.gradient_checkpointing_enable("
    'gradient_checkpointing_kwargs={"use_reentrant": False})'
)
REPLACEMENT = (
    ORIGINAL
    + """
            import os as checkpoint_env

            from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
            from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer

            # These layers retain their own forward activations until backward.
            # All operators still use the active FlagOS dispatch configuration.
            vision_keep = int(checkpoint_env.environ["MEDGEMMA_KEEP_VISION"])
            text_keep = int(checkpoint_env.environ["MEDGEMMA_KEEP_TEXT"])
            for kind, expected, keep in (
                (Gemma3DecoderLayer, 34, text_keep),
                (SiglipEncoderLayer, 27, vision_keep),
            ):
                layers = [layer for layer in self.model.modules() if isinstance(layer, kind)]
                if len(layers) != expected or not 0 <= keep <= expected:
                    raise ValueError(f"Unexpected layer count for {kind.__name__}")
                if not all(layer.gradient_checkpointing for layer in layers):
                    raise RuntimeError(f"Expected activation checkpointing on {kind.__name__}")
                for layer in layers[expected - keep:]:
                    layer.gradient_checkpointing = False
                print(f"ACTIVATION_POLICY {kind.__name__} keep={keep} recompute={expected - keep}", flush=True)"""
)


def verify_inputs(project, model):
    for package, tested in VERSIONS.items():
        installed = version(package)
        if installed != tested:
            raise RuntimeError(f"Expected {package} {tested}, found {installed}")
    print("Verified R9 and training dependencies", flush=True)
    files = [
        project / "source/verl/trainer/config/sft_trainer.yaml",
        project / "source/verl/trainer/fsdp_sft_trainer.py",
        project / "source/verl/utils/dataset/nct_multimodal_sft_dataset.py",
        project / "data/manifests/train.parquet",
        project / "data/manifests/validation.parquet",
    ]
    project_files = {path.name for path in files}
    files.extend(model / name for name in INPUTS if name not in project_files)
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != INPUTS[path.name]:
            raise ValueError(f"Input differs from the two-rank baseline: {path}")
    print(
        "Verified trainer, dataset loader, manifests, model and tokenizer", flush=True
    )


def verify_images(project):
    import pyarrow.parquet as pq

    digests = {
        "train": "2fbb586d32b6b43f7b91441d197a9debcc2e4fd366259aeed34e3cbf29ca4cc2",
        "validation": "28d838213721160004a858b19e09f18c907bffa859dd0891863bdb393a94fff6",
    }

    def checksum(name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid image path {name}")
        return hashlib.sha256((project / "data/images" / name).read_bytes()).digest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for split, expected in digests.items():
            manifest = project / "data/manifests" / (split + ".parquet")
            paths = pq.read_table(manifest, columns=["relative_path"])[
                "relative_path"
            ].to_pylist()
            digest = hashlib.sha256()
            for name, value in zip(paths, pool.map(checksum, paths)):
                digest.update(name.encode() + b"\0" + value)
            if digest.hexdigest() != expected:
                raise ValueError(f"Wrong {split} image content or order")
            print(f"Verified {len(paths)} {split} images", flush=True)


def stage_source(project, output):
    source = (project / "source").resolve(strict=True)
    dest = output.resolve()
    if dest == source or source in dest.parents or dest.exists():
        raise ValueError("Choose an unused output directory outside the VERL source")
    trainer = Path("verl/trainer/fsdp_sft_trainer.py")
    text = (source / trainer).read_text(encoding="utf-8")
    if text.count(ORIGINAL) != 1:
        raise ValueError("Expected the tested non-reentrant VERL trainer")
    adjusted = text.replace(ORIGINAL, REPLACEMENT)
    compile(adjusted, str(trainer), "exec")
    # Link all regular files except the one trainer we specialize.
    shutil.copytree(
        source,
        dest,
        symlinks=True,
        copy_function=os.symlink,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
    )
    target = dest / trainer
    if not target.is_symlink() or target.parent.resolve() != target.parent:
        raise ValueError("Unexpected trainer layout")
    private_trainer = dest / "fsdp_sft_trainer.py.tmp"
    with private_trainer.open("x", encoding="utf-8") as stream:
        stream.write(adjusted)
    os.replace(private_trainer, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    verify_inputs(args.project, args.model)
    verify_images(args.project)
    restore(args.tables)
    stage_source(args.project, args.output)
