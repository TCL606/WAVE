"""Publish WAVE-7B as a `trust_remote_code` model on the HF Hub.

Uploads the flat custom-code files in this directory and an updated `config.json`
(`auto_map` + BEATs cfg) to the HF model repo, so that

    AutoModel.from_pretrained(repo, trust_remote_code=True)

works with stock `transformers` — no `qwenvl` package, no git submodule.

Usage (repo owner / write access):
    python publish_to_hf.py --repo tsinghua-ee/WAVE-7B \
        --beats-pt /path/to/BEATs_iter3_plus_AS2M.pt [--bundle-beats] [--as-pr]

  --bundle-beats  also upload the BEATs backbone weights (fully self-contained load).
  --as-pr         open a Hub PR instead of committing directly.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).parent
CODE_FILES = [
    "modeling_qwen2_5_omni.py",
    "configuration_qwen2_5_omni.py",
    "processing_qwen2_5_omni.py",
    "beats_BEATs.py",
]
AUTO_MAP = {
    "AutoConfig": "configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig",
    "AutoModel": "modeling_qwen2_5_omni.Qwen2_5OmniThinkerForConditionalGeneration",
    "AutoProcessor": "processing_qwen2_5_omni.Qwen2_5OmniProcessor",
}
BEATS_FILENAME = "BEATs_iter3_plus_AS2M.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="target HF model repo id")
    ap.add_argument("--beats-pt", required=True, help="path to BEATs_iter3_plus_AS2M.pt")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--bundle-beats", action="store_true")
    ap.add_argument("--as-pr", action="store_true")
    args = ap.parse_args()

    api = HfApi()

    # 1. Merge auto_map + BEATs cfg into the repo's existing config.json.
    cfg = json.loads(Path(hf_hub_download(args.repo, "config.json", revision=args.revision)).read_text())
    cfg["auto_map"] = AUTO_MAP
    cfg.setdefault("audio_config", {})
    cfg["audio_config"]["beats_cfg"] = torch.load(args.beats_pt, map_location="cpu")["cfg"]
    cfg["audio_config"]["beats_path"] = BEATS_FILENAME
    patched = HERE / "config.json"
    patched.write_text(json.dumps(cfg, indent=2))

    # 2. Upload the flat code files + patched config (+ optionally the BEATs backbone).
    uploads = [(str(HERE / f), f) for f in CODE_FILES] + [(str(patched), "config.json")]
    if args.bundle_beats:
        uploads.append((args.beats_pt, BEATS_FILENAME))
    for src, dst in uploads:
        api.upload_file(
            path_or_fileobj=src,
            path_in_repo=dst,
            repo_id=args.repo,
            revision=args.revision,
            create_pr=args.as_pr,
        )
        print(f"uploaded {dst}")
    print("done — verify with AutoModel.from_pretrained(repo, trust_remote_code=True)")


if __name__ == "__main__":
    main()
