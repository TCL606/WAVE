# `hf_remote_code/` — load WAVE-7B with `trust_remote_code`

These files let `tsinghua-ee/WAVE-7B` load with **stock `transformers`**:

```python
from transformers import AutoModel, AutoProcessor
proc  = AutoProcessor.from_pretrained("tsinghua-ee/WAVE-7B", trust_remote_code=True)
model = AutoModel.from_pretrained("tsinghua-ee/WAVE-7B", trust_remote_code=True,
                                  torch_dtype="bfloat16")
```

— no `qwenvl` package, no `sys.path`, no submodule. This is needed for downstream tooling
(e.g. MTEB) that won't vendor a submodule. The model files here are a **de-vendored, flattened**
copy of `qwenvl/model/qwen2_5_omni/`, byte-faithful to the original pipeline (validated to
reproduce Clotho T2A 0.42, MSVD T2V 0.80, AudioCaps AV 0.54 on MTEB).

## Files

| File | Source / change |
| :-- | :-- |
| `modeling_qwen2_5_omni.py` | `qwenvl/model/qwen2_5_omni/modeling_qwen2_5_omni.py` with: `PAD_TOKEN_ID` inlined; `liger_kernel` import made optional (only used in the training loss); BEATs cfg read from `config.json`; `from .beats.BEATs import` → `from .beats_BEATs import` |
| `configuration_qwen2_5_omni.py` | unchanged |
| `processing_qwen2_5_omni.py` | unchanged (already `transformers`-only) |
| `beats_BEATs.py` | `beats/{modules,backbone,BEATs}.py` **inlined into one file** |

**Why flatten BEATs?** HF dynamic-module loading (`trust_remote_code`) only copies *depth-1*
relative imports of the main module, so a `beats/` subpackage with nested relative imports
(`BEATs → backbone → modules`) fails. One flat file with no intra-relative imports avoids it.

## Publishing to the HF repo

`trust_remote_code` reads code from the **model repo**, so these files + two `config.json`
keys must live on `tsinghua-ee/WAVE-7B`. The helper does both:

```bash
pip install huggingface_hub
huggingface-cli login            # account with write access to the repo
python publish_to_hf.py --repo tsinghua-ee/WAVE-7B \
    --beats-pt /path/to/BEATs_iter3_plus_AS2M.pt [--bundle-beats] [--as-pr]
```

It merges into `config.json`: `auto_map` (config/model/processor) and
`audio_config.beats_cfg` (so the model builds BEATs without a local path).

## BEATs backbone weights

Not part of the WAVE-7B checkpoint. Either `--bundle-beats` to upload
`BEATs_iter3_plus_AS2M.pt` into the repo (fully self-contained), or leave it out and let users
supply it. The modeling builds BEATs from `config.json`; the backbone `state_dict` is loaded
after `from_pretrained`.
