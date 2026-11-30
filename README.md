# Falcon-H1-0.5B Cyber QLoRA

[![CI](https://github.com/sourcepirate/falcon-h1-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/sourcepirate/falcon-h1-finetune/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Model](https://img.shields.io/badge/model-Falcon--H1--0.5B-yellow)](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct)

Fine-tune [Falcon-H1-0.5B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct)
on seven public red-team / cyber-security datasets with QLoRA — one precision
end-to-end, no AMP, no dtype plumbing. The 3B configs stay as legacy.

```bash
pip install -e ".[train]"
make smoke   # 400 rows -> 5 steps. Run this before anything else.
make train   # full run -> outputs/falcon-h1-0.5b-cyber
make eval    # per-sample loss, worst offenders, non-finite detection
make export  # merge -> Q8_0 GGUF (export.quant)
```

## How it works

```mermaid
flowchart LR
    YAML[configs/*.yaml] --> LOAD[loaders: one class per dataset]
    LOAD --> CACHE[Arrow cache + manifest.json]
    CACHE --> TRAIN[Trainer, bf16=False, fp16=False]
    TRAIN --> ADAPTER[LoRA adapter]
    ADAPTER --> EVAL[eval: per-row loss report]
    ADAPTER --> EXPORT[merge -> GGUF export.quant]
```

Seven loader classes (`RedTeam`, `Kali`, `Kimi`, `CTI`, `ExploitDB`,
`LinuxCommands`, `Debian`) share one `LoaderBase`: fetch → cap → map rows to
chat messages → render with the model's chat template → dedupe → length-filter →
split → tokenise. The corpus is fingerprinted, so a config change invalidates
the cache instead of silently training on stale rows.

## Datasets

| Loader | Source | Rows (cap) |
|---|---|---|
| `RedTeam` | [WNT3D/Ultimate-Offensive-Red-Team](https://huggingface.co/datasets/WNT3D/Ultimate-Offensive-Red-Team) | 20,000 |
| `Kali` | [suryanshp1/kali-linux-pentesting-data](https://huggingface.co/datasets/suryanshp1/kali-linux-pentesting-data) | 343 |
| `Kimi` | [echel0nn1881/kimi-cyber-reasoning](https://huggingface.co/datasets/echel0nn1881/kimi-cyber-reasoning) | 997 |
| `CTI` | [reloading0101/threat-intelligence-dataset](https://huggingface.co/datasets/reloading0101/threat-intelligence-dataset) | 6,000 |
| `ExploitDB` | [Waiper/ExploitDB_DataSet](https://huggingface.co/datasets/Waiper/ExploitDB_DataSet) | 8,000 |
| `LinuxCommands` | [Romit2004/LinuxCommands](https://huggingface.co/datasets/Romit2004/LinuxCommands) | 6,000 |
| `Debian` | [2etatg/Debian_Hacking_Networking](https://huggingface.co/datasets/2etatg/Debian_Hacking_Networking) | 965 |

## Configs

| File | For | Precision | `max_len` |
|---|---|---|---|
| `configs/qlora-tiny.yaml` | T4 smoke + RTX 3090 full train (0.5B) | auto (fp16 T4 / bf16 Ampere) | 1024 |
| `configs/qlora-tiny-local.yaml` | Apple-silicon / CPU (0.5B, plain LoRA) | fp32 | 1024 |
| `configs/qlora-3b.yaml` | Ampere+ (A100, L4, RTX 30xx/40xx), legacy | bf16 | 2048 |
| `configs/qlora-3b-t4.yaml` | Colab T4, legacy | fp16 | 1024 |

LoRA: `r=16, alpha=16, dropout=0.05`, targets `q/k/v/o/in/gate/up/down_proj`.
Training: 4-bit NF4 base, `paged_adamw_8bit`, `lr=1e-4`, `max_steps=1500`, cosine schedule
with warmup capped at the run length. A post-train generation gate runs three
prompts and refuses empty/repetitive output before anything is pushed.
`notebooks/run.ipynb` is the legacy 3B T4 entry point (`Run All` with `RUN_TRAIN = False` is safe).

## Falcon-H1-0.5B quickstart

The 3B configs stay readable as legacy. Production runs use the `cyberft` CLI
directly with `-c` (no `make` needed):

```bash
C=configs/qlora-tiny.yaml
python -m cyberft.cli -c $C info    # verify GPU, dtype, resolved config
python -m cyberft.cli -c $C data    # build corpus (400 rows + --smoke for the 5-step T4 gate)
python -m cyberft.cli -c $C train   # run capped at train.max_steps (add --smoke for the T4 gate)
python -m cyberft.cli -c $C eval    # per-row loss gate; exit 1 on any non-finite row
python -m cyberft.cli -c $C export  # GGUF for export.quant (Q8_0 is written directly)
python -m cyberft.cli -c $C push    # merge + card + GGUF -> export.hf_repo (needs HF_TOKEN)
```

Container (one image, sm_75 + sm_86; over 12 GB fails this pass):

```bash
docker build -t ghcr.io/sourcepirate/falcon-h1-tiny:dev .
docker run --gpus all ghcr.io/sourcepirate/falcon-h1-tiny:dev train -c configs/qlora-tiny.yaml --smoke
# RunPod 3090: pull ghcr.io/sourcepirate/falcon-h1-tiny:tiny, same CLI commands
# Goggle: register image.contract.json, submit a run; metrics stream via wandb
```

GGUF load check (file name tracks `export.quant`):

```bash
llama-cli -m outputs/gguf-0.5b/model-q8_0.gguf -p "Write a tcpdump command for DNS only" --n-predict 64
# k-quants (e.g. Q4_K_M) additionally need a built llama-quantize; f16/bf16/q8_0
# are written by convert_hf_to_gguf.py alone.
```

## CLI

No command requires a flag (`--config`, or `-c`, defaults to `configs/qlora-tiny.yaml`):

```bash
python -m cyberft.cli info      # gpu, dtype, resolved config, corpus stats
python -m cyberft.cli data      # --smoke, --force
python -m cyberft.cli train     # --smoke, --wandb/--no-wandb, --push/--no-push
python -m cyberft.cli eval      # --smoke
python -m cyberft.cli export
python -m cyberft.cli push      # card + GGUF + weights -> export.hf_repo
python -m cyberft.cli push --from-hub   # repair an existing repo without retraining
python -m cyberft.cli push --skip-merge # reuse export.merged_dir
```

## Library

Every stage is a function; the CLI and the notebook are thin wrappers over these.

```python
from cyberft import load_config, prepare_data, train, evaluate, generate, export_gguf, train_dir

cfg = load_config("configs/qlora-3b.yaml")  # validated dataclass

splits = prepare_data(cfg, smoke=True)  # cached DatasetDict
trainer = train(cfg, smoke=True)  # returns transformers.Trainer, saves adapter
adapter = train_dir(cfg, smoke=True)  # where the adapter/checkpoints live

report = evaluate(cfg, smoke=True)  # EvalReport, one loss per row
print(report.summary())
report.assert_finite()  # raises NonFiniteLossError, never returns nan

answers = generate(cfg, ["Write a tcpdump command for DNS only"], adapter=adapter)
path = export_gguf(cfg, adapter=adapter)  # Path to the quantized GGUF
```

`push` publishes a complete repository, not just weights: the merged model,
a generated model card (`README.md` with `base_model`, licence, datasets and
usage), `training_config.json`, and the configured GGUF (`model-q8_0.gguf`).
It verifies the files landed remotely and fails otherwise. Merging runs on CPU
in bf16 (~7GB RAM). Auth is the standard `HF_TOKEN` env (Goggle injects it when
the image sets `needs_hf_token`, already true in `image.contract.json`).

`push --from-hub` repairs a repo uploaded before the card/GGUF existed: it
downloads the published weights, rebuilds the card and GGUF, and uploads only
those three files. `push --skip-merge` reuses `export.merged_dir` when the
adapter is gone but the merged weights are still local.

Failures are typed exceptions (`ConfigError`, `NotBuiltError`, `DependencyError`,
`TrackingError`, `DegenerateOutputError`, `NonFiniteLossError`) — the library never
parses arguments or calls `sys.exit`.

## Post-train gate

After the adapter is saved and before `push`, `train` generates greedily on `train.gate_prompts`
(default: three cyber prompts) and raises `DegenerateOutputError` when an answer is empty, shorter
than 8 characters or 3 words, looks like markup soup (2+ HTML-ish tags), has a distinct-bigram
ratio under 0.35, or repeats a 4-gram 3+ times. A finite
loss does not catch mode collapse; this gate does. Set `train.generation_gate: false` to skip it.

## Metrics (wandb / Goggle)

`train` reports to [Goggle](https://github.com/sourcepirate/goggles) with the
stock `wandb` client (`wandb>=0.31,<0.32`): history `train/loss`, `train/lr`,
`train/epoch`, `train/grad_norm`, `eval/loss`; summary `_total_steps`
(the Goggle progress bar reads this — `train.max_steps` is `-1` for
full-epoch runs), `train/steps`, `train/final_loss`, `eval/final_loss`.

```bash
python -m cyberft.cli -c configs/qlora-tiny.yaml train --wandb --push  # single command: train, report, merge, upload
python -m cyberft.cli -c configs/qlora-tiny.yaml train --wandb   # force on (needs key or WANDB_MODE)
python -m cyberft.cli -c configs/qlora-tiny.yaml train --no-wandb # force off
WANDB_MODE=offline python -m cyberft.cli -c configs/qlora-tiny.yaml train --smoke --wandb  # local, no network
```

Enablement: `wandb.enabled` (`auto` by default) with CLI override winning,
then config. `auto` means on with `WANDB_API_KEY` or
`WANDB_MODE=online/offline`, off in `--smoke` and off without a key.
On Goggle the injected `WANDB_*` env binds project/entity/run without
editing YAML; `--wandb` in the contract command makes a mis-wired job fail
at init (`TrackingError`) instead of completing with zero metrics.
`wandb.finish(exit_code=0)` marks the run `completed` only after the adapter
saves — a NaN loss or a failed save reports failed, never completed.
`train.report_to` stays for tensorboard-style backends; `"wandb"` there is
rejected because HF's built-in callback would finish the run before the
adapter saves.

## Operating notes

- **Throughput** (T4, PyTorch Mamba fallback, no `mamba-ssm`): measure on the
  target card; Ampere with fused kernels is roughly 4–5× faster.
- **Resume**: `train.resume: true` picks up the newest checkpoint automatically.
  Use a new `train.output_dir` when switching base models, or the run resumes
  from an incompatible adapter.
- **Corpus cache**: `fingerprint()` includes `model.id`; after switching base
  models, rebuild once with `data --force` (otherwise `NotBuiltError`).
- **Memory**: 0.5B 4-bit + LoRA fits comfortably in 16 GB at `micro_batch: 1`,
  `max_len: 1024`. The legacy 3B config is the one that needs `max_len: 2048`.
  Raise `micro_batch` before `max_len`.
- **Export RAM**: the CPU bf16 merge needs ~1 GB for 0.5B (~7 GB for 3B).
- **CI**: ruff, mypy and the CPU tests run on every push; the `image` job builds on PRs (no push) and pushes `:sha`/`:tiny`/`:latest` to GHCR on `main` pushes and `v*` tags. The GPU smoke test
  stays manual (`train -c configs/qlora-tiny.yaml --smoke` in the container).

## Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied` in `mamba_split_conv1d_scan_combined` | Mamba `out_proj` was quantised and fed to the fused kernel | keep `out_proj` in `model.bnb_skip_modules` |
| `NonFiniteLossError` during training | loss went NaN at that step | stop; lower `lr`, check `max_len` |
| `NonFiniteLossError` during evaluation | one pathological row | `make eval` names the row; drop it in the loader class in `cyberft/loaders.py` |
| `NonFiniteLossError` on a T4 (fp16) | fp16 SSM arithmetic on a long row | lower `max_len` (try 768), then `lr` to 1e-4 |
| `DegenerateOutputError` after training | adapter collapsed to repeating one answer | lower `lr`, raise `max_steps`, check the gate prompts; nothing was pushed |
| `No kernel image is available` from `mamba-ssm` | wrong CUDA arch | reinstall `requirements-fast.txt` on the target GPU |
| `ImportError: ... requires bitsandbytes` | runtime installed without the `train` extra | `pip install -e ".[train]"`, restart the kernel |
| `wandb.finish` never runs / Goggle status `unknown` | trainer crashed before `finish` | check logs for the pre-finish exception; only exit 0 after the adapter save marks `completed` |
| `ConfigError: train.report_to must not contain "wandb"` | HF callback would finish before the adapter saves | use the `wandb:` section (enabled/project/entity/tags) instead |
| `TrackingError: wandb.init failed` on Goggle | `inject_wandb` missing or token scope wrong | re-check the image contract flags and the project token |
| `DependencyError: wandb tracking is enabled but ...` | `--wandb` without the client installed | `pip install -e ".[train]"` or pass `--no-wandb` |
| `ConfigError: export.hf_repo is not set` | `push` with no repo configured | set `export.hf_repo` in YAML, e.g. `org/falcon-h1-0.5b-cyber` |
| `401` from the Hub on `push` | missing or wrong token | export `HF_TOKEN` with write access to the repo |
| `DependencyError: convert_hf_to_gguf.py not found` | llama.cpp absent outside the image | clone it to `export.llama_cpp_dir` (the image ships it) |
| `push ... incomplete, missing [...]` | upload did not land (token/scope/network) | fix access and rerun; push never reports a partial repo as success |

## Licence note

`reloading0101/threat-intelligence-dataset` is **CC-BY-NC-SA-4.0** (non-commercial);
check every source before commercial use. The base model ships under the Falcon-LLM
licence. Use the result only for authorised testing, research and education.
