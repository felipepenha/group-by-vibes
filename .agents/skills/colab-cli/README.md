# colab-cli

Agent skill for operating Google Colab runtimes via `google-colab-cli` ([`SKILL.md`](SKILL.md)).

Instead of memorizing and typing Google Colab CLI commands, you can ask your AI agent to provision runtimes, sync code, install dependencies, run and monitor batch jobs with live percentage complete, inspect logs, and clean up sessions for you.

> **Platform note:** `google-colab-cli` currently supports **macOS and Linux** only.

---

## 1. Installation & Setup

### Install the skill in a repository (via `npx skills`)

From the root of any project where you want to use the `colab-cli` skill:

```bash
# Install into the current repository
npx skills add https://github.com/felipepenha/agents --skill colab-cli

# Or install globally across all your projects
npx skills add https://github.com/felipepenha/agents --skill colab-cli -g

# Install specifically for Claude Code (.claude/skills/colab-cli locally, or ~/.claude/skills/colab-cli with -g)
npx skills add https://github.com/felipepenha/agents --skill colab-cli -a claude-code
npx skills add https://github.com/felipepenha/agents --skill colab-cli -a claude-code -g
```

> **Claude Code:** Passing `-a claude-code` ensures `npx skills` places or links the skill directly into `.claude/skills/colab-cli` (or `~/.claude/skills/colab-cli` with `-g`) instead of only `.agents/skills/`.

### `google-colab-cli` Availability

If [`uv`](https://docs.astral.sh/uv/) (`uvx`) is installed on your machine, the skill works **out of the box with no per-project installation** via `uvx --from google-colab-cli==0.8.0 colab ...`.

Optionally, you can install the CLI globally or pin it in a Python/`uv` project:

```bash
# Install once globally (recommended if you use Colab across repos)
uv tool install google-colab-cli==0.8.0

# Or add as a dev dependency in a uv project
uv add --dev google-colab-cli==0.8.0
```

On the first Colab call, Google OAuth2 will open a browser window to sign in (token cached in your OS keyring). If you prefer headless auth via `gcloud`, see the auth section in [`SKILL.md`](SKILL.md).

---

## 2. How to Use the Agent Skill

The skill at [`SKILL.md`](SKILL.md) is discovered automatically by agents in repositories where it is installed.

### Option A: Zero-Prompt Runs with `colab.toml` (Recommended)

Add a `colab.toml` anywhere in your project's directory tree (for example `my_project/colab.toml` or `my_project/config/colab.toml`). When you ask the agent to run that project, it finds `colab.toml` automatically and provisions/reuses the session using the declared hardware configuration instead of prompting for hardware options.

```toml
[session]
name = "colab-example-cpu"
lifecycle = "persistent"    # "persistent" (keep VM alive) or "ephemeral" (auto-stop after run)

[resource]
type = "cpu"                # "cpu", "gpu", or "tpu"
# accelerator = "T4"        # Required for gpu (T4, L4, G4, H100, A100) or tpu (V5E1, V6E1)
high_mem = false            # true for high-RAM shape (CPU, T4, A100; Colab Pro/Pro+)

[run]
entrypoint = "main.py"      # Script or notebook to execute
install_pyproject = true    # Install dependencies from pyproject.toml before running
sync_dir = true             # Sync the whole project directory to the VM (for multi-file codebases)
remote_dir = "/content/app" # Destination directory on the VM when sync_dir = true
```

### Option B: Interactive Resource Selection (No `colab.toml`)

If no `colab.toml` is found in the target directory tree, the agent runs a quick pre-flight check (`colab new --help` to confirm the installed CLI's current `--gpu`, `--tpu`, and `--high-mem` options, plus `colab sessions` and `colab usage`), then **presents every Low-Memory (Standard) vs. High-RAM runtime alternative** clearly organized by plan tier and hardware type (see [Section 5](#5-typical-resources-on-google-ai-pro)) and asks you to choose:
- **Runtime & memory tier:** Every applicable Standard (Low Memory) and High-RAM option across CPU, GPU, and TPU with VRAM/HBM, System RAM/CPU, approx. burn rate, and plan access
- **Lifecycle & session name:** Persistent session (`colab new`) or ephemeral one-shot run (`colab run` / auto-stop)

---

## 3. Quick Start: Run the Bundled Example

The [`example/`](example/) folder inside this skill contains a minimal runnable project:
- [`example/colab.toml`](example/colab.toml) — Configures a persistent CPU session (`colab-example-cpu`) with directory sync and dependency installation.
- [`example/pyproject.toml`](example/pyproject.toml) — Declares a lightweight dependency (`humanize`).
- [`example/main.py`](example/main.py) — Prints Colab runtime info to verify execution.

To run it from the repository root, prompt your agent:

> "Run `.agents/skills/colab-cli/example/` on Colab."

When you're done, ask:

> "Stop the `colab-example-cpu` Colab session."

---

## 4. Example Agent Prompts

| Goal | What to Ask the Agent |
| --- | --- |
| Check active sessions & balance | *"List my active Colab sessions and compute unit balance."* |
| Run a configured project | *"Run `.agents/skills/colab-cli/example/` on Colab."* |
| Provision a new runtime | *"Start a new Colab session for training."* *(agent asks for hardware)* |
| Run a specific script | *"Run `train.py` on my existing Colab session."* |
| Run & monitor a batch job | *"Run `batch_infer.py` on Colab."* *(automatically starts a 10 s `% complete` status monitor from `0.0%` to `100.0%` via `colab_helper.py monitor`, filtering warmup/download bars)* |
| Install dependencies | *"Install dependencies from `pyproject.toml` on my Colab session."* |
| Transfer files | *"Download `/content/app/model.pt` from Colab to `./artifacts/`."* |
| Open session in browser | *"Give me the browser URL for my active Colab session."* |
| Export execution history | *"Export my Colab session log as a Jupyter notebook."* |
| Clean up / stop billing | *"Stop and remove my Colab session."* |

---

## 5. Typical Resources on Google AI Pro

**200 compute units** (monthly deposit on **Google AI Pro**) gives approximately the following runtime hours across Colab's Standard (Low Memory) and High-RAM options:

### Included on Google AI Pro

| Runtime Option | Memory Tier | CLI Flags | VRAM / HBM | System RAM & CPU | Approx. Burn Rate | Total Hours for 200 Units |
| --- | --- | --- | --- | --- | --- | --- |
| **CPU — Standard** *(default)* | Standard (Low) | *(none)* | None | 12 GiB RAM, 2 cores | ~0.08 units/hr | **~2,500 hrs** |
| **CPU — High-RAM** | High-RAM | `--high-mem` | None | ~51 GiB RAM, 8 cores | ~0.14 units/hr | **~1,400 hrs** |
| **NVIDIA T4 — Standard** | Standard (Low) | `--gpu T4` | 16 GB (15 GB usable) | 12.7 GiB RAM | ~1.1 units/hr | **~180 hrs** |
| **NVIDIA T4 — High-RAM** | High-RAM | `--gpu T4 --high-mem` | 16 GB (15 GB usable) | 51 GiB RAM | ~1.3 units/hr | **~155 hrs** |
| **NVIDIA L4** | High-RAM *(single shape)* | `--gpu L4` | 24 GB | 53 GiB RAM, 12 cores | ~1.5 – 2.0 units/hr | **~100 – 130 hrs** |
| **NVIDIA A100 (40 GB)** | Standard | `--gpu A100` | 40 GB | 83.5 GiB RAM | ~5.3 – 5.4 units/hr | **~37 hrs** |
| **NVIDIA A100 (80 GB)** | High-RAM | `--gpu A100 --high-mem` | 80 GB | 83.5 GiB RAM (High-RAM) | ~6.8 – 7.5 units/hr | **~26 – 29 hrs** |
| **TPU v5e-1** | High-RAM *(single shape)* | `--tpu V5E1` | 16 GB HBM | High-RAM | ~2.9 – 3.0 units/hr | **~66 – 69 hrs** |
| **TPU v6e-1** | High-RAM *(single shape)* | `--tpu V6E1` | 32 GB HBM | High-RAM | ~4.1 units/hr | **~49 hrs** |

### Pro+ / Ultra Only *(restricted since Aug 2026)*

| Runtime Option | Memory Tier | CLI Flags | VRAM / HBM | System RAM & CPU | Approx. Burn Rate | Total Hours for 200 Units |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA G4 (RTX PRO 6000)** | High-RAM *(no low-RAM shape)* | `--gpu G4` *(optional `--high-mem`)* | 96 GB | 176 GiB RAM, 48 cores | ~8.7 – 10.1 units/hr | **~20 – 23 hrs** |
| **NVIDIA H100** | High-RAM *(no low-RAM shape)* | `--gpu H100` *(optional `--high-mem`)* | 80 GB | 167 GiB RAM | ~18.0 units/hr | **~11 hrs** |

> **Keeping the list fresh:** Run `colab new --help` anytime (instant, local) to confirm the exact `--gpu`, `--tpu`, and `--high-mem` flags supported by your installed `google-colab-cli`, and `colab update` to check for newer CLI releases. Note that `google-colab-cli` has no server-side catalog or pricing endpoint, so VRAM/RAM specs, burn rates, and plan restrictions above are reference estimates (verify live consumption via `colab usage`).

---

## 6. Development & Offline Tests

This skill includes a zero-dependency stdlib `unittest` suite in [`tests/`](tests/) covering [`scripts/colab_helper.py`](scripts/colab_helper.py), documentation/link integrity, [`example/`](example/), and offline `google-colab-cli` flag contracts (no Colab server calls or auth required). Use `-B` so Python does not write `__pycache__` bytecode inside the skill directory:

```bash
python3 -B -m unittest discover -s .agents/skills/colab-cli/tests -v
```

---

## Reference

For the full list of supported flags, retry tuning (`503 Service Unavailable`), and underlying CLI behavior used by the agent, see [`SKILL.md`](SKILL.md).
