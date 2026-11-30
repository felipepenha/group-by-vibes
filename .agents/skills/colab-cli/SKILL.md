---
name: colab-cli
description: >-
  Manage Google Colab VM sessions via `google-colab-cli` (from `PATH`, a
  project `uv` environment, or `uvx`). Use when asked to check Colab
  sessions/usage, provision a new CPU/GPU/TPU runtime, run scripts or commands
  on Colab, install packages, sync files, inspect logs, or stop/clean up
  sessions. Reads `colab.toml` when present to configure session name and
  resources automatically, and asks the user for resource options when no
  `colab.toml` is present.
license: MIT (see LICENSE)
compatibility: Requires macOS or Linux, network access to Google Colab, and google-colab-cli (or uv/uvx); optional helper requires Python 3.11+.
metadata:
  author: felipepenha
  version: "1.0.0"
  repository: https://github.com/felipepenha/agents
---

# Colab CLI Operator

Operate Google Colab runtimes from any repository using `google-colab-cli`.

> **Platform note:** `google-colab-cli` supports **macOS and Linux** only.

---

## 1. Environment & Authentication

### Resolving the `colab` CLI
Before running any command, resolve how to invoke `colab` in this order (do **not** run `uv sync` or modify the project's `pyproject.toml` just to obtain the CLI):

1. **Global / active `PATH`:** If `command -v colab >/dev/null 2>&1` succeeds (e.g., `uv tool install google-colab-cli==0.8.0`, `pipx`, or an activated venv), invoke `colab ...`.
2. **Project `uv` environment:** Else if `.venv/bin/colab` exists, or `pyproject.toml` declares `google-colab-cli` (in `[project.dependencies]`, `[project.optional-dependencies]`, `[dependency-groups]` from `uv add --dev`, or `[tool.uv.dev-dependencies]`), invoke `uv run colab ...` (or `.venv/bin/colab` if `uv` is absent).
3. **Zero-install `uvx` fallback:** Else if `command -v uvx >/dev/null 2>&1` is available, invoke `uvx --from google-colab-cli==0.8.0 colab ...` (or `uv tool run --from google-colab-cli==0.8.0 colab ...` if only `uv` is on `PATH`). (`--from google-colab-cli==0.8.0` pins the package version and is required because the PyPI package name differs from the `colab` binary; `uv` caches the tool after the first run without touching the project.)
4. **Neither `colab` nor `uv`/`uvx` is installed:** Stop and ask the user how they would like to install it (recommended: install `uv` and run `uv tool install google-colab-cli==0.8.0`, or `pipx install google-colab-cli==0.8.0`).

You can also use the zero-dependency helper [`scripts/colab_helper.py`](scripts/colab_helper.py) to resolve the CLI (`python3 -B <skill_dir>/scripts/colab_helper.py resolve`) or compute a validated execution plan (`python3 -B <skill_dir>/scripts/colab_helper.py plan <target_dir>`).

In all examples below, `colab` refers to the resolved invocation (`colab`, `uv run colab`, `uvx --from google-colab-cli==0.8.0 colab`, or `uv tool run --from google-colab-cli==0.8.0 colab`).

### Global Flags & Auth
- Global flags (`--auth`, `--logtostderr`, `--config`, `-c`/`--client-oauth-config`) must be placed **before** the subcommand:
  ```bash
  colab --logtostderr sessions
  ```
- **Default auth:** `--auth oauth2` (browser consent on first run, cached in OS keyring).
- **Headless auth:** `--auth adc` after running:
  ```bash
  gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  ```
- **Do not confuse `--auth` with `colab auth`:** CLI `--auth` authenticates your local CLI against Google; `colab auth` injects VM-side GCP credentials into the remote kernel (and requires an interactive TTY).
- Verify auth and account balance before provisioning:
  ```bash
  colab sessions
  colab usage
  ```

---

## 2. Resource Configuration (`colab.toml` or Ask User)

**BEFORE creating any new session (`colab new` or `colab run`)**, search for `colab.toml` across the **directory tree of the target directory and its subdirectories** (e.g., `<target_dir>/colab.toml`, `<target_dir>/config/colab.toml`, etc., excluding `.venv` and `.git`), and fall back to checking ancestor directories up to the repository root if none is found inside the target tree:

```bash
find <target_dir> -name colab.toml -not -path '*/.venv/*' -not -path '*/.git/*'
```

- If **multiple** `colab.toml` files are found in the target tree and the user didn't specify which one to use, ask the user to pick one.
- When `colab.toml` lives in a nested config subdirectory (e.g., `<project_dir>/config/colab.toml`), treat the **target project root** (the directory containing `pyproject.toml`, or `<target_dir>`) as `<project_dir>` for `sync_dir`, `pyproject.toml`, and `entrypoint` resolution (falling back to the directory of `colab.toml` if the path exists there).

### Case A: `colab.toml` is present (skip interactive resource prompt)
Read the discovered `colab.toml` and apply the user-configured settings declared in `colab.toml` directly (skipping the interactive hardware prompt):

```toml
[session]
name = "colab-example-cpu"
lifecycle = "persistent"  # "persistent" (`colab new`) or "ephemeral" (`colab run` or managed + `colab stop`)

[resource]
type = "cpu"              # "cpu", "gpu", or "tpu"
# accelerator = "T4"      # Required when type = "gpu" (T4, L4, G4, H100, A100) or "tpu" (V5E1, V6E1)
high_mem = false          # true -> pass --high-mem (CPU, T4, A100; Pro/Pro+ only)

[run]
entrypoint = "main.py"      # Script/notebook relative to <project_dir> (or colab.toml dir)
install_pyproject = true    # Install pyproject.toml in <project_dir> via `colab install -r` before exec
sync_dir = true             # Optional: archive & extract <project_dir> to remote_dir before exec (for multi-file codebases)
remote_dir = "/content/app" # Target directory on the VM when sync_dir = true (default: /content/app)
```

> **Accelerator validation gotcha:** Upstream `colab new` / `colab run` silently falls back an unrecognized `--gpu` string to `A100`. Always validate `accelerator` against `T4`, `L4`, `G4`, `H100`, `A100` (GPU) or `V5E1`, `V6E1` (TPU) before invoking the CLI.

Execution flow when `colab.toml` is found:
1. Check `colab sessions`. If `[session].name` is already active, reuse it; otherwise build `<resource flags>` from `[resource]`:
   - `type = "cpu"` → no `--gpu`/`--tpu` flag
   - `type = "gpu"` → `--gpu <accelerator>`
   - `type = "tpu"` → `--tpu <accelerator>`
   - `high_mem = true` → `--high-mem` (only for CPU, `T4`, `A100`; omit for single-shape accelerators `L4`, `V5E1`, `V6E1`)
2. **Direct ephemeral `.py` (`lifecycle = "ephemeral"` only when `sync_dir` is false/omitted, `install_pyproject` is false/omitted or `<project_dir>/pyproject.toml` does not exist, and `entrypoint` is a `.py` file):**
   - Run `colab run <resource flags> [-s <name>] <project_dir>/<entrypoint>` (auto-stops the VM on exit).
3. **Managed flow (`lifecycle = "persistent"`, or `lifecycle = "ephemeral"` with `sync_dir = true`, `install_pyproject = true`, or a `.ipynb` entrypoint):**
   - Create session if needed: `colab new -s <name> <resource flags>`
   - If `sync_dir = true`: archive `<project_dir>` (e.g., via `python3 -B <skill_dir>/scripts/colab_helper.py archive <project_dir> "$TMP_TAR"`), upload it, extract into `remote_dir` (default `/content/app`), and remove the temporary remote tarball with `colab rm`:
     ```bash
     TMP_BASE=$(mktemp /tmp/colab-sync-XXXXXX)
     TMP_TAR="${TMP_BASE}.tar.gz"
     python3 -B <skill_dir>/scripts/colab_helper.py archive "<project_dir>" "$TMP_TAR"
     colab upload -s <name> "$TMP_TAR" /content/.colab_sync.tar.gz
     rm "$TMP_BASE" "$TMP_TAR"
     echo '!mkdir -p "<remote_dir>" && tar --warning=no-unknown-keyword -xzf /content/.colab_sync.tar.gz -C "<remote_dir>"' | colab exec -s <name>
     colab rm -s <name> /content/.colab_sync.tar.gz
     ```
   - If `install_pyproject = true` and `<project_dir>/pyproject.toml` exists: `colab install -s <name> -r <project_dir>/pyproject.toml`
   - If `entrypoint` is set:
     - When `sync_dir = true` and `entrypoint` is a `.py` script: run inside `remote_dir` so relative imports and sibling files resolve (`echo '!cd "<remote_dir>" && python "<entrypoint>"' | colab exec -s <name>`).
     - When `sync_dir = false/omitted` or `entrypoint` ends with `.ipynb`: `colab exec -s <name> -f <project_dir>/<entrypoint>`.
   - **Ephemeral cleanup:** If `lifecycle = "ephemeral"`, **always** run `colab stop -s <name>` afterward (even if an intermediate command fails) so the VM is not leaked.
4. Only ask the user if `colab.toml` is missing a required value (e.g. `type = "gpu"` with no `accelerator`).

### Case B: No `colab.toml` is present (ask the user first)
Unless the user has already explicitly specified the exact hardware and session preferences:

1. Check existing active sessions (`colab sessions`) and compute-unit balance (`colab usage`) so you can inform the user if a usable session already exists.
2. **Ask the user which resource options to choose from** (use `ask_question` when available):
   - **Accelerator / Resource type:**
     - **CPU** *(default — omit `--gpu` and `--tpu`)*
     - **GPU (`--gpu`):** `T4`, `L4`, `G4`, `H100`, `A100` *(availability varies by Colab subscription tier)*
     - **TPU (`--tpu`):** `V5E1`, `V6E1` *(availability varies by Colab subscription tier)*
   - **Memory shape (`--high-mem`):**
     - Standard RAM vs. High-RAM (`--high-mem`, requires Colab Pro or Pro+ entitlement; applies to CPU, `T4`, `A100`, etc.; **ignored** for single-shape accelerators `L4`, `v5e1`, `v6e1`).
   - **Lifecycle & naming** (if not specified):
     - Persistent session (`colab new -s <name>`) vs. ephemeral one-shot job (`colab run ...`, auto-terminates on completion).

Do **not** guess or silently allocate a billable GPU/TPU without either a `colab.toml` or the user's explicit choice.

---

## 3. Session Lifecycle

### Inspect Sessions & Compute Units
```bash
colab sessions               # List all active server sessions (prunes stale local state)
colab status [-s <name>]     # Show hardware, machine shape, IDLE/BUSY, last execution
colab usage                  # Show compute-unit balance and burn rate
colab new --help             # Confirm supported accelerator flags
```

### Create a Session
Always pass `-s <name>` so the session is easy to reference:
```bash
colab new -s <name>                           # CPU
colab new -s <name> --gpu T4                  # GPU (T4, L4, G4, H100, A100)
colab new -s <name> --gpu A100 --high-mem     # High-RAM GPU (Pro/Pro+)
colab new -s <name> --tpu V5E1                # TPU (V5E1, V6E1)
```

### Handling `503 Service Unavailable` & Retries
`colab new` has built-in exponential backoff retries for `502`/`503`/`504` and read timeouts (`COLAB_CLI_ASSIGN_RETRIES=3`, `COLAB_CLI_RETRY_BACKOFF=10`, so `10s -> 20s -> 40s`).

- Debug backend responses with `--logtostderr`:
  ```bash
  colab --logtostderr new -s <name> --gpu A100
  ```
- Tune retries:
  ```bash
  COLAB_CLI_ASSIGN_RETRIES=6 COLAB_CLI_RETRY_BACKOFF=15 \
    colab --logtostderr new -s <name> --gpu A100
  ```
- If the chosen GPU fails with `503` (capacity unavailable) or `400` (no entitlement), ask the user before falling back to another tier (e.g., `L4`, `T4`, or CPU).

### Access & Cleanup
```bash
colab url -s <name>             # Print browser URL attached to this VM
colab url -s <name> --open      # Open in default browser
colab restart-kernel -s <name>  # Reset kernel memory, keep VM & files
colab stop -s <name>            # Shut down kernel, terminate VM, remove local entry
```
- When only **one** session is active, `-s <name>` can be omitted.
- **Always remind or confirm stopping sessions** when work is done so idle VMs do not burn compute units.
- **Orphan sessions (`[?]`)** shown by `colab sessions` were created outside this CLI and must be terminated from the Colab web UI (**Runtime → Manage sessions → Terminate**).

---

## 4. Interacting with a Session

A session is a live Jupyter kernel in `/content`. **Kernel state persists across `colab exec` calls** until `restart-kernel` or `stop`.

### Execute Code
```bash
# Local Python script or Jupyter notebook (no manual upload needed)
colab exec -s <name> -f <script.py>
colab exec -s <name> -f <analysis.ipynb>

# Inline Python via stdin
echo 'import torch; print(torch.cuda.is_available())' | colab exec -s <name>

# Environment variables, no idle-output timeout, and plot capture
colab exec -s <name> -f <train.py> --env WANDB_MODE=disabled --timeout 0 --output-image <plot.png>
```

### Shell Commands
- One-shot shell command via SSH (preferred when local SSH key is configured):
  ```bash
  colab ssh -s <name> -- nvidia-smi
  ```
- Fallback via IPython `!` or `%%bash` if SSH is unavailable:
  ```bash
  echo '!df -h /content' | colab exec -s <name>
  ```
- **Agent restriction:** Do **not** launch interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`, `colab edit`) from an agent tool call—they block waiting for human terminal input (and bare `colab ssh` creates a billable session if none is saved). Give those commands to the user to run directly if needed.

### Install Packages
```bash
colab install -s <name> transformers datasets accelerate
colab install -s <name> -r <requirements_txt>
colab install -s <name> -r <pyproject_toml>   # Uses uv pip install -r on the VM
```
> Note: `-r <pyproject_toml>` installs `[project.dependencies]` via `uv` on the VM (not supported by the `pip` fallback, and does not apply lockfile pins or optional groups). For locked/reproducible installs, export first with `uv export --no-hashes --no-dev --no-emit-project -o <requirements_txt>`.

### File Operations & Logs
```bash
colab ls -s <name> [path]                       # Default: content
colab upload -s <name> <local_path> /content/remote
colab download -s <name> /content/remote <local_path>
colab rm -s <name> /content/remote
colab log -s <name> -n 20                       # Recent events
colab log -s <name> -o <export.ipynb>           # Also .md, .txt, .jsonl
```

### Ephemeral One-Shot Jobs
`colab run` executes `.py` scripts only (for `.ipynb` notebooks, use `colab exec -f` inside a managed session and call `colab stop` afterward):

```bash
colab run --gpu T4 <train.py> --epochs 5        # Provisions, runs, and tears down VM
colab run --gpu T4 -s debug --keep <train.py>   # Keep VM alive afterward
```
