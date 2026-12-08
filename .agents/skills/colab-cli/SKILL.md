---
name: colab-cli
description: >-
  Manage Google Colab VM sessions via `google-colab-cli` (from `PATH`, a
  project `uv` environment, or `uvx`). Use when asked to check Colab
  sessions/usage, provision a new CPU/GPU/TPU runtime, run scripts or batch
  jobs on Colab with live percentage-complete monitoring, install packages,
  sync files, inspect logs, or stop/clean up sessions. Reads `colab.toml` when
  present to configure session name and resources automatically, and asks the
  user for resource options when no `colab.toml` is present.
license: MIT (see LICENSE)
compatibility: Requires macOS or Linux, network access to Google Colab, and google-colab-cli (or uv/uvx); optional helper requires Python 3.11+.
metadata:
  author: felipepenha
  version: "1.4.0"
  repository: https://github.com/felipepenha/agents
---

# Colab CLI Operator

Operate Google Colab runtimes from any repository using `google-colab-cli`.

> **CLI-only rule:** Always operate Google Colab **strictly via `google-colab-cli`** (`colab new`, `colab upload`, `colab exec`, `colab run`, `colab install`, `colab download`, `colab stop`, etc.). **Never** fall back to automating Google Colab's web UI (`colab.research.google.com`) in a browser subagent to provision runtimes, upload notebooks, or execute cells. Only use `colab url` when the user explicitly requests a browser link, and only reference the Colab web UI when instructing the user to manually terminate orphan `[?]` sessions.
>
> **Platform note:** `google-colab-cli` supports **macOS and Linux** only.

---

## 1. Environment & Authentication

### Resolving the `colab` CLI
Before running any command, resolve how to invoke `colab` in this order (do **not** run `uv sync` or modify the project's `pyproject.toml` just to obtain the CLI):

1. **Global / active `PATH`:** If `command -v colab >/dev/null 2>&1` succeeds (e.g., `uv tool install google-colab-cli==0.8.0`, `pipx`, or an activated venv), invoke `colab ...`.
2. **Project `uv` environment:** Else if `.venv/bin/colab` exists, or `pyproject.toml` declares `google-colab-cli` (in `[project.dependencies]`, `[project.optional-dependencies]`, `[dependency-groups]` from `uv add --dev`, or `[tool.uv.dev-dependencies]`), invoke `uv run colab ...` (or `.venv/bin/colab` if `uv` is absent).
3. **Zero-install `uvx` fallback:** Else if `command -v uvx >/dev/null 2>&1` is available, invoke `uvx --from google-colab-cli==0.8.0 colab ...` (or `uv tool run --from google-colab-cli==0.8.0 colab ...` if only `uv` is on `PATH`). (`--from google-colab-cli==0.8.0` pins the package version and is required because the PyPI package name differs from the `colab` binary; `uv` caches the tool after the first run without touching the project.)
4. **Neither `colab` nor `uv`/`uvx` is installed:** Stop and ask the user how they would like to install it (recommended: install `uv` and run `uv tool install google-colab-cli==0.8.0`, or `pipx install google-colab-cli==0.8.0`).

You can also use the zero-dependency helper [`scripts/colab_helper.py`](scripts/colab_helper.py) to resolve the CLI (`python3 -B <skill_dir>/scripts/colab_helper.py resolve`), compute a validated execution plan (`python3 -B <skill_dir>/scripts/colab_helper.py plan <target_dir>`), run a live batch-job progress monitor (`python3 -B <skill_dir>/scripts/colab_helper.py monitor -`), or take a one-shot progress snapshot (`python3 -B <skill_dir>/scripts/colab_helper.py progress <log_file>`).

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
   - `high_mem = true` → `--high-mem` (for dual-shape runtimes CPU, `T4`, `A100`, and optional for `G4`, `H100`; omit for single-shape accelerators `L4`, `V5E1`, `V6E1`)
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
Unless the user has already explicitly specified the exact hardware, memory tier, and session preferences:

1. **Run a quick pre-flight & freshness check** before prompting the user:
   ```bash
   colab new --help   # Instant local check: confirms currently supported --gpu, --tpu, and --high-mem options
   colab sessions     # Checks whether a usable session already exists
   colab usage        # Shows current compute-unit balance and active burn rate
   ```
   - **Reconcile against the installed CLI every time:** Compare the `Supported:` lists and `--high-mem` notes in `colab new --help` against the reference tables below. If the installed CLI adds a new accelerator or removes one, reflect the live `colab new --help` list in your prompt (for any newly added accelerator not yet in the tables, label its specs/burn rate as *"check Colab UI / `colab usage`"* instead of guessing).
   - **CLI limitation:** `google-colab-cli` has **no** server-side catalog or pricing endpoint — it cannot query per-accelerator VRAM/RAM specs, burn rates, or plan entitlements remotely. The tables below are static reference estimates; run `colab update` if you want to check whether a newer CLI release has updated accelerator support.
2. **Present every runtime alternative (Standard / Low Memory vs. High-RAM) clearly organized** and ask the user to choose:

#### Included on Google AI Pro *(200 compute units/month)*

| Option | Memory Tier | CLI Flags | VRAM / HBM | System RAM & CPU | Approx. Burn Rate | ~Hours / 200 Units |
| --- | --- | --- | --- | --- | --- | --- |
| **CPU — Standard** *(default)* | Standard (Low) | *(none)* | None | 12 GiB RAM, 2 cores | ~0.08 units/hr | ~2,500 hrs |
| **CPU — High-RAM** | High-RAM | `--high-mem` | None | ~51 GiB RAM, 8 cores | ~0.14 units/hr | ~1,400 hrs |
| **NVIDIA T4 — Standard** | Standard (Low) | `--gpu T4` | 16 GB (15 GB usable) | 12.7 GiB RAM | ~1.1 units/hr | ~180 hrs |
| **NVIDIA T4 — High-RAM** | High-RAM | `--gpu T4 --high-mem` | 16 GB (15 GB usable) | 51 GiB RAM | ~1.3 units/hr | ~155 hrs |
| **NVIDIA L4** | High-RAM *(single shape)* | `--gpu L4` | 24 GB | 53 GiB RAM, 12 cores | ~1.5 – 2.0 units/hr | ~100 – 130 hrs |
| **NVIDIA A100 (40 GB)** | Standard | `--gpu A100` | 40 GB | 83.5 GiB RAM | ~5.3 – 5.4 units/hr | ~37 hrs |
| **NVIDIA A100 (80 GB)** | High-RAM | `--gpu A100 --high-mem` | 80 GB | 83.5 GiB RAM (High-RAM) | ~6.8 – 7.5 units/hr | ~26 – 29 hrs |
| **TPU v5e-1** | High-RAM *(single shape)* | `--tpu V5E1` | 16 GB HBM | High-RAM | ~2.9 – 3.0 units/hr | ~66 – 69 hrs |
| **TPU v6e-1** | High-RAM *(single shape)* | `--tpu V6E1` | 32 GB HBM | High-RAM | ~4.1 units/hr | ~49 hrs |

#### Pro+ / Ultra Only *(restricted since Aug 2026)*

| Option | Memory Tier | CLI Flags | VRAM / HBM | System RAM & CPU | Approx. Burn Rate | ~Hours / 200 Units |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA G4 (RTX PRO 6000)** | High-RAM *(no low-RAM shape)* | `--gpu G4` *(optional `--high-mem`)* | 96 GB | 176 GiB RAM, 48 cores | ~8.7 – 10.1 units/hr | ~20 – 23 hrs |
| **NVIDIA H100** | High-RAM *(no low-RAM shape)* | `--gpu H100` *(optional `--high-mem`)* | 80 GB | 167 GiB RAM | ~18.0 units/hr | ~11 hrs |

**Memory-tier notes:**
- **Dual-memory runtimes (Standard / Low Memory vs. High-RAM):** `CPU`, `T4`, and `A100` (40 GB Standard vs. 80 GB High-RAM) each offer two distinct choices. High-RAM (`--high-mem`) requires Colab Pro or Pro+ entitlement.
- **Single-shape High-RAM runtimes:** `L4`, `TPU v5e-1`, and `TPU v6e-1` have no low-memory variant; `--high-mem` is ignored by `google-colab-cli`.
- **Pro+ / Ultra GPUs:** `G4` (RTX PRO 6000) and `H100` provision High-RAM shapes (176 GiB / 167 GiB RAM) with no low-memory variant and require Colab Pro+ or Ultra.
- Burn rates and runtime hours are approximate estimates based on 200 monthly compute units (Google AI Pro); actual rates vary dynamically and can be checked via `colab usage`.

**How to prompt the user:**
- Use your structured choice tool (`ask_question` when available) to ask for:
  1. **Runtime & memory tier:** Present every applicable option in the organized order above (CPU → Pro GPUs → Pro TPUs → Pro+ / Ultra GPUs) with its memory tier, VRAM/RAM specs, approx. burn rate, and plan access (putting the best fit for the user's workload first as recommended). If the host's picker limits options per question (e.g., max 4 choices), render the full organized tables in your message first so all 11 alternatives stay visible, then ask the user to pick.
  2. **Lifecycle & session name** (if not specified): **Persistent session** (`colab new -s <name>`, stays alive until `colab stop`) vs. **Ephemeral one-shot job** (`colab run ...` or managed `colab new` + `colab stop`, auto-terminates on completion).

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
- If the chosen GPU fails with `503` (capacity unavailable) or `400` (no entitlement), keep retrying via CLI (`COLAB_CLI_ASSIGN_RETRIES` / `COLAB_CLI_RETRY_BACKOFF` or alternating user-approved accelerators via `colab new`) rather than falling back to the browser UI; ask the user before falling back to another tier (e.g., `L4`, `T4`, or CPU).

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

> **WebSocket proxy block handling:** If `colab exec` or `colab ssh` fails because a local HTTP proxy rejects WebSocket upgrades (`403 Forbidden: WebSocket upgrades are not allowed` / `WebSocketConnectionClosedException`), **stop any newly created VM immediately** (`colab stop -s <name>`), do **not** switch to browser automation or bypass the proxy, and report the blocker to the user.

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
> For any batch, training, inference, or long-running job, **automatically** launch the live `% complete` monitor in [Section 5](#5-batch-job-monitoring--complete) right away—do not wait for the user to ask.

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

---

## 5. Batch Job Monitoring (% Complete)

**Mandatory automatic monitor:** Whenever you send a **batch or long-running job** to Colab (e.g., training epochs, batch inference, prompt evaluation, dataset processing, parameter sweeps, or multi-cell notebooks), you **MUST automatically start the `% complete` status monitor immediately upon launch**—**never** wait for the user to ask `"status monitor"` or `"show percent complete"`.

### 1. Launch with Live Streaming Monitor (`colab_helper.py monitor`)
- Always pass **`--timeout 0`** (the default 30 s idle-output timeout aborts silent setup/checkpoint phases) and **`--env PYTHONUNBUFFERED=1`** (or `python -u` when launching via `!python ...`) so progress flushes live instead of buffering until exit.
- Pipe the Colab command directly into `scripts/colab_helper.py monitor -` with `set -o pipefail` (preserves `colab`'s exit code on failure) and `--log "$TMP_LOG"` (mirrors full raw output and tracebacks for inspection):
  ```bash
  set -o pipefail
  TMP_LOG=$(mktemp /tmp/colab-batch-XXXXXX.log)
  colab exec -s <name> -f <batch_job.py> --timeout 0 --env PYTHONUNBUFFERED=1 2>&1 \
    | python3 -B <skill_dir>/scripts/colab_helper.py monitor - \
        --label "<name> · <hardware>" \
        --total <N> \
        --log "$TMP_LOG"
  ```
  *(Omit `--total <N>` only if total items/epochs/steps are genuinely unknown; pass `--structured-only` when your script emits `[PROGRESS]` lines; for ephemeral `.py` batch jobs, replace `colab exec ...` with `colab run <resource flags> --timeout 0 --env PYTHONUNBUFFERED=1 <batch_job.py> 2>&1`.)*
- **Preventing false `100.0%` during warmup:**
  - `colab_helper.py` automatically filters common setup/warmup bars (`Downloading`, `Fetching`, `Loading safetensors`, `Loading checkpoint shards`, `Capturing CUDA graphs`, `torch.compile`) into `Stage: ...` instead of advancing batch `%`.
  - Passing **`--total <N>`** starts the bar cleanly at **`0.0% (0/<N>)`** during model loading/compilation and ignores any library progress bar whose denominator does not match `<N>` (e.g., `3/3` safetensors shards or `35/35` CUDA graphs).
- **What `monitor` does continuously in real time:**
  - Streams incremental chunks (including `\r` `tqdm` updates) at ~1 s refresh, auto-calculating **elapsed time**, **ETA**, and **`Stage:`**:
    ```text
    [colab-a100-hm · NVIDIA A100-SXM4-80GB] [████████████░░░░░░░░] 60.0% (300/500) | Elapsed: 04m 12s | ETA: ~02m 48s
    ```
  - Auto-adapts to the output stream: updates an in-place bar in a TTY, or emits clean newline-terminated updates on percentage/stage change or every `--heartbeat` (default `10 s`) in non-TTY agent task panes.
  - Exits immediately with a final `Done` line when `colab` finishes (EOF).
- **Attaching to an existing log file:** If a job is already logging to `$TMP_LOG`, run `python3 -B <skill_dir>/scripts/colab_helper.py monitor "$TMP_LOG" --label "<name> · <hardware>" --total <N> --stop-at-100` (or pass `--done-file <path>`), or grab a one-shot snapshot with `colab_helper.py progress "$TMP_LOG" --total <N> --json`.

### 2. Progress Reporting & Parsing
- **When writing or wrapping a batch script** that does not already report progress, emit flushed structured lines (throttled sensibly—e.g., every N items or every few seconds—to avoid flooding logs):
  ```python
  print(f"[PROGRESS] {done / total * 100:.1f}% ({done}/{total}) | stage=decoding", flush=True)
  ```
- **Native formats parsed automatically** by `monitor` and `progress`: structured `[PROGRESS]`, `tqdm` bars (with `\r` / ANSI codes), `Epoch X/Y`, `Step X/Y`, `Batch X/Y`, bracketed `(done/total)` / `[done/total]`, and generic `NN%` lines (excluding warmup/download bars).
- If total work is genuinely unknown (e.g., open-ended stream or early-stopping without a fixed step count), the monitor displays `N/A` alongside live elapsed time and `Stage:` rather than fabricating an estimate.

### 3. Automatic Chat Status Monitor (Every 10 s, Non-Blocking)
Do **not** launch a batch job and go silent waiting for completion—automatically keep a live `% complete` monitor visible in chat from launch until `100.0%` (or failure):

1. **Launch asynchronously** (background shell task) using the piped `colab_helper.py monitor -` command above, and capture the background task ID.
2. **Immediately post the initial `% complete` status monitor block** (starting at `0.0%`—**always include the `[░░░░...]` bar and `%` even during model loading or `torch.compile` warmup**):
   ```text
   Colab Batch Monitor (`<name>` · `<hardware>`)
   [░░░░░░░░░░░░░░░░░░░░] 0.0% (0/500) | Elapsed: 00m 00s | ETA: -- | Stage: starting | Status: running
   ```
3. **Immediately arm a non-blocking `10 s` monitor timer** (default **10 seconds**, unless the user requests another cadence):
   - Use the host's native timer tool (e.g., `schedule` with `DurationSeconds=10` and `TimerCondition=<background_task_id>` so the timer cancels automatically if the job finishes early). **Never** spin in a blocking shell `sleep` loop.
4. **On every 10 s wakeup while the job is still running:**
   - Read the latest monitor output from the background task (or run `python3 -B <skill_dir>/scripts/colab_helper.py progress "$TMP_LOG" --total <N> --json`). **Never** poll with a second `colab exec` (it queues behind the busy Jupyter kernel; for detached VM processes, inspect via `colab ssh -s <name> -- tail -n 20 <remote_log>`).
   - Update `update_focus` (e.g., `"Colab batch monitor: 24.0% (120/500)"`).
   - Post the refreshed `% complete` monitor block (always keeping the progress bar, `%`, `(done/total)`, elapsed time, ETA, and current stage/status), then re-arm the `10 s` timer with `TimerCondition=<background_task_id>`.

### 4. Completion, Failure & Cleanup
- As soon as the background monitor command exits (`100.0%` or error):
  1. Cancel any active monitor timer immediately (if not already cancelled by `TimerCondition`).
  2. If the job failed (non-zero exit via `pipefail`), read the tail of `$TMP_LOG` to surface the exact error/traceback.
  3. Post the final `100.0%` monitor summary (or failure status), total elapsed time, produced artifacts, and updated `colab usage` balance.
  4. Remove the temporary local log file (`rm "$TMP_LOG"`).
  5. For **ephemeral** jobs, ensure `colab stop -s <name>` runs (if using a managed session); for **persistent** sessions, remind or confirm with the user whether to stop the VM so idle compute units are not burned.
