# Troubleshooting log

Problems we hit while running the project, what caused them, and how we fixed them. Grouped by where they
happened. If you hit something new, add it here.

---

## Connecting to CARC

| Problem | Cause | Fix |
|---|---|---|
| `ssh: Could not resolve hostname discovery.usc.edu` | Not on USC's network: the USC VPN is disconnected (it drops on its own sometimes). | Reconnect Cisco Secure Client to `vpn.usc.edu`, then `ssh` again. Jobs keep running while you're disconnected. |
| `ssh: connect to host discovery.usc.edu port 22: Operation timed out` on campus | The campus Wi-Fi in use (e.g. eduroam / guest) isn't one CARC accepts, and the VPN refuses to connect on campus. | Switch to **USC Secure Wireless**. Fallback: phone hotspot + VPN. |
| Session drops after sitting idle (`Connection reset by peer`, `Broken pipe`) | Idle connection timed out. | `ssh -o ServerAliveInterval=60 ...`, or once: `printf "Host discovery.usc.edu\n  ServerAliveInterval 60\n" >> ~/.ssh/config`. |
| Cisco VPN: "Untrusted Server Blocked", then "Connect capability is unavailable" (older macOS) | The VPN server's root certificate (SSL.com TLS RSA Root CA 2022) wasn't trusted by the old macOS. | Temporary: verify the certificate fingerprint and trust it with `sudo security add-trusted-cert`. Real fix: update macOS. |
| First `ssh` asks "authenticity of host can't be established" | First connection from this laptop. | Type `yes`. Password = USC NetID password, then Duo. |

## Laptop (macOS) setup

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` for packages that are installed | `python` was a shell alias to a different Python. | Use `python3` or `command python`. |
| Black / empty simulator window | Apple's Python 3.9 with an old Tk. | Install Python 3.12 from python.org; use `MUJOCO_GL=cgl` on macOS. |
| `setup_env.sh` fails building `egl_probe` / CMake | The lockfile names the package `hf_libero`, but the filter only excluded `hf-libero`. | Filter both spellings: `grep -viE "^(hf[-_]libero\|robomimic)=="` (fixed in the repo). |
| Crash on the GPU (MPS) with an `initWithBuffer:offset:descriptor:` selector error | MPS not supported on the old macOS version. | Run on CPU (`device: cpu`). Too slow for real runs (~15 min per episode), so all real runs moved to CARC. |
| `zsh: no matches found` with `scp ...:/path/*.png` | zsh expands `*` locally before `scp` runs. | Quote the remote path: `scp 'user@host:/path/*.png' ~/Downloads/`. |
| `scp` "Not a directory" | Ran the Mac-side `scp` inside the CARC terminal. | Run `scp` in a Mac terminal tab. |
| VS Code: "isort client: couldn't create connection", `spawn Unknown system error -8` | The isort extension points at a Python it can't run. | Harmless. Select a normal Python interpreter or disable isort. |

## CARC environment

| Problem | Cause | Fix |
|---|---|---|
| Jobs die with `No module named torch` | Submitting `sbatch` from a shell where the conda env was already active. | Submit from a fresh login shell; `carc/env.sh` now also adds `export PATH="$CONDA_PREFIX/bin:$PATH"` after `conda activate`. Wrap one-off commands as `bash -c 'source carc/env.sh && ...'`. |
| `set -u` errors right after sourcing the env | conda's shell hook references unset variables. | Source `carc/env.sh` **before** `set -u` in batch scripts. |
| PyTorch errors on P100 GPUs | Current PyTorch doesn't support P100s. | Request A40 / A100 / L40S (`--constraint="a40\|a100\|l40s"`), never P100. Leave V100 out of jobs that run SmolVLA or Robometer (bf16). |
| LIBERO scene files only partly downloaded during setup (`CAS Client Error` from Hugging Face) | Temporary download error. | Run `get_assets_path()` again (it downloads what's missing); check that all files are present (586 fetched). |
| Train states can't be generated on CPU nodes | LIBERO env rendering needs EGL, which needs a GPU node. | Run `gen_train_states.py` on a GPU node. |

## Slurm and the queue

| Problem | Cause | Fix |
|---|---|---|
| Jobs showed **COMPLETED** after ~20 s but produced nothing (Nov 22 collection chain) | `carc/shards.sbatch` started the shards in the background and ran a plain `wait`, which returns 0 even when every shard crashes. The shards had crashed with `FileNotFoundError: runs/train_states/task3.npz`. | `shards.sbatch` now waits on each process and exits non-zero if any shard fails, so crashes show as FAILED. Always check the shard logs once a job starts. |
| Train-state generation stopped at task 3 | A reproducibility assert: re-seeding gave a different layout (diff 0.0172, up to 0.131 for task 9). Root cause: LIBERO's object-placement sampler list grows with every reset (tasks 3, 8, 9), so the layout depends on how many resets came before, not only on the seed. | Short term: turned the assert into a warning (collection uses the saved states, not the seeds; the eval-overlap check still runs). Proper fix now in the repo: `seeded_placement_reset` in `gen_train_states.py`. Our training states were generated before that fix, so they are valid layouts but not reproducible from their seeds. |
| GPU jobs pending for hours with `(Priority)` | The gpu partition was full (weekend nights, Monday). | (1) Allow more GPU types: `scontrol update JobId=<id> TresPerNode=gres/gpu:1 Features="a40\|a100\|l40s"`. (2) Shorter time limits start sooner: `scontrol update JobId=<id> TimeLimit=03:00:00` (you can only lower it). (3) Remove unneeded steps from dependency chains. (4) Use the debug partition. |
| Cancelling the first job in a chain leaves the rest stuck forever (`DependencyNeverSatisfied`) | `afterok` dependencies can never be met once the job they wait on is cancelled. | Clear the dependency first (`scontrol update JobId=<next> Dependency=`), then cancel. |
| Debug partition limits | 1 A40 node (2 GPUs), 1-hour jobs, max 5 submitted jobs per person (`QOSMaxSubmitJobPerUserLimit`). | Split work into 1-hour pieces (the scripts resume and skip finished episodes), chain them with `--dependency=singleton` (same job name runs one at a time), use different job names to run 2 at once, and top up as slots free. The debug partition did most of the collection, labeling and evaluation. |
| `sbatch: error: Unable to open file 1` | A job name containing a space (`--job-name=label_dbg_0 1`), so `sbatch` read `1` as the script. | No spaces in job names. |
| A dependent job would build the dataset from incomplete labels | `targets` waited on the old label array with `afterany`, so it would start as soon as that array ended, even while other labeling jobs were still running. | Cancel the automatic `targets` job and run `derive_targets.py` + `make_splits.py` manually once all labels exist. |
| `ls robometer \| wc -l` counted more than the number of labels | Labeling jobs also write small timing files there. | Count only labels: `ls runs/train_rollouts/robometer/*.npz \| wc -l`. |
| An eval folder showed 504/500 | A GPU on node b18-18 hung overnight; the killed processes left 4 half-written `*.json.<pid>.tmp` files. | Rerun the missing episodes, then delete the `.tmp` files. Count with `ls episodes/*.json`. |

## Merging runs from several folders

Two of us collected the same training episodes in different folders. GPU differences make two runs of the
same episode diverge, so files with the same name can describe different rollouts.

| Problem | Cause | Fix |
|---|---|---|
| `FileNotFoundError` for a decisions file in `derive_targets.py` | Copied while the other folder was still collecting: an episode record arrived without its decisions file. | Copy again after the other jobs stop: decisions and videos first, episode records last (`rsync -a --ignore-existing`). |
| `AssertionError: (27, 52)` in `derive_targets.py` | A label copied from the other folder belonged to the other run of that episode (26 vs 52 decisions). | `scripts/check_labels.py` compares each label with its episode (length, success, end) and with the other folder; delete mismatched labels (`--delete`) and relabel. 63 labels fixed. |
| One episode still mismatched after relabeling | The episode's own files were mixed: our record and decisions with the other folder's video (or vice versa). | `scripts/check_provenance.py` checks every shared episode is entirely one run; `--fix` replaces mixed episodes with the complete other copy. 2 episodes fixed. |
| Overlapping collection between folders | A regular-queue job started on pieces another teammate was also collecting. | Harmless for the data (same names, one copy kept), but wastes GPU time. Copy finished episodes in early so later jobs skip them, and stop the other folder's jobs before the final checks. |

Rule of thumb: once results come from several folders, copy everything into one folder, stop the other
folders' jobs, and run both checks before building the dataset.

## Git

| Problem | Cause | Fix |
|---|---|---|
| `git pull` in an old local copy would conflict | Teammates' files had been copied into the folder outside git, so git treated them as local changes. | Use a fresh clone (`git clone ... vla-selection-git`) for pushing; copy changed files into it with `scp`. |
| Copying a whole file from CARC would undo teammates' edits | The CARC copy of `config.yaml` was older than GitHub's (it lacked the critic section). | Edit only the needed lines in the fresh clone (`sed` by line number), check `git diff`, then commit. For code fixes, `diff` the CARC version against the clone first. |
| Stuck in a screen ending with `(END)` after `git diff` | git's pager. | Press `q`. |
| Data under `runs/` | Too large for GitHub (episodes, videos, labels, dataset, models). | Never commit `runs/`; commit code, docs and the summaries in `results/`. |
