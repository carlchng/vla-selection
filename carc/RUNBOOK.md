# CARC runbook — milestone runs (Nov 15)

Goal for today: (1) baseline reproduction, (2) headroom gate, (3) Robometer label check,
(4) start training-rollout collection so it runs overnight. Everything is resumable: if a job dies
or times out, resubmit the same command and finished episodes are skipped.

## 0. One-time setup (~30-45 min, do this first)
```bash
ssh <netid>@discovery.usc.edu
myaccount                                   # shows your Slurm account name -> use as <acct> below
mkdir -p /scratch1/$USER && cd /scratch1/$USER
# copy the repo here (scp the zip from your laptop, then unzip) so it ends up at /scratch1/$USER/vla-selection
cd vla-selection && mkdir -p logs
export HF_HOME=/scratch1/$USER/hf_cache
module purge; module load conda             # if missing: install miniforge into /project or /scratch1
bash setup_env.sh vlasel                    # creates env, initializes LIBERO, downloads all models
sed -i 's/^  chosen: null/  chosen: 10/' config.yaml    # h = 10 (see "h choice" below)
grep -n "chosen:" config.yaml               # check it now says 10
```

## 1. Smoke test on a GPU node (~10 min) — do not skip
```bash
salloc --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --account=<acct>
source carc/env.sh
python scripts/smoke_test.py                # versions + nvidia-smi + 1 episode + video
exit
```
If it fails on rendering (EGL errors): `export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` and retry.

## 2. Submit the runs (all at once; they are independent)
```bash
cd /scratch1/$USER/vla-selection
# baseline: 500 episodes, 4 GPUs x 4 processes = 16 shards
B=$(sbatch --parsable --array=0-3 --account=<acct> --job-name=baseline carc/shards.sbatch scripts/baseline.py)
# headroom gate: 5 states/task x 8 attempts = 400 episodes (attempt 0 logs K=32 candidates)
sbatch --array=0-3 --account=<acct> --job-name=headroom carc/shards.sbatch scripts/headroom.py --states-per-task 5
# Robometer check starts automatically when the baseline finishes
sbatch --account=<acct> --dependency=afterany:$B carc/robometer.sbatch --n 50
squeue -u $USER
```
After ~10 min, check speed: `ls runs/baseline_h10/episodes | wc -l` and `tail logs/baseline_*shard0.log`.
If the queue is slow or episodes are slow, cut scope (resubmitting is safe):
- baseline: add `--states-per-task 20` (200 episodes) — still a fair reproduction with CIs
- headroom: `--states-per-task 3`

## 3. Collect results (when jobs finish)
```bash
source carc/env.sh
python scripts/baseline.py --summarize-only          # per-task success + 95% CIs -> runs/baseline_h10/summary.json
python scripts/headroom.py --states-per-task 5 --summarize-only   # pass@1, pass@8, gap, GATE, criticality plot
cat logs/robometer_*.out                             # AUROC / accuracy vs simulator success, plot path
```
Copy back to your laptop for the report: `runs/*/summary.json`, `runs/headroom_summary.json`,
`runs/headroom_criticality.png`, `runs/robometer_check/progress_examples.png`, and 1-2 videos.

## 4. Optional, if GPUs are free: start training data (runs overnight)
```bash
srun --account=<acct> --partition=main --cpus-per-task=4 --mem=16G --time=00:30:00 \
     bash -c 'source carc/env.sh && python scripts/gen_train_states.py'
sbatch --array=0-7 --account=<acct> --job-name=collect --time=12:00:00 carc/shards.sbatch scripts/collect_rollouts.py
```

## h choice
The proposal's h sweep costs ~5 GPU-hours more than we have today. We fix h = 10: it means 37
decisions per episode instead of 355 at h = 1, and selection cost scales with the number of
decisions. Report it as a fixed choice; a small sweep (`scripts/h_sweep.py --states-per-task 3`)
can run later.
