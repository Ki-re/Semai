# Worker protocol (read fully before doing anything)

You are helping hill-climb llama.cpp inference speed for Qwen4-35B-A3B (a MoE model, 256 experts, ~3B
active) on an **AMD RX 6700 XT 12 GB + the host CPU + 32 GB DDR4-2133**, Windows 11.
The lab is `%USERPROFILE%\Documents\GitHub\rx6700xt-inference-lab` (local git repo, never push it).

1. **Load and follow the `inference-optimisation` skill** (installed in your skills dir; also at
   `%USERPROFILE%\.agents\skills\inference-optimisation\SKILL.md`). Read `references/levers.md`
   and `references/gotchas.md` too.
2. Read `PLAN.md` (targets, prior results, rejected experiments) and `ledger.jsonl` (`python lab.py show`).
   Never re-propose a rejected experiment without a new reason.
3. **GPU rule:** only ONE GPU job at a time on this machine. Anything that loads a model, touches the GPU, or
   measures RAM bandwidth must go through `python lab.py run <config>` (it takes a lock and waits). Never start
   `llama-server`/`llama-bench` directly. Never kill a llama process you did not start.
   - You may run short **smoke tests** (does a flag/build load and produce sane output?) yourself via lab.py,
     with a `kind: "bench"` config using `-r 1 -p 512 -n 32`, or `kind: "cmd"`.
   - The formal A/B (control, candidate, control) is run by the orchestrator. Do not run `lab.py ab`.
   - **If the lock is busy, don't wait and don't give up:** drop a job file into `queue/` named
     `07-<agent>-<name>.json` containing `{"run": "configs/smoke/<x>.json"}` or `{"argv": ["python", "-u", "gate.py", "<cfg>"]}`.
     The orchestrator's runner executes the queue in name order; results land in `ledger.jsonl` / `gates.jsonl`.
4. **Deliverable** for each experiment you propose: a config file `configs/proposed/<agent>-<short-name>.json`
   derived from the current best config (see `best-config.json`), with exactly ONE change, and a `"note"` saying
   what changed, why (evidence or source link), the expected effect, and whether it is lossless.
   Builds or downloads go under `C:\llm\builds\<agent>-<name>\` (not in the lab repo).
5. **Log** everything you do, try, and find (including failures and dead ends) in `logs/agents/<agent>.md`,
   newest at the bottom, with timestamps. Write numbers, commands, and sources.
6. Do not edit `lab.py`, `PLAN.md`, `best-config.json` or other agents' logs. Do not commit; the orchestrator
   commits. Do not close user apps, change power plans, drivers or BIOS, or install system-wide software
   without saying so in your report first.
7. Report back (worker_done) with: the proposals (file paths), smoke-test results, and anything blocking.
   If you run out of quota, say so in the log before stopping.
