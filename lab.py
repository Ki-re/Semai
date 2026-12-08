#!/usr/bin/env python3
"""GPU-serialised experiment runner for llama.cpp on Windows (RX 6700 XT box).

  python lab.py run configs/A.json [configs/B.json ...]   # each run holds the machine lock
  python lab.py ab configs/CTL.json configs/CAND.json      # ctl, cand, ctl under one lock + verdict
  python lab.py aa configs/X.json [N]                      # N back-to-back runs (noise floor), default 3
  python lab.py show                                       # ledger table
  python lab.py runner                                     # detached FIFO over queue/*.json (orchestrator)

Config JSON:
  {"name": "q4-base", "kind": "server" | "bench" | "cmd",  # cmd: "args" is a full argv (builds, downloads, probes)
   "exe": "C:/llm/llama/llama-server.exe",                 # or llama-bench.exe for kind=bench
   "args": ["-m", "...gguf", "-ngl", "99", ...],            # never include --host/--port (added here)
   "reps": 6, "prefill_lengths": [4096, 16384], "long": null,   # server only; long = needle doc tokens
   "extra_body": {...},   # default: thinking off + seed 42
   "metric": "c1_decode", # ab target metric
   "env": {"GGML_VK_DISABLE_ASYNC": "1"},  # optional extra environment for the llama binary
   "note": "what changed vs the parent config"}

Server runs reuse the skill's bench.py (vendor_bench.py, skill commit fda968e) in existing-server mode.
Every result goes to ledger.jsonl with VRAM dedicated/shared peaks and the median CPU load NOT caused by
llama (flag NOISY above NOISY_CPU %). Anything that loads the CPU, RAM, disk or GPU must go through here.
"""
import csv, io, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "gpu.lock")
WAIT = os.path.join(HERE, "gpu.waiters")  # workers waiting for the lock; the orchestrator queue yields to them
def _free_port(first=8090, n=20):
    """First port nobody LISTENs on. A llama-server that hangs in the driver keeps its socket open
    (2026-12-07: ghosts on 8090 answered no health checks, so eval 61 timed out), so never assume 8090."""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
    except OSError:
        return first
    busy = {l.split()[1].rsplit(":", 1)[1] for l in out.splitlines() if "LISTENING" in l and len(l.split()) > 1}
    return next((p for p in range(first, first + n) if str(p) not in busy), first)


PORT = _free_port()
YIELD_MAX_S = 600  # the orchestrator queue yields to worker jobs for at most this long per item
MIN_GAIN = 1.02  # candidate must beat the mean of the controls by >= 2% (A/A control spread was up to ~5%)
NOISY_CPU = 12.0  # % of the whole CPU used by non-llama processes during a run
EXTRA = {"chat_template_kwargs": {"enable_thinking": False}, "seed": 42}
sys.path.insert(0, HERE)
import vendor_bench as vb  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tasklist():
    out = subprocess.run(["tasklist", "/NH", "/FO", "CSV"], capture_output=True, text=True).stdout
    return [(l.split('","')[0].strip('"'), int(l.split('","')[1])) for l in out.splitlines() if l.count('","') >= 2]


def pid_alive(pid):
    return any(p == pid for _, p in tasklist())


def kill_llama(pid):
    """Kill pid only if it is a llama-* process (never anything else)."""
    if any(p == pid and n.lower().startswith("llama-") for n, p in tasklist()):
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def zombies():
    """PIDs of llama processes stuck in the driver after exit (unkillable until reboot), listed one per line in zombies.txt."""
    try:
        return {int(x) for x in open(os.path.join(HERE, "zombies.txt")).read().split() if x.isdigit()}
    except OSError:
        return set()


def owner_file():
    return os.path.join(LOCK, "owner.json")


def set_owner(**kw):
    d = {}
    try:
        d = json.load(open(owner_file()))
    except (OSError, ValueError):
        pass
    d.update(kw)
    tmp = owner_file() + ".tmp"
    json.dump(d, open(tmp, "w"))
    os.replace(tmp, owner_file())


class Busy(Exception):
    pass


class Lock:
    """mkdir lock; stale if the owner pid is dead, and then its llama child is killed too.
    ponytail: no queue fairness, waiters poll every 15 s."""
    def __init__(self, name):
        self.name = name

    def waiters(self):
        """Live worker jobs waiting for the lock (pid files in gpu.waiters/)."""
        live = []
        for f in os.listdir(WAIT) if os.path.isdir(WAIT) else []:
            if f.isdigit() and int(f) != os.getpid() and pid_alive(int(f)):
                live.append(f)
            elif f.isdigit() and int(f) != os.getpid():
                try:
                    os.remove(os.path.join(WAIT, f))
                except OSError:
                    pass
        return live

    def __enter__(self):
        waited = False
        me = os.path.join(WAIT, str(os.getpid()))
        orch = os.environ.get("LAB_AGENT") == "orchestrator"
        if not orch:  # workers register so the orchestrator's long A/B queue yields to them
            os.makedirs(WAIT, exist_ok=True); open(me, "w").close()
        t_start = time.monotonic()
        while True:
            yielding = orch and time.monotonic() - t_start < YIELD_MAX_S
            if yielding and self.waiters():
                if not waited:
                    log("yielding to waiting worker jobs..."); waited = True
                time.sleep(10); continue
            try:
                os.mkdir(LOCK)
                break
            except FileExistsError:
                try:
                    owner = json.load(open(owner_file()))
                    if not pid_alive(owner["pid"]) and (time.sleep(30) or not pid_alive(owner["pid"])):
                        log("reclaiming stale lock", owner)
                        if owner.get("child"):
                            kill_llama(owner["child"])
                        self.release(); continue
                except (OSError, ValueError, KeyError):
                    pass
                if not waited:
                    log("machine busy, waiting for lock..."); waited = True
                time.sleep(2 if orch else 15)  # after YIELD_MAX_S the orchestrator queue gets its turn
        if not orch:
            try:
                os.remove(me)
            except OSError:
                pass
        set_owner(pid=os.getpid(), run=self.name, since=time.strftime("%H:%M:%S"), agent=os.environ.get("LAB_AGENT", "?"))
        busy = [n for n, pid in tasklist() if n.lower().startswith("llama-") and pid not in zombies()]
        if busy:  # something runs outside the lock: give it back and wait instead of failing
            self.release()
            log("llama process running outside the lock, waiting 60 s:", busy)
            time.sleep(60)
            return self.__enter__()
        return self

    def release(self):
        for f in (owner_file(),):
            try:
                os.remove(f)
            except OSError:
                pass
        try:
            os.rmdir(LOCK)
        except OSError:
            pass

    def __exit__(self, *a):
        self.release()


MON_PS = r"""
while ($true) {
  $g=(Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -EA SilentlyContinue).CounterSamples
  $d=($g|?{$_.Path -like '*dedicated*'}|Measure CookedValue -Max).Maximum; $s=($g|?{$_.Path -like '*shared*'}|Measure CookedValue -Max).Maximum
  $t=(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
  $l=(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process -Filter "Name LIKE 'llama%'" | Measure PercentProcessorTime -Sum).Sum
  $f=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
  "$d $s $t $l $f"; [Console]::Out.Flush(); Start-Sleep 3 }
"""


class Monitor(threading.Thread):
    """One long-lived PowerShell sampling VRAM peaks and non-llama CPU load (%)."""
    def __init__(self):
        super().__init__(daemon=True)
        self.ded = self.sh = 0.0
        self.other = []
        self.free = 99.0
        self.p = subprocess.Popen(["powershell", "-NoProfile", "-Command", MON_PS], stdout=subprocess.PIPE, text=True)

    def run(self):
        ncpu = os.cpu_count() or 12
        for line in self.p.stdout:
            try:
                d, s, t, l, f = (float(x) for x in (line.replace(",", ".").split() + ["0"] * 5)[:5])
            except ValueError:
                continue
            self.ded, self.sh = max(self.ded, d / 2**30), max(self.sh, s / 2**30)
            self.other.append(max(0.0, t - l / ncpu))
            if f:
                self.free = min(self.free, f / 2**20)  # KB -> GB

    def stop(self):
        self.p.kill()

    def other_cpu(self):
        return round(statistics.median(self.other), 1) if self.other else None


def ledger(res):
    with open(os.path.join(HERE, "ledger.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1), flush=True)


def envof(cfg):
    """Config "env": {"GGML_VK_...": "1"} is added to the process environment of the llama binary."""
    return {**os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()}}


def health_ok():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def run_server(cfg):
    name = cfg["name"]
    logpath = os.path.join(HERE, "runs", name + ".log")
    logf = open(logpath, "w")
    args = [cfg["exe"], *cfg["args"], "--host", "127.0.0.1", "--port", str(PORT)]
    t0 = time.monotonic()
    p = subprocess.Popen(args, env=envof(cfg), stdout=logf, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    set_owner(child=p.pid)
    timed_out = threading.Event()

    def watchdog():
        timed_out.set()
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    wd = threading.Timer(cfg.get("max_run_s", 1200), watchdog); wd.daemon = True; wd.start()
    bcfg = {"name": name, "base_url": f"http://127.0.0.1:{PORT}", "model": "default", "concurrency": 1,
            "prefill_lengths": cfg.get("prefill_lengths", [4096, 16384]), "extra_body": cfg.get("extra_body", EXTRA),
            "temperature": cfg.get("temperature", 0.6)}
    try:
        while not health_ok():  # /health is 200 only once the model is loaded
            if p.poll() is not None or time.monotonic() - t0 > cfg.get("health_timeout_s", 900):
                return {"name": name, "ok": False, "error": "server did not become healthy (see runs/%s.log)" % name}
            time.sleep(1)
        startup = round(time.monotonic() - t0, 1)
        log("healthy after", startup, "s")
        tmp = os.path.join(HERE, "runs", name + ".bench.json")
        json.dump(bcfg, open(tmp, "w"))
        cwd = os.getcwd(); os.chdir(os.path.join(HERE, "runs"))  # vendor bench appends to runs/ledger.jsonl
        panel = vb.PROMPTS[:]
        if cfg.get("prompts_file"):  # optional workload-specific panel, e.g. code edits for n-gram drafting
            vb.PROMPTS[:] = json.load(open(os.path.join(HERE, cfg["prompts_file"]), encoding="utf-8"))
        try:
            res = vb.run(tmp, long_ctx=cfg.get("long"), skip_cn=True, reps=cfg.get("reps", 6))
        finally:
            vb.PROMPTS[:] = panel
            os.chdir(cwd)
        res["startup_s"] = startup
        if timed_out.is_set():
            res.update(ok=False, error="TIMEOUT: run exceeded max_run_s, server killed")
            res["flags"] = sorted(set(res.get("flags", []) + ["TIMEOUT"]))
        return res
    finally:
        wd.cancel()
        # bench is synchronous, so no request is in flight here
        if p.poll() is None:
            try:
                p.send_signal(signal.CTRL_BREAK_EVENT)
                p.wait(60)
            except Exception:
                pass
        if p.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            try:
                p.kill(); p.wait(60)
            except Exception:
                log("WARNING: server pid", p.pid, "did not exit after kill; listing it in zombies.txt")
                with open(os.path.join(HERE, "zombies.txt"), "a") as zf:
                    zf.write(f"{p.pid}\n")
        logf.close()


def run_bench(cfg):
    out = subprocess.run([cfg["exe"], *cfg["args"], "-o", "csv"], env=envof(cfg), capture_output=True, text=True, timeout=cfg.get("timeout_s", 7200))
    open(os.path.join(HERE, "runs", cfg["name"] + ".log"), "w").write(out.stdout + "\n" + out.stderr)
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    res = {"name": cfg["name"], "ok": bool(rows), "bench": []}
    for r in rows:
        kind = f"pp{r['n_prompt']}" if int(r["n_prompt"]) else f"tg{r['n_gen']}"
        res["bench"].append({"test": kind, "tps": round(float(r["avg_ts"]), 2), "sd": round(float(r["stddev_ts"]), 2),
                             **{k: r[k] for k in ("n_cpu_moe", "n_ubatch", "type_k", "n_threads") if k in r}})
    return res


def run_cmd(cfg):
    out = subprocess.run(cfg["args"], capture_output=True, text=True, timeout=cfg.get("timeout_s", 3600))
    open(os.path.join(HERE, "runs", cfg["name"] + ".log"), "w").write(out.stdout + "\n" + out.stderr)
    return {"name": cfg["name"], "ok": out.returncode == 0, "tail": out.stdout.strip()[-400:]}


def run_one(path):
    """Run one config. Caller holds the lock."""
    cfg = json.load(open(path))
    log("RUN", cfg["name"], "-", cfg.get("note", ""))
    mon = Monitor(); mon.start()
    t = time.time()
    try:
        kind = cfg.get("kind", "server")
        res = run_server(cfg) if kind == "server" else run_bench(cfg) if kind == "bench" else run_cmd(cfg)
    except Exception as e:
        res = {"name": cfg["name"], "ok": False, "error": repr(e)}
    mon.stop()
    mtp = None
    try:
        mtp = [l.strip()[-80:] for l in open(os.path.join(HERE, "runs", cfg["name"] + ".log"), errors="replace") if "draft acceptance" in l]
    except OSError:
        pass
    res.update(config=os.path.relpath(path, HERE).replace("\\", "/"), time=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)),
               wall_s=round(time.time() - t), vram_ded_gb=round(mon.ded, 2), vram_shared_gb=round(mon.sh, 2),
               other_cpu_pct=mon.other_cpu(), ram_free_min_gb=round(mon.free, 1), agent=os.environ.get("LAB_AGENT", "?"))
    if mtp:
        res["mtp_last"] = mtp[-1]
    if res["ram_free_min_gb"] < 1.0:
        res["flags"] = sorted(set(res.get("flags", []) + ["LOW_RAM"]))
    if (res["other_cpu_pct"] or 0) > NOISY_CPU:
        res["flags"] = sorted(set(res.get("flags", []) + ["NOISY"]))
    ledger(res)
    time.sleep(5)  # let VRAM free before the next run
    return res


def get(res, metric):
    if metric in res:
        return res[metric]
    for b in res.get("bench", []):  # e.g. metric "tg128" or "pp2048" (first matching row)
        if b["test"] == metric:
            return b["tps"]
    return None


def ab(ctl, cand):
    cfg = json.load(open(cand))
    metric = cfg.get("metric", "c1_decode")
    with Lock(f"ab:{cfg['name']}"):
        r = [run_one(ctl), run_one(cand), run_one(ctl)]
    c0, x, c1 = (get(v, metric) for v in r)
    secondary = [k for k in ("prefill_4096", "prefill_16384", "c1_decode", "tg128", "pp2048") if k != metric]
    regress = [k for k in secondary if all(get(v, k) for v in r) and get(r[1], k) < 0.97 * min(get(r[0], k), get(r[2], k))]
    flags = sorted({f for v in r for f in v.get("flags", [])})
    if None in (c0, x, c1) or not all(v.get("ok") for v in r):
        verdict = "ERROR"
    elif x > max(c0, c1) and not regress and x >= MIN_GAIN * (c0 + c1) / 2:
        verdict = "ACCEPT"
    elif x > max(c0, c1) and not regress:
        verdict = "NOISE"  # beat both controls but by less than MIN_GAIN: not adoptable, may be re-tested
    else:
        verdict = "REJECT"
    if verdict == "ACCEPT" and (flags or x > 1.15 * max(c0, c1)):
        verdict = "ACCEPT?-REPEAT"  # noisy or surprisingly large: repeat before adopting
    line = {"ab": cfg["name"], "ctl": ctl, "metric": metric, "ctl_a": c0, "cand": x, "ctl_b": c1,
            "delta_pct": round(100 * (x / ((c0 + c1) / 2) - 1), 1) if None not in (c0, x, c1) else None,
            "regress": regress, "flags": flags, "verdict": verdict, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(HERE, "verdicts.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
    print("VERDICT " + json.dumps(line), flush=True)


def runner():
    """Process queue/*.json in name order forever: {"ctl": path, "cand": path} -> ab, {"run": path} -> run, {"aa": path, "n": 3},
    {"argv": [...]} -> plain command that takes the lock itself (gate.py).
    Finished items move to queue/done/. Start detached so no shell timeout can kill it."""
    q = os.path.join(HERE, "queue"); done = os.path.join(q, "done"); os.makedirs(done, exist_ok=True)
    os.environ["LAB_AGENT"] = "orchestrator"
    while True:
        items = sorted(f for f in os.listdir(q) if f.endswith(".json"))
        if not items:
            time.sleep(30); continue
        f = items[0]; path = os.path.join(q, f)
        try:
            job = json.load(open(path))
            log("QUEUE", f, job)
            if "cand" in job:
                ab(job["ctl"], job["cand"])
            elif "argv" in job:  # a command that takes the lock itself (e.g. gate.py)
                subprocess.run(job["argv"], cwd=HERE, env={**os.environ, "LAB_AGENT": "orchestrator-q"})
            elif "aa" in job:
                with Lock("aa:" + job["aa"]):
                    for _ in range(job.get("n", 3)):
                        run_one(job["aa"])
            else:
                with Lock(job["run"]):
                    run_one(job["run"])
        except Busy as e:
            log("BUSY, retrying in 60 s:", e); time.sleep(60); continue
        except Exception as e:
            log("QUEUE ERROR", f, repr(e))
        try: os.replace(path, os.path.join(done, time.strftime("%m%d-%H%M%S-") + f))
        except FileNotFoundError: pass  # item moved away by hand while it ran


def show():
    keys = ["c1_decode", "prefill_4096", "prefill_16384", "startup_s", "vram_ded_gb", "vram_shared_gb", "other_cpu_pct"]
    print("time".ljust(12) + "name".ljust(30) + "".join(k[:11].rjust(12) for k in keys) + "  bench/flags")
    for l in open(os.path.join(HERE, "ledger.jsonl")):
        d = json.loads(l)
        extra = " ".join(f"{b['test']}={b['tps']}" for b in d.get("bench", [])) + " " + ",".join(d.get("flags", [])) + " " + d.get("error", "")
        print(d.get("time", "")[5:16].ljust(12) + d["name"][:29].ljust(30) + "".join(str(d.get(k, "-"))[:11].rjust(12) for k in keys) + "  " + extra.strip())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["show"]:
        show()
    elif a[:1] == ["run"] and len(a) > 1:
        for p in a[1:]:
            with Lock(p):
                run_one(p)
    elif a[:1] == ["runner"]:
        runner()
    elif a[:1] == ["ab"] and len(a) == 3:
        ab(a[1], a[2])
    elif a[:1] == ["aa"] and len(a) in (2, 3):
        with Lock("aa:" + a[1]):
            for _ in range(int(a[2]) if len(a) == 3 else 3):
                run_one(a[1])
    else:
        sys.exit(__doc__)
