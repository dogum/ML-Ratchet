"""One WFI02 pilot plus the required WFI07 parity test. Run locally from experiments/blink.

Only a short list of committed files goes to the runtime. Account details, including balances,
stay in work/. The CLI has no per-job billing cap. Use conservative time and balance cutoffs,
a second timer on the VM, and explicit teardown even on failure. Never stop unrelated sessions.
"""
import argparse
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

WORK = Path("work/colab-pilot")
LEDGER = WORK/"starting_balance"
ACCRUED = WORK/"runtime_estimate"
LIMIT = 12.0  # leave three units of the 15-unit allowance for reporting lag and shutdown
MAX_SECONDS = 2700
MAX_RATE = 16
INPUTS = [
    "PREREG_run3.md", "pipeline", "tests/test_run3.py", "results/run1/f146_wfi07_meta.json",
    "results/run1/grid.json", "results/run1/candidates.json", "results/run1/vetted.json",
    "results/run2/wfi02/confirmed.json", "results/run2/wfi02/mirror_confirmed.json",
    "results/field_catalog.json", "results/prograde_catalog.json", "results/known_objects.json",
    "results/observer.json", "results/zeropoints.json",
]
REMOTE = """
from google.colab import runtime
import os, subprocess, threading, time
if not os.environ.get('TBE_RUNTIME_ADDR'):
    raise RuntimeError('Missing runtime shutdown service')
def cutoff():
    for _ in range(3):
        try:
            runtime.unassign()
            return
        except Exception:
            time.sleep(5)
timer = threading.Timer(float(os.environ['BLINK_SECONDS']), cutoff)
timer.daemon = True
timer.start()
print('Remote cutoff armed', flush=True)
"""
JOB = """
import subprocess
subprocess.run(['mkdir', '/content/blink'], check=True)
subprocess.run(['tar', '-xzf', '/content/blink.tar.gz', '-C', '/content/blink'], check=True)
with subprocess.Popen(['bash', 'pipeline/colab_wfi02.sh'], cwd='/content/blink',
                      stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True) as job:
    for line in job.stdout:
        print(line, end='', flush=True)
    if job.wait():
        raise RuntimeError('WFI02 pilot stopped with code %d' % job.returncode)
"""


def parse_usage(text):
    match = re.search(r"Current balance: ([\d.]+) compute units\s+Usage rate: ([\d.]+)/hr\s+Active assignments: (\d+)", text)
    if not match:
        raise RuntimeError("Missing Colab usage data")
    return float(match[1]), float(match[2]), int(match[3])


def usage(cli):
    out = subprocess.run([cli, "usage"], stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, check=True, timeout=20)
    return parse_usage(out.stdout)


def allowance(initial, before, current, rate, elapsed):
    """Remaining seconds, counting any earlier attempts, rounded meter and provisioning time."""
    if not 0 < rate <= MAX_RATE:
        raise RuntimeError("Unexpected Colab rate")
    used = max(initial-current, initial-before + elapsed*(rate+.01)/3600, 0)
    return min(MAX_SECONDS-elapsed, (LIMIT-used)*3600/(rate+.01))


def pilot(cli, gpu):
    if not Path("PREREG_run3.md").exists():
        raise RuntimeError("Run from experiments/blink")
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK/"wfi02.json").exists():
        raise FileExistsError("This pilot has already produced a report")
    archive = WORK/"blink.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(archive),
                    "HEAD", *INPUTS], check=True)
    before, rate, active = usage(cli)
    if active or rate or before < 15:
        raise RuntimeError("Need an idle account with at least 15 units")
    if not LEDGER.exists():
        LEDGER.write_text(str(before))
    initial = float(LEDGER.read_text())
    estimate = float(ACCRUED.read_text()) if ACCRUED.exists() else 0.
    if before > initial or max(initial-before, estimate) >= LIMIT-1:
        raise RuntimeError("Balance changed or insufficient pilot allowance")
    name = "blink-wfi02-" + uuid.uuid4().hex[:8]
    print("Starting", name, gpu, flush=True)
    start = time.monotonic()
    log = WORK/(name+".log")
    peak = 0.
    deadline = start + MAX_SECONDS

    def measure():
        nonlocal peak, deadline
        balance, rate, count = usage(cli)
        if count != 1 or rate <= 0:
            raise RuntimeError("Cannot isolate a single metered assignment")
        now = time.monotonic()
        peak = max(peak, rate)
        seconds = allowance(initial, min(before, initial-estimate), balance, peak, now-start)
        deadline = min(deadline, now + seconds)
        print("elapsed %.0fs, %.2f units/hr, balance change %.2f, %.0fs left" %
              (now-start, rate, initial-balance, deadline-now), flush=True)
        if deadline-now < 90:
            raise TimeoutError("Stopped with a shutdown margin")
        return int(deadline-now)

    def command(*args, timeout=35, code=None):
        remaining = min(timeout, deadline-time.monotonic()-20)
        if remaining < 1:
            raise TimeoutError("Pilot time limit")
        subprocess.run([cli, *args], input=code, stdin=subprocess.DEVNULL if code is None else None,
                       check=True, text=True, timeout=remaining)

    def stop_signal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_signal)
    job = None
    try:
        command("new", "-s", name, "--gpu", gpu, timeout=65)
        time.sleep(4)
        seconds = measure()
        command("exec", "-s", name, "--env", f"BLINK_SECONDS={seconds-45}", code=REMOTE)
        command("upload", "-s", name, str(archive), "content/blink.tar.gz")
        measure()
        with log.open("w") as stream:
            job = subprocess.Popen([cli, "exec", "-s", name, "--timeout", "480"],
                                   stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT, text=True)
            job.stdin.write(JOB)
            job.stdin.close()
            while True:
                try:
                    status = job.wait(timeout=min(30, max(1, deadline-time.monotonic()-60)))
                    break
                except subprocess.TimeoutExpired:
                    measure()
        measure()
        if status:
            raise RuntimeError(f"Pilot command failed. Inspect {log}")
        for path in ("work/wfi07_cuda.json", "work/wfi07_cpu.json", "results/run3/wfi02.json"):
            command("download", "-s", name, "content/blink/"+path, str(WORK/(Path(path).name+".part")))
            (WORK/(Path(path).name+".part")).replace(WORK/Path(path).name)
    finally:
        if job and job.poll() is None:
            job.terminate()
        for attempt in range(3):
            try:
                subprocess.run([cli, "stop", "-s", name], stdin=subprocess.DEVNULL, timeout=25, check=True)
                break
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                if attempt == 2:
                    print("Check session status for", name, flush=True)
                time.sleep(2)
        # Account for elapsed time on all attempts even if the balance is delayed.
        estimate += (time.monotonic()-start)*(peak+.01)/3600
        ACCRUED.write_text(str(estimate))
        print("Cumulative time-based estimate: %.3f units" % estimate, flush=True)
        balance, hourly, active = usage(cli)
        print("Final meter: %.2f units used, %.2f/hr, %d assignments" %
              (initial-balance, hourly, active), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", default="colab")
    ap.add_argument("--gpu", choices=["T4", "L4"], default="L4")
    ap.add_argument("--start", action="store_true", required=True, help="Allocate a paid Colab GPU")
    args = ap.parse_args()
    pilot(args.cli, args.gpu)
