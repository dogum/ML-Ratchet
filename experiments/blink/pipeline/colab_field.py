"""Run the remaining Blink detectors in bounded Colab batches. Local CLI, no Drive mount.

Run from experiments/blink on the Mac with the Blink environment. Only committed inputs
are uploaded. Use the same work/colab-field ledger on every restart of this campaign.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_pilot
import run3_report
from reference import fingerprint
from run3 import DETECTORS, REPORTS
from run3_search import read, save

WORK = Path("work/colab-field")
LEDGER = WORK/"meter.json"
CAP = 35
LIMIT = CAP-3
MAX_RATE = 4.
MAX_SECONDS = 9*3600
BATCH = 4
READY = re.compile(r"^REPORT (wfi\d\d) ([a-f0-9]{64}) ", re.MULTILINE)
RUN = """
import os, subprocess
def run_blink(args):
    env = dict(os.environ, BLINK_BACKEND='cuda', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with subprocess.Popen(args, cwd='/content/blink', env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
        if proc.wait():
            raise RuntimeError('Blink stage failed, exit %d' % proc.returncode)
"""
SETUP = RUN + """
subprocess.run(['mkdir', '/content/blink'], check=True)
subprocess.run(['tar', '-xzf', '/content/blink.tar.gz', '-C', '/content/blink'], check=True)
run_blink(['bash', 'pipeline/colab_setup.sh'])
"""


def remaining(initial, current, accrued, rate, elapsed):
    if not 0 < rate <= MAX_RATE or current > initial:
        raise RuntimeError("Unexpected rate or balance change")
    # Charge all attempts for their full wall time at the highest rate observed, plus a margin.
    hourly = rate + .05
    used = max(initial-current, accrued + elapsed*hourly/3600)
    return min(MAX_SECONDS-elapsed, (LIMIT-used)*3600/hourly)


def pending():
    todo = []
    for det in DETECTORS:
        out = REPORTS/f"{det}.json"
        if out.is_file():
            run3_report.validate(read(out), det)
        elif det in ("wfi02", "wfi07"):
            raise RuntimeError("Restore the two checked pilot reports from Git first")
        else:
            todo.append(det)
    return todo


def bundle(detectors):
    paths = [*colab_pilot.INPUTS, *[f"results/run2/{d}/confirmed.json" for d in detectors]]
    archive = WORK/"field.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", archive, "HEAD", *paths], check=True)
    return archive


def accept(det, path, digest, gate):
    if fingerprint(path) != digest:
        raise ValueError(f"{det} download hash differs")
    report = read(path)
    run3_report.validate(report, det)
    if report["gate"] != dict(gate, backend="cuda"):
        raise ValueError("Detector did not use this session's verified CUDA comparison")
    run3_report.match_positions(report["objects"])
    if report != read(path):
        raise ValueError("JPL screen differs on local recomputation")
    out = REPORTS/f"{det}.json"
    # Publish only the already verified bytes. No overwrites of existing detector results.
    if out.exists():
        if fingerprint(out) != digest:
            raise FileExistsError(out)
    else:
        os.link(path, out)
    summary = run3_report.field(REPORTS)
    subprocess.run([sys.executable, "-I", "pages/review/build.py"], check=True)
    print("SAVED", det, len(summary["detectors"]), "of 18,", report["recovery"], flush=True)


class NoCapacity(Exception):
    pass


class Session:
    def __init__(self, cli, gpu, meter):
        self.cli, self.gpu, self.meter = cli, gpu, meter
        self.name = "blink-field-" + uuid.uuid4().hex[:8]
        self.folder = WORK/self.name
        self.folder.mkdir()
        self.log = self.folder/"runtime.log"
        self.rate = 0.
        self.start = time.monotonic()
        self.wall_start = time.time()
        self.deadline = self.start + MAX_SECONDS
        self.gate = None

    def elapsed(self):
        # On some clients the monotonic clock pauses during sleep while the VM stays billable.
        return max(time.monotonic()-self.start, time.time()-self.wall_start)

    def measure(self):
        current, rate, count = colab_pilot.usage(self.cli)
        if count != 1 or not 0 < rate <= MAX_RATE:
            raise RuntimeError("Expected one metered GPU assignment")
        now = time.monotonic()
        elapsed = self.elapsed()
        self.rate = max(self.rate, rate)
        seconds = remaining(self.meter["initial"], current, self.meter["accrued"], self.rate, elapsed)
        self.deadline = min(self.deadline, now+seconds)
        print("elapsed %.0fs, %.2f units/hr, meter %.2f, %.0fs left" %
              (elapsed, rate, self.meter["initial"]-current, self.deadline-now), flush=True)
        if self.deadline-now < 120:
            raise TimeoutError("Field budget or session time exhausted")
        return int(self.deadline-now)

    def command(self, *args, code=None, timeout=60):
        seconds = min(timeout, self.deadline-time.monotonic()-30)
        if seconds <= 0:
            raise TimeoutError("Field deadline")
        subprocess.run([self.cli, *args], input=code, stdin=subprocess.DEVNULL if code is None else None,
                       text=True, check=True, timeout=seconds)

    def download(self, remote):
        dst = self.folder/Path(remote).name
        part = dst.with_suffix(".part")
        for attempt in range(2):
            try:
                self.command("download", "-s", self.name, "content/blink/"+remote, str(part), timeout=40)
                part.replace(dst)
                return dst
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt:
                    raise
                self.measure()

    def collect(self, expected):
        for det, digest in READY.findall(self.log.read_text(errors="replace")):
            if det in expected:
                accept(det, self.download(f"results/run3/{det}.json"), digest, self.gate)
                expected.remove(det)

    def recover_finished(self, pending_reports):
        """Try the file service once for any results absent from a broken exec stream."""
        for det in sorted(pending_reports):
            self.measure()
            digest = self.folder/f"{det}.sha256"
            try:
                self.command("download", "-s", self.name, f"content/blink/results/run3/{det}.sha256",
                             str(digest), timeout=20)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                # Remote batches finish in order, so later reports cannot be ready yet.
                break
            accept(det, self.download(f"results/run3/{det}.json"), digest.read_text().strip(), self.gate)
            pending_reports.remove(det)

    def execute(self, code, batch=()):
        pending_reports = set(batch)
        self.measure()
        with self.log.open("a") as log:
            cmd = [self.cli, "exec", "-s", self.name, "--timeout", "600",
                   "--env", "BLINK_EXPECT_GPU="+self.gpu,
                   "--env", "BLINK_WORKERS="+("6" if self.gpu == "L4" else "3")]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True) as job:
                try:
                    job.stdin.write(code)
                    job.stdin.close()
                    while True:
                        try:
                            status = job.wait(timeout=40)
                            break
                        except subprocess.TimeoutExpired:
                            self.measure()
                            if pending_reports:
                                self.collect(pending_reports)
                    if pending_reports:
                        self.collect(pending_reports)
                    if pending_reports:
                        self.recover_finished(pending_reports)
                    if status or pending_reports:
                        raise RuntimeError(f"Inspect {self.log}, missing {sorted(pending_reports)}")
                finally:
                    if job.poll() is None:
                        job.terminate()
                        try:
                            job.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            job.kill()

    def run(self, todo, archive):
        print("START", self.name, self.gpu, todo, flush=True)
        self.meter["running"] = self.name
        save(LEDGER, self.meter)
        provisioned = False
        try:
            try:
                self.command("new", "-s", self.name, "--gpu", self.gpu, timeout=90)
            except subprocess.CalledProcessError as exc:
                raise NoCapacity(self.gpu) from exc
            provisioned = True
            time.sleep(5)
            seconds = self.measure()
            self.command("exec", "-s", self.name, "--env", f"BLINK_SECONDS={seconds-60}",
                         code=colab_pilot.REMOTE, timeout=40)
            self.command("upload", "-s", self.name, str(archive), "content/blink.tar.gz")
            self.execute(SETUP)
            self.gate = read(self.download("work/wfi07_cuda.json"))
            cpu = read(self.download("work/wfi07_cpu.json"))
            if (not self.gate["passed"] or not self.gate["same_candidates"] or self.gate["rms"] > .05
                    or self.gate["cpu_map_sha256"] != cpu["map_sha256"]
                    or self.gate["candidates_sha256"] != cpu["candidates_sha256"]
                    or not cpu["identical_to_archive"] or cpu["vetted"] != 9):
                raise ValueError("WFI07 comparison failed")
            print("PARITY", self.gpu, self.gate["rms"], "RMS", flush=True)
            for i in range(0, len(todo), BATCH):
                group = todo[i:i+BATCH]
                print("BATCH", group, flush=True)
                args = ["work/env/bin/python", "-I", "-u", "pipeline/colab_batch.py", *group]
                self.execute(RUN + "run_blink(" + json.dumps(args) + ")\n", group)
        finally:
            if provisioned:
                for _ in range(3):
                    try:
                        subprocess.run([self.cli, "stop", "-s", self.name], stdin=subprocess.DEVNULL,
                                       check=True, timeout=25)
                        break
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        time.sleep(3)
            balance, rate, active = colab_pilot.usage(self.cli)
            if active or rate:
                raise RuntimeError(f"Verify shutdown of {self.name} before continuing")
            elapsed = self.elapsed()
            self.meter["accrued"] = max(self.meter["initial"]-balance,
                                        self.meter["accrued"] + elapsed*((self.rate or MAX_RATE)+.05)/3600)
            self.meter["running"] = None
            save(LEDGER, self.meter)
            print("IDLE. Meter change %.2f units. Time estimate %.2f." %
                  (self.meter["initial"]-balance, self.meter["accrued"]), flush=True)


def campaign(cli):
    todo = pending()
    if not todo:
        print("All detectors validated")
        return
    archive = bundle(todo)
    before, rate, active = colab_pilot.usage(cli)
    if active or rate or before < CAP:
        raise RuntimeError("Expected an idle funded account")
    meter = read(LEDGER) if LEDGER.exists() else dict(initial=before, accrued=0., running=None)
    if meter["running"] or before > meter["initial"] or max(meter["initial"]-before, meter["accrued"]) >= LIMIT-1:
        raise RuntimeError("Check field ledger and assignments before proceeding")
    meter["accrued"] = max(meter["initial"]-before, meter["accrued"])
    for gpu in ("L4", "T4"):
        try:
            Session(cli, gpu, meter).run(todo, archive)
            return
        except NoCapacity:
            if gpu == "T4":
                raise
            print("L4 unavailable, trying T4", flush=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", default="colab")
    p.add_argument("--start", action="store_true", required=True, help="Use paid Colab for the remaining field")
    args = p.parse_args()
    if not Path("PREREG_run3.md").exists():
        p.error("Run from experiments/blink")
    WORK.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    with (WORK/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(args.cli)
