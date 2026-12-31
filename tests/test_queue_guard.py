"""Every job script either refuses a GPU queue or declares that it wants one.

DTU support raised ticket #43595 on 28 Dec 2026 about a job of this project holding a GPU node
without using it. Three jobs on 27 Dec did exactly that -- `gf2-bilinear`, `gf2-rank` and
`gf2-depmap`, all on gpuv100, all running closed-form ridge fits with no CUDA context, the last
holding a V100 for 59 minutes at about 1.1 of its 8 cores.

A guard was added that day to the four `graph_h1*.sh` scripts, which were the ones under suspicion
and were in fact the only innocent ones. Covering four scripts by hand is not a fix: the next
script written gets no guard, and nobody notices until support writes again. So the rule is
enforced over the whole directory here, and a new script with neither the guard nor the
declaration fails this test rather than a stranger's allocation.

The guard is carried inline in each script rather than sourced, deliberately. These run unattended
on a cluster from snapshot directories whose layout has already broken imports once (see the
PYTHONPATH note in the job scripts), and a guard that cannot be found is a guard that is not there.
The cost of duplication is drift, so this test also pins every copy to one canonical text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CANONICAL = ROOT / "scripts/hpc/queue_guard.sh.in"
DECLARATION = "# geneflow-queue: gpu"


def declares_a_gpu(text: str) -> bool:
    """A declaration is a LINE of its own, not the mention of one.

    The guard's own comment explains how to opt out and so contains the declaration string in
    backticks. A substring test therefore reported every guarded script as a declared GPU job --
    the same shape as the grep that once "confirmed" a flag by matching the script's own docstring.
    Anchoring to the start of a line is what makes the two distinguishable, and it is what
    `submit.sh` greps for.
    """
    return any(line.startswith(DECLARATION) for line in text.splitlines())

GPU_QUEUES = ("gpuv100", "gpua100", "gpua10", "gpua40", "gpul40s", "a100sh", "gpuh100")
CPU_QUEUES = ("milan", "hpc")


def job_scripts() -> list[Path]:
    """Every shell script that carries an LSF header, which is what makes it submittable.

    `submit.sh` mentions `#BSUB` because it writes and greps those lines, so it is excluded by
    name -- it is the submitter, not a job.
    """
    paths = sorted(
        set(ROOT.glob("scripts/*.sh"))
        | set(ROOT.glob("scripts/hpc/*.sh"))
        | set(ROOT.glob("scripts/hpc/jobs/*.sh"))
    )
    return [
        p
        for p in paths
        if "#BSUB" in p.read_text() and p.name != "submit.sh"
    ]


def test_there_are_job_scripts_to_check() -> None:
    """A collection bug would make every test below pass over an empty list."""
    assert len(job_scripts()) >= 25


@pytest.mark.parametrize("path", job_scripts(), ids=lambda p: p.name)
def test_a_job_script_guards_its_queue_or_declares_a_gpu(path: Path) -> None:
    text = path.read_text()
    guarded = CANONICAL.read_text().strip() in text
    declared = declares_a_gpu(text)
    assert guarded or declared, (
        f"{path.relative_to(ROOT)} has a #BSUB header but neither refuses a GPU queue nor "
        f"declares '{DECLARATION}'. Paste scripts/hpc/queue_guard.sh.in after its `set -e` line, "
        "or add the declaration if it really does open a CUDA context."
    )
    assert not (guarded and declared), (
        f"{path.relative_to(ROOT)} both refuses a GPU queue and declares it wants one. "
        "Whichever is wrong, the job cannot do both."
    )


@pytest.mark.parametrize("path", job_scripts(), ids=lambda p: p.name)
def test_a_declared_gpu_job_asks_for_a_gpu_queue(path: Path) -> None:
    """The declaration is not a way to opt out of the check; it has to be true.

    If a script says it needs an accelerator, its own #BSUB queue should be one -- otherwise the
    declaration is just a hole in the guard.
    """
    text = path.read_text()
    if not declares_a_gpu(text):
        pytest.skip("not a declared GPU job")
    queues = [
        line.split()[2]
        for line in text.splitlines()
        if line.startswith("#BSUB -q")
    ]
    assert queues, f"{path.relative_to(ROOT)} declares a GPU but names no queue"
    assert all(q in GPU_QUEUES for q in queues), (
        f"{path.relative_to(ROOT)} declares '{DECLARATION}' but asks for {queues}"
    )


def test_the_guards_own_comment_is_not_read_as_a_declaration() -> None:
    """Pins the bug above: the guard mentions the declaration, so it must not count as one."""
    guard = CANONICAL.read_text()
    assert DECLARATION in guard, "the guard should still say how to opt out"
    assert not declares_a_gpu(guard)


@pytest.mark.parametrize("queue", GPU_QUEUES)
def test_the_guard_refuses_every_gpu_queue_we_can_reach(queue: str, tmp_path: Path) -> None:
    """Run the guard, rather than reading it.

    `a100sh` is in the list on purpose: it does not start with `gpu`, so it is caught only by the
    `*a100*` pattern, and that pattern is exactly the kind of thing a later edit tidies away.
    """
    import subprocess

    script = tmp_path / "job.sh"
    script.write_text("set -eu\n" + CANONICAL.read_text() + '\necho "ran the job"\n')
    done = subprocess.run(
        ["bash", str(script)],
        env={"LSB_QUEUE": queue, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0, f"{queue} was allowed through"
    assert "ran the job" not in done.stdout
    assert queue in done.stdout


@pytest.mark.parametrize("queue", CPU_QUEUES + ("",))
def test_the_guard_allows_a_cpu_queue_and_an_unset_one(queue: str, tmp_path: Path) -> None:
    """An unset LSB_QUEUE is the interactive and local case and must not refuse."""
    import subprocess

    script = tmp_path / "job.sh"
    script.write_text("set -eu\n" + CANONICAL.read_text() + '\necho "ran the job"\n')
    env = {"PATH": "/usr/bin:/bin"}
    if queue:
        env["LSB_QUEUE"] = queue
    done = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ran the job" in done.stdout
