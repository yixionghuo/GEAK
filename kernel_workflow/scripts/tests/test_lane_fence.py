"""A lane the e2e workflow gave up on is fenced: fence_lane.sh marks it, stops what still works in it, and
gpu_lock.sh refuses every later GPU command under it (no GPU needed)."""
import json
import os
import subprocess
import time

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FENCE = os.path.join(SCRIPTS, "fence_lane.sh")
LOCK = os.path.join(SCRIPTS, "gpu_lock.sh")


def _lane(root, name, stamp):
    d = root / f"team_{name}_{stamp}"
    (d / "kf" / "workspace").mkdir(parents=True)
    return d


def test_fence_marks_the_newest_lane_and_stops_its_processes(tmp_path):
    old = _lane(tmp_path, "kf_a", "20261129_030000")
    time.sleep(0.05)
    new = _lane(tmp_path, "kf_a", "20261129_040000")
    other = _lane(tmp_path, "kf_b", "20261129_040000")
    inside = subprocess.Popen(["sleep", "300"], cwd=new / "kf" / "workspace")
    outside = subprocess.Popen(["sleep", "300"], cwd=other)
    try:
        out = subprocess.run(["bash", FENCE, str(tmp_path), "kf_a"], capture_output=True, text=True, timeout=60)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        assert res["fenced"] and res["lane"] == str(new.resolve())
        assert (new / ".geak_abandoned").is_file()
        assert not (old / ".geak_abandoned").exists() and not (other / ".geak_abandoned").exists()
        assert inside.wait(timeout=10) is not None, "the process working in the fenced lane is stopped"
        assert str(inside.pid) in [str(p) for p in res["stopped"]]
        assert outside.poll() is None, "a process of another lane is untouched"
    finally:
        for p in (inside, outside):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_fence_with_no_lane_is_a_no_op(tmp_path):
    out = subprocess.run(["bash", FENCE, str(tmp_path), "kf_none"], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and json.loads(out.stdout.strip())["fenced"] is False


def test_gpu_lock_refuses_a_command_under_a_fenced_lane(tmp_path):
    lane = _lane(tmp_path, "kf_a", "20261129_040000")
    ws = lane / "kf" / "workspace"
    (lane / ".geak_abandoned").write_text("x\n")
    marker = tmp_path / "ran"
    by_cwd = subprocess.run(["bash", LOCK, "0", "touch", str(marker)], cwd=ws, capture_output=True, text=True,
                            timeout=60)
    assert by_cwd.returncode == 75 and "abandoned lane" in by_cwd.stderr and not marker.exists()
    by_arg = subprocess.run(["bash", LOCK, "0", "bash", "-c", f"cd {ws} && touch {marker}"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert by_arg.returncode == 75 and not marker.exists()
