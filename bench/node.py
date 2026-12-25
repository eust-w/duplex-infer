"""One model over several machines: started by torchrun on each of them.

    bench/run_nodes.sh my-job 2 MODEL

Uses random weights. The first machine also runs the benchmark.
"""
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rank, local, world = (int(os.environ[x]) for x in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
if local:
    sys.exit()  # the server starts a process per GPU itself
here = int(os.environ["LOCAL_WORLD_SIZE"])
name, model = sys.argv[1], "/tmp/model"
env = {k: v for k, v in os.environ.items() if not k.startswith(("TORCHELASTIC", "PET_"))}
env["PYTHONPATH"] = ROOT
subprocess.run([sys.executable, f"{ROOT}/bench/fetch.py", name, model, "random"], check=True, env=env)
server = subprocess.Popen([
    sys.executable, "-m", "duplex_infer.server", model, "--random-weights", "--tensor-parallel", str(here if "--prefill-gpu" in sys.argv else world),
    "--nodes", str(world // here), "--node-rank", str(rank // here), "--master", f"{os.environ['MASTER_ADDR']}:29611",
    *sys.argv[2:]], env=env)
if rank:
    sys.exit(server.wait())
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8100/health", timeout=2)
        break
    except OSError:
        if server.poll() is not None:
            sys.exit("the server died")
        time.sleep(1)
for mode in (["half"], ["duplex", "--native"]):
    subprocess.run([sys.executable, f"{ROOT}/bench/bench.py", *mode, "--name", f"{world // here}-nodes",
                    "--url", "http://127.0.0.1:8100", "--model-dir", model], check=True, env=env)
server.terminate()
server.wait()
