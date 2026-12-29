"""One model over several machines: started by torchrun on each of them.

    bench/run_nodes.sh my-job 2 MODEL [more options of the server]

Uses random weights, unless MODEL is a directory (see VOLUME in run_nodes.sh). The first machine also runs the benchmark.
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
name, real = sys.argv[1], os.path.isdir(sys.argv[1])
model = name if real else "/tmp/model"
env = {k: v for k, v in os.environ.items() if not k.startswith(("TORCHELASTIC", "PET_"))}
env["PYTHONPATH"] = ROOT
env["NCCL_DEBUG"] = "WARN"  # more would push the results out of the log
env.pop("NCCL_DEBUG_SUBSYS", None)
if not real:
    subprocess.run([sys.executable, f"{ROOT}/bench/fetch.py", name, model, "random"], check=True, env=env)
start = time.time()
server = subprocess.Popen([
    sys.executable, "-m", "duplex_infer.server", model, *([] if real else ["--random-weights"]), "--tensor-parallel", str(here if "--prefill-gpu" in sys.argv else world),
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
print(f"RESULT ready after {time.time() - start:.0f} s", flush=True)
for mode in (*([["sample"]] if real else []), ["half"], ["duplex", "--native"]):
    subprocess.run([sys.executable, f"{ROOT}/bench/bench.py", *mode, "--name", f"{world // here}-nodes",
                    "--url", "http://127.0.0.1:8100", "--model-dir", model], check=True, env=env)
server.terminate()
server.wait()
