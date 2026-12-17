import subprocess, re, sys, os, statistics
sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = ROOT + r"\target\release\ssd-llm.exe"
M = ROOT + r"\models\llama-2-7b.Q4_0.gguf"; D = ROOT + r"\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
PROMPTS = ["Explain what a mutex is.", "The capital of France is", "Once upon a time", "def fibonacci(n):"]
CFG = [("normal", []), ("K3", ["--draft-model", D, "--draft-ahead", "3"])]
def run(p, extra):
    o = subprocess.run([B, "run", M, "--prompt", p, "--max-tokens", "128", "--temperature", "0"] + extra, capture_output=True, cwd=ROOT).stdout.decode("utf-8", "replace")
    o = re.sub(r"\x1b\[[0-9;]*m", "", o)
    m = re.search(r"[Dd]ecode: (\d+) tokens in (\d+)ms", o)
    if m: return int(m.group(2))
    m = re.search(r"Generated: (\d+) tokens in ([\d.]+)s", o)
    return int(float(m.group(2)) * 1000)
res = {}
for rep in range(3):
    for p in PROMPTS:
        for name, extra in CFG:
            res.setdefault((p, name), []).append(run(p, extra))
print(f"{'prompt':26}" + "".join(f"{n:>10}" for n, _ in CFG))
for p in PROMPTS:
    print(f"{p[:26]:26}" + "".join(f"{statistics.median(res[(p, n)]):>10.0f}" for n, _ in CFG))
