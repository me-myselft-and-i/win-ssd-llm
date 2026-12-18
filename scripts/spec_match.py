import subprocess, re, sys, os
sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = ROOT + r"\target\release\ssd-llm.exe"
T = ROOT + "\\models\\" + sys.argv[1]
D = ROOT + "\\models\\" + (sys.argv[2] if len(sys.argv) > 2 else "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
ks = (sys.argv[3] if len(sys.argv) > 3 else "3").split(",")
PROMPTS = ["Explain what a mutex is.", "The capital of France is", "Once upon a time", "def fibonacci(n):",
           "State Asimov's three laws of robotics.", "Write a haiku about the sea."]
def run(extra):
    o = subprocess.run([B, "run", T, "--prompt", p, "--max-tokens", "128", "--temperature", "0"] + extra,
                       capture_output=True, cwd=ROOT).stdout.decode("utf-8", "replace")
    o = re.sub(r"\x1b\[[0-9;]*m", "", o)
    parts = o.split("---\n")
    body = parts[1] if len(parts) > 2 else o
    body = "\n".join(l for l in body.splitlines() if not re.search(r"\b(INFO|WARN|DEBUG)\b", l) and not l.startswith("🎯"))
    a = re.search(r"Draft: (\d+)/(\d+) accepted", o)
    return body.strip(), (f"{a.group(1)}/{a.group(2)}" if a else "?")
same = 0; total = 0
for p in PROMPTS:
    base, _ = run([])
    for k in ks:
        spec, acc = run(["--draft-model", D, "--draft-ahead", k])
        total += 1
        if spec == base:
            same += 1; print(f"SAME  K{k} {p[:30]:30} accepted {acc}  ({len(base)} chars)", flush=True)
        else:
            i = next((i for i, (x, y) in enumerate(zip(spec, base)) if x != y), min(len(spec), len(base)))
            print(f"DIFF  K{k} {p[:30]:30} accepted {acc} at char {i}: normal {base[max(0,i-20):i+30]!r} spec {spec[max(0,i-20):i+30]!r}", flush=True)
print(f"{same}/{total} identical")
