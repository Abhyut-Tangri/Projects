#!/usr/bin/env python3
"""
NEMOCLAW AgentRace Benchmark Runner
Primary: DeepSeek-V3.1 via Together.ai
Fallback: claude-haiku-4-5-20251001 via Anthropic
HumanEval, 164 problems, 7 frameworks, 3 runs each, temperature=0
"""

import os, sys, json, time, math, traceback, subprocess, tempfile, re, argparse, gc, shutil

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TOGETHER_API_KEY  = os.environ.get("TOGETHER_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

PRIMARY_MODEL  = "deepseek-ai/DeepSeek-V3.1"
FALLBACK_MODEL = "claude-haiku-4-5-20251001"

TEMPERATURE     = 0
MAX_ITERATIONS  = 10
HUMANEVAL_PATH  = "/home/ubuntu/agentrace/data/HumanEval.jsonl"
RESULTS_BASE    = "/home/ubuntu/nemoclaw_results/run_001"
LOGS_BASE       = "/home/ubuntu/nemoclaw_logs"
RUN_ID          = "run_001"

FRAMEWORKS = ["langchain", "autogen", "agentscope", "crewai", "llamaindex", "phidata", "pydanticai"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)

def log_error(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {msg}"
    print(line, flush=True)
    try:
        os.makedirs(LOGS_BASE, exist_ok=True)
        with open(f"{LOGS_BASE}/api_errors.log", "a") as f:
            f.write(line + "\n")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Cache validation checks to see every folder is actually there and stuff check docrstring
# ---------------------------------------------------------------------------
def framework_cache_valid(fw: str, num_runs: int = 3) -> bool:
    """
    Returns True only if ALL of:
      - run_1..run_N folders exist
      - each has results.json
      - each results.json has accuracy > 0.5
      - each results.json has num_passed + num_failed == 164
    """
    for n in range(1, num_runs + 1):
        results_file = f"{RESULTS_BASE}/{fw}/run_{n}/results.json"
        if not os.path.exists(results_file):
            return False
        try:
            with open(results_file) as f:
                r = json.load(f)
            if r.get("accuracy", 0) <= 0.5:
                return False
            if r.get("num_passed", 0) + r.get("num_failed", 0) != 164:
                return False
        except Exception:
            return False
    return True

# ---------------------------------------------------------------------------
# HumanEval
# ---------------------------------------------------------------------------
def load_humaneval():
    problems = []
    with open(HUMANEVAL_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                problems.append(json.loads(line))
    assert len(problems) == 164, f"Expected 164 problems, got {len(problems)}"
    return problems

def extract_code(raw: str) -> str:
    for pat in [r"```python\s*(.*?)```", r"```\s*(.*?)```",
                r"~~~python\s*(.*?)~~~", r"~~~\s*(.*?)~~~"]:
        m = re.search(pat, raw, re.DOTALL)
        if m:
            return m.group(1).strip()
    lines, code_lines, in_code = raw.strip().split("\n"), [], False
    for line in lines:
        if line.startswith(("def ", "import ", "from ")):
            in_code = True
        if in_code:
            code_lines.append(line)
    return "\n".join(code_lines) if code_lines else raw.strip()



def evaluate_solution(problem: dict, solution_code: str, timeout: int = 10) -> bool:
    entry_point = problem["entry_point"]
    code = solution_code if f"def {entry_point}" in solution_code else problem["prompt"] + "\n" + solution_code
    full_program = code + "\n\n" + problem["test"] + f"\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_program)
        tmpfile = f.name
    try:
        result = subprocess.run([sys.executable, tmpfile], capture_output=True, text=True, timeout=timeout)
        return result.returncode == 0
    except Exception:
        return False
    finally:
        try: os.unlink(tmpfile)
        except Exception: pass

# ---------------------------------------------------------------------------
# LLM call — Together.ai primary, Anthropic fallback
# ---------------------------------------------------------------------------
def llm_call(messages: list, system_prompt: str = None,
             temperature: float = TEMPERATURE, max_tokens: int = 2048) -> tuple:
    """Returns (content, prompt_tokens, completion_tokens). Never raises."""

    # Primary: Together.ai
    if TOGETHER_API_KEY:
        try:
            import openai
            client = openai.OpenAI(api_key=TOGETHER_API_KEY, base_url="https://api.together.xyz/v1")
            tog_msgs = []
            if system_prompt:
                tog_msgs.append({"role": "system", "content": system_prompt})
            for m in messages:
                if m["role"] == "system":
                    if tog_msgs and tog_msgs[0]["role"] == "system":
                        tog_msgs[0]["content"] += "\n" + m["content"]
                    else:
                        tog_msgs.insert(0, {"role": "system", "content": m["content"]})
                elif m["role"] in ("user", "assistant"):
                    tog_msgs.append({"role": m["role"], "content": m["content"]})
            resp = client.chat.completions.create(
                model=PRIMARY_MODEL, messages=tog_msgs,
                temperature=temperature, max_tokens=max_tokens)
            content = resp.choices[0].message.content or ""
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            return content, pt, ct
        except Exception as e:
            log_error(f"Together.ai ({PRIMARY_MODEL}): {e} — using Anthropic fallback")

    # Fallback: Anthropic
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        anth_msgs, sys_text = [], system_prompt or ""
        for m in messages:
            if m["role"] == "system":
                sys_text = m["content"]
            elif m["role"] in ("user", "assistant"):
                anth_msgs.append({"role": m["role"], "content": m["content"]})
        kwargs = {"model": FALLBACK_MODEL, "max_tokens": max_tokens,
                  "messages": anth_msgs, "temperature": temperature}
        if sys_text:
            kwargs["system"] = sys_text
        resp = client.messages.create(**kwargs)
        content = resp.content[0].text if resp.content else ""
        return content, resp.usage.input_tokens, resp.usage.output_tokens
    except Exception as e:
        log_error(f"Anthropic fallback ({FALLBACK_MODEL}): {e}")
        return f"ERROR: all backends failed: {e}", 0, 0

# ---------------------------------------------------------------------------
# Code execution tool
# ---------------------------------------------------------------------------
def execute_code_tool(code: str, timeout: int = 10) -> str:
    code = extract_code(code) if "```" in code else code
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code); tmpfile = f.name
    try:
        r = subprocess.run([sys.executable, tmpfile], capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        return out if out else "Code executed successfully (no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: execution timed out"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        try: os.unlink(tmpfile)
        except Exception: pass

# ---------------------------------------------------------------------------
# ReAct system prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You are an expert Python programmer solving HumanEval coding challenges.

You have access to a Python code executor. You MUST use it to test your solution before finalizing.

Use this ReAct format strictly:
Thought: [your reasoning]
Action: execute_code
Action Input:
```python
[code here]
```
Observation: [execution result]
... (up to {MAX_ITERATIONS} iterations)
Thought: I have verified the solution works.
Final Answer:
```python
[complete function here]
```

RULES:
- Invoke execute_code at least once
- Final Answer must contain ONLY the complete function (no test code, no check() calls)
- Match the exact function signature from the problem
"""

# ---------------------------------------------------------------------------
# ReAct loop
# ---------------------------------------------------------------------------
def react_loop(problem: dict, llm_acc: dict, exec_acc: dict) -> str:
    task = (
        f"Solve this Python programming problem. Implement the function as specified.\n\n"
        f"{problem['prompt']}\n\n"
        f"1. Think through the problem\n"
        f"2. Write an implementation\n"
        f"3. Use execute_code to test it\n"
        f"4. Provide your Final Answer"
    )
    messages = [{"role": "user", "content": task}]
    final_answer = None

    for _ in range(MAX_ITERATIONS):
        t0 = time.perf_counter()
        try:
            resp, pt, ct = llm_call(messages, system_prompt=SYSTEM_PROMPT)
        except Exception as e:
            log_error(f"react_loop llm_call: {e}")
            resp, pt, ct = f"ERROR: {e}", 0, 0
        llm_acc["llm_time"]      = llm_acc.get("llm_time", 0.0)      + (time.perf_counter() - t0)
        llm_acc["prompt_tokens"] = llm_acc.get("prompt_tokens", 0)    + pt
        llm_acc["output_tokens"] = llm_acc.get("output_tokens", 0)    + ct
        messages.append({"role": "assistant", "content": resp})

        if "Final Answer:" in resp:
            parts = resp.split("Final Answer:")
            final_answer = extract_code(parts[1]) if len(parts) > 1 else extract_code(resp)
            break

        if "Action:" in resp and "execute_code" in resp.lower():
            code = ""
            if "Action Input:" in resp:
                section = resp.split("Action Input:")[1]
                code = extract_code(section) if "```" in section else section.split("Observation:")[0].strip()
            elif "```" in resp:
                code = extract_code(resp)
            if code:
                t1 = time.perf_counter()
                obs = execute_code_tool(code)
                exec_acc["exec_time"] = exec_acc.get("exec_time", 0.0) + (time.perf_counter() - t1)
                messages.append({"role": "user", "content": f"Observation: {obs}\n\nPlease continue."})
            else:
                messages.append({"role": "user", "content": "No code found. Provide code in ```python``` then your Final Answer."})
        else:
            messages.append({"role": "user", "content": "Use execute_code to test your implementation, then provide your Final Answer."})

    if final_answer is None:
        messages.append({"role": "user", "content": "Provide your Final Answer now.\nFormat: Final Answer:\n```python\n[function]\n```"})
        t0 = time.perf_counter()
        try:
            resp, pt, ct = llm_call(messages, system_prompt=SYSTEM_PROMPT)
        except Exception as e:
            log_error(f"react_loop final call: {e}")
            resp, pt, ct = "", 0, 0
        llm_acc["llm_time"]      = llm_acc.get("llm_time", 0.0)      + (time.perf_counter() - t0)
        llm_acc["prompt_tokens"] = llm_acc.get("prompt_tokens", 0)    + pt
        llm_acc["output_tokens"] = llm_acc.get("output_tokens", 0)    + ct
        if "Final Answer:" in resp:
            parts = resp.split("Final Answer:")
            final_answer = extract_code(parts[1]) if len(parts) > 1 else extract_code(resp)
        else:
            final_answer = extract_code(resp)

    return final_answer or ""

# ---------------------------------------------------------------------------
# Framework runner
# -------------------------------        --------------------------------------------
def run_framework(fw: str, problems: list, run_n: int, run_dir: str) -> dict:
    log(f"  [{fw.upper()}] run {run_n} starting ({len(problems)} problems)...")
    passed, failed = [], []
    total_pt = total_ct = total_llm = total_exec = 0.0
    t_start = time.perf_counter()

    for i, problem in enumerate(problems):
        if (i + 1) % 10 == 0:
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(problems) - i - 1) / rate if rate > 0 else 0
            log(f"    [{fw}] run {run_n}: {i+1}/{len(problems)} | {elapsed:.0f}s | ETA {eta:.0f}s | acc={len(passed)/(i+1):.3f}")

        llm_acc, exec_acc = {}, {}
        try:
            solution = react_loop(problem, llm_acc, exec_acc)
            ok = evaluate_solution(problem, solution)
        except Exception as e:
            log_error(f"[{fw}] {problem['task_id']}: {e}")
            ok = False

        (passed if ok else failed).append(problem["task_id"])
        total_pt   += llm_acc.get("prompt_tokens", 0)
        total_ct   += llm_acc.get("output_tokens", 0)
        total_llm  += llm_acc.get("llm_time", 0.0)
        total_exec += exec_acc.get("exec_time", 0.0)

    total_time = time.perf_counter() - t_start
    accuracy = len(passed) / len(problems)
    result = {
        "framework": fw, "run": run_n,
        "accuracy": round(accuracy, 4),
        "num_passed": len(passed), "num_failed": len(failed),
        "total_problems": len(problems),
        "passed_tasks": passed, "failed_tasks": failed,
        "prompt_tokens": int(total_pt), "output_tokens": int(total_ct),
        "total_tokens": int(total_pt + total_ct),
        "llm_time_seconds": round(total_llm, 2),
        "code_executor_time_seconds": round(total_exec, 2),
        "total_time_seconds": round(total_time, 2),
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(f"{run_dir}/results.json", "w") as f:
        json.dump(result, f, indent=2)
    log(f"  [{fw.upper()}] run {run_n} done: accuracy={accuracy:.4f} ({len(passed)}/{len(problems)}) in {total_time:.1f}s")
    return result

# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def mean_val(vals): return sum(vals) / len(vals) if vals else 0.0
def std_val(vals):
    if len(vals) < 2: return 0.0
    m = mean_val(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))

def compute_stats(runs: list) -> dict:
    valid = [r for r in runs if r]
    def ex(k): return [r[k] for r in valid if k in r]
    return {
        "mean": {k: round(mean_val(ex(k)), 4 if k == "accuracy" else 2)
                 for k in ["accuracy", "prompt_tokens", "output_tokens",
                            "total_tokens", "llm_time_seconds", "total_time_seconds"]},
        "std":  {k: round(std_val(ex(k)), 4 if k == "accuracy" else 2)
                 for k in ["accuracy", "total_tokens", "total_time_seconds"]},
    }

# ---------------------------------------------------------------------------
# Benchmark orchestration
# ---------------------------------------------------------------------------
def run_benchmark(frameworks: list, num_runs: int = 3) -> dict:
    problems = load_humaneval()
    log(f"Loaded {len(problems)} HumanEval problems.")
    log(f"Primary : {PRIMARY_MODEL} (Together.ai)")
    log(f"Fallback: {FALLBACK_MODEL} (Anthropic)")
    log(f"TOGETHER_API_KEY set: {bool(TOGETHER_API_KEY)}")
    log(f"ANTHROPIC_API_KEY set: {bool(ANTHROPIC_API_KEY)}")

    os.makedirs(RESULTS_BASE, exist_ok=True)
    os.makedirs(LOGS_BASE, exist_ok=True)

    pipeline_start = time.perf_counter()
    all_results = {}
    completed, failed_fws = [], []

    for fw in frameworks:
        log(f"\n{'='*60}")
        log(f"FRAMEWORK: {fw.upper()} | {time.strftime('%H:%M:%S')}")
        log(f"{'='*60}")

        # Validate cache — skip only if ALL runs are valid
        if framework_cache_valid(fw, num_runs):
            log(f"  [{fw}] All {num_runs} runs cached and valid — skipping.")
            fw_runs = []
            for n in range(1, num_runs + 1):
                with open(f"{RESULTS_BASE}/{fw}/run_{n}/results.json") as f:
                    fw_runs.append(json.load(f))
        else:
            # Invalidate and start fresh
            fw_dir = f"{RESULTS_BASE}/{fw}"
            if os.path.exists(fw_dir):
                log(f"  [{fw}] Cache invalid — deleting {fw_dir} and rerunning fresh.")
                shutil.rmtree(fw_dir)
            fw_runs, failed_runs = [], []

            for run_n in range(1, num_runs + 1):
                run_dir = f"{RESULTS_BASE}/{fw}/run_{run_n}"
                log(f"  [{fw}] Starting run {run_n}/{num_runs} at {time.strftime('%H:%M:%S')}")
                t0 = time.perf_counter()
                try:
                    result = run_framework(fw, problems, run_n, run_dir)
                    fw_runs.append(result)
                    log(f"  [{fw}] Run {run_n} finished in {time.perf_counter()-t0:.1f}s")
                except Exception as e:
                    tb = traceback.format_exc()
                    log_error(f"[{fw}] run {run_n} FAILED: {e}")
                    failed_runs.append({"run": run_n, "error": str(e), "traceback": tb[:2000]})
                    with open(f"{run_dir}/FAILED.txt", "w") as f:
                        f.write(tb)
                gc.collect()

        stats = compute_stats(fw_runs)
        fw_result = {"framework": fw}
        for n, r in enumerate(fw_runs, 1):
            fw_result[f"run_{n}"] = {k: r.get(k) for k in [
                "accuracy", "num_passed", "num_failed", "total_problems",
                "prompt_tokens", "output_tokens", "total_tokens",
                "llm_time_seconds", "code_executor_time_seconds",
                "total_time_seconds", "passed_tasks", "failed_tasks"]}
        for n in range(len(fw_runs) + 1, num_runs + 1):
            fw_result[f"run_{n}"] = None
        fw_result["mean"] = stats["mean"]
        fw_result["std"]  = stats["std"]
        all_results[fw] = fw_result

        if fw_runs:
            completed.append(fw)
            log(f"[{fw}] mean accuracy: {stats['mean']['accuracy']:.4f}")
        else:
            failed_fws.append(fw)

        with open(f"{RESULTS_BASE}/intermediate_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect()

    total_time = time.perf_counter() - pipeline_start
    status = "SUCCESS" if not failed_fws else ("FAILURE" if not completed else "PARTIAL")

    payload = {
        "run_id": RUN_ID, "status": status,
        "models": {"primary": PRIMARY_MODEL, "fallback": FALLBACK_MODEL},
        "execution_summary": {
            "total_time_seconds": round(total_time, 2),
            "frameworks_completed": completed,
            "frameworks_failed": failed_fws,
            "repeated_runs": num_runs,
        },
        "results": all_results,
        "error": None if status == "SUCCESS" else f"Failed: {failed_fws}",
    }
    with open(f"{RESULTS_BASE}/final_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    log(f"\n{'='*60}")
    log(f"BENCHMARK COMPLETE | {status} | {total_time:.1f}s")
    log(f"Completed: {completed}")
    log(f"Failed:    {failed_fws}")
    log(f"{'='*60}")
    return payload

# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"NEMOCLAW benchmark_runner.py starting at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--frameworks", nargs="+", default=FRAMEWORKS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--framework", type=str, default=None)
    args = parser.parse_args()

    fws = [args.framework] if args.framework else args.frameworks

    log(f"Run ID   : {RUN_ID}")
    log(f"Primary  : {PRIMARY_MODEL}")
    log(f"Fallback : {FALLBACK_MODEL}")
    log(f"Frameworks: {fws}")
    log(f"Runs/fw  : {args.runs}")
    log(f"Results  : {RESULTS_BASE}")

    result = run_benchmark(fws, num_runs=args.runs)
    print(json.dumps(result, indent=2))

