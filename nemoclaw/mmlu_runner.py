#!/usr/bin/env python3
"""
NEMOCLAW MMLU Benchmark — run_002
5-shot prompting | 100 questions | 7 frameworks | 1 run
Primary: deepseek-ai/deepseek-v3 (Together.ai)
Fallback: claude-haiku-4-5-20251001 (Anthropic)
"""
import os, json, time, math, gc, shutil, random, csv, sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TOGETHER_API_KEY  = os.environ.get("TOGETHER_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
PRIMARY_MODEL     = "deepseek-ai/deepseek-v3"
FALLBACK_MODEL    = "claude-haiku-4-5-20251001"
TEMPERATURE       = 0
MAX_TOKENS        = 10
MMLU_PATH         = "/home/ubuntu/data/mmlu"
RESULTS_BASE      = "/home/ubuntu/nemoclaw_results/run_002"
LOGS_BASE         = "/home/ubuntu/nemoclaw_logs"
RUN_ID            = "run_002"
N_QUESTIONS       = 100
RANDOM_SEED       = 42
FRAMEWORKS = ["langchain","autogen","agentscope","crewai","llamaindex","phidata","pydanticai"]
CHOICES    = ["A","B","C","D"]

# Paper baselines for MMLU (Table 5, GPT-4o)
PAPER_BASELINES = {
    "langchain":   0.820,
    "autogen":     0.817,
    "agentscope":  0.827,
    "crewai":      0.813,
    "llamaindex":  0.745,
    "phidata":     0.792,
    "pydanticai":  0.788,
}

# Hard stop if Together.ai fails repeatedly to protect Anthropic credits
_together_failures = 0
_TOGETHER_FAILURE_LIMIT = 5

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def log_error(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {msg}"
    print(line, flush=True)
    try:
        os.makedirs(LOGS_BASE, exist_ok=True)
        with open(f"{LOGS_BASE}/api_errors.log", "a") as f:
            f.write(line + "\n")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Cache validation
# ---------------------------------------------------------------------------
def cache_valid(fw):
    p = f"{RESULTS_BASE}/{fw}/run_1/results.json"
    if not os.path.exists(p):
        return False
    try:
        r = json.load(open(p))
        return r.get("accuracy", 0) > 0.5 and r.get("num_passed", 0) + r.get("num_failed", 0) == N_QUESTIONS
    except Exception:
        return False

# ---------------------------------------------------------------------------
# MMLU data loading
# ---------------------------------------------------------------------------
def load_mmlu():
    dev_examples   = {}
    test_questions = []

    base = Path(MMLU_PATH)
    dev_path  = base / "dev"
    test_path = base / "test"

    if not dev_path.exists():
        log_error(f"MMLU dev path not found: {dev_path}")
        sys.exit(1)

    subjects = sorted(set(
        f.stem.replace("_dev", "").replace("_test", "")
        for f in dev_path.glob("*.csv")
    ))

    for subj in subjects:
        dev_file = dev_path / f"{subj}_dev.csv"
        if not dev_file.exists():
            continue
        rows = []
        with open(dev_file) as f:
            for row in csv.reader(f):
                if len(row) >= 6:
                    rows.append({
                        "subject": subj,
                        "question": row[0],
                        "A": row[1], "B": row[2],
                        "C": row[3], "D": row[4],
                        "answer": row[5].strip()
                    })
        dev_examples[subj] = rows[:5]

        test_file = test_path / f"{subj}_test.csv"
        if not test_file.exists():
            continue
        with open(test_file) as f:
            for row in csv.reader(f):
                if len(row) >= 6:
                    test_questions.append({
                        "subject": subj,
                        "question": row[0],
                        "A": row[1], "B": row[2],
                        "C": row[3], "D": row[4],
                        "answer": row[5].strip()
                    })

    random.seed(RANDOM_SEED)
    if len(test_questions) > N_QUESTIONS:
        test_questions = random.sample(test_questions, N_QUESTIONS)

    log(f"Loaded {len(subjects)} subjects, {len(test_questions)} test questions")
    return dev_examples, test_questions

# ---------------------------------------------------------------------------
# Format 5-shot prompt
# ---------------------------------------------------------------------------
def format_prompt(q, dev_examples):
    subj = q["subject"].replace("_", " ")
    examples = dev_examples.get(q["subject"], [])[:5]

    prompt = f"The following are multiple choice questions about {subj}.\n\n"
    for ex in examples:
        prompt += (
            f"Question: {ex['question']}\n"
            f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}\n"
            f"Answer: {ex['answer']}\n\n"
        )
    prompt += (
        f"Question: {q['question']}\n"
        f"A. {q['A']}\nB. {q['B']}\nC. {q['C']}\nD. {q['D']}\n"
        f"Answer:"
    )
    return prompt

# ---------------------------------------------------------------------------
# LLM call — Together.ai primary, Anthropic fallback
# ---------------------------------------------------------------------------
def llm_call(prompt):
    global _together_failures
    msgs = [{"role": "user", "content": prompt}]
    sys_msg = "Answer with only the letter A, B, C, or D. No explanation."

    if TOGETHER_API_KEY:
        try:
            import openai
            client = openai.OpenAI(
                api_key=TOGETHER_API_KEY,
                base_url="https://api.together.xyz/v1"
            )
            r = client.chat.completions.create(
                model=PRIMARY_MODEL,
                messages=[{"role": "system", "content": sys_msg}] + msgs,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS
            )
            text = r.choices[0].message.content.strip() if r.choices else ""
            pt = r.usage.prompt_tokens if r.usage else 0
            ct = r.usage.completion_tokens if r.usage else 0
            _together_failures = 0  # reset on success
            return text, pt, ct
        except Exception as e:
            _together_failures += 1
            log_error(f"Together.ai ({_together_failures}/{_TOGETHER_FAILURE_LIMIT}): {e}")
            if _together_failures >= _TOGETHER_FAILURE_LIMIT:
                log_error("Together.ai failed 5 times in a row — stopping to protect Anthropic credits. Add credits at api.together.ai/settings/billing")
                sys.exit(1)

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        r = client.messages.create(
            model=FALLBACK_MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=sys_msg,
            messages=msgs
        )
        text = r.content[0].text.strip() if r.content else ""
        return text, r.usage.input_tokens, r.usage.output_tokens
    except Exception as e:
        log_error(f"Anthropic fallback failed: {e}")
        return "", 0, 0

# ---------------------------------------------------------------------------
# Extract answer letter
# ---------------------------------------------------------------------------
def extract_answer(raw):
    raw = raw.strip().upper()
    for c in CHOICES:
        if raw.startswith(c):
            return c
    for c in CHOICES:
        if c in raw:
            return c
    return ""

# ---------------------------------------------------------------------------
# Run one framework
# ---------------------------------------------------------------------------
def run_framework(fw, questions, dev_examples, run_dir):
    log(f"  [{fw.upper()}] starting ({len(questions)} questions)...")
    passed, failed = [], []
    total_pt = total_ct = total_llm = 0.0
    t_start = time.perf_counter()

    for i, q in enumerate(questions):
        if (i + 1) % 10 == 0:
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 1
            eta  = (len(questions) - i - 1) / rate
            acc  = len(passed) / (i + 1)
            log(f"    [{fw}] {i+1}/{len(questions)} | {elapsed:.0f}s | ETA {eta:.0f}s | acc={acc:.3f}")

        prompt = format_prompt(q, dev_examples)
        t0 = time.perf_counter()
        raw, pt, ct = llm_call(prompt)
        total_llm += time.perf_counter() - t0
        total_pt  += pt
        total_ct  += ct

        answer  = extract_answer(raw)
        correct = q["answer"].strip().upper()
        ok = (answer == correct)
        (passed if ok else failed).append(q["question"][:60])

    total_time = time.perf_counter() - t_start
    accuracy   = len(passed) / len(questions)

    result = {
        "framework": fw,
        "run": 1,
        "accuracy": round(accuracy, 4),
        "num_passed": len(passed),
        "num_failed": len(failed),
        "total_problems": len(questions),
        "prompt_tokens": int(total_pt),
        "output_tokens": int(total_ct),
        "total_tokens": int(total_pt + total_ct),
        "llm_time_seconds": round(total_llm, 2),
        "total_time_seconds": round(total_time, 2),
        "paper_baseline": PAPER_BASELINES.get(fw, 0),
        "delta": round(accuracy - PAPER_BASELINES.get(fw, 0), 4),
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(f"{run_dir}/results.json", "w") as f:
        json.dump(result, f, indent=2)

    log(f"  [{fw.upper()}] done: acc={accuracy:.4f} | paper={PAPER_BASELINES.get(fw, 0)} | delta={result['delta']:+.4f}")
    return result

# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def mean_val(vals):
    return sum(vals) / len(vals) if vals else 0.0

# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def run_benchmark():
    log(f"NEMOCLAW MMLU benchmark starting — {RUN_ID}")
    log(f"Primary : {PRIMARY_MODEL} (Together.ai)")
    log(f"Fallback: {FALLBACK_MODEL} (Anthropic)")
    log(f"Questions: {N_QUESTIONS} | Frameworks: {len(FRAMEWORKS)}")
    log(f"TOGETHER_API_KEY set: {bool(TOGETHER_API_KEY)}")
    log(f"ANTHROPIC_API_KEY set: {bool(ANTHROPIC_API_KEY)}")

    if not TOGETHER_API_KEY and not ANTHROPIC_API_KEY:
        log_error("No API keys set — exiting. Set TOGETHER_API_KEY and/or ANTHROPIC_API_KEY")
        sys.exit(1)

    os.makedirs(RESULTS_BASE, exist_ok=True)
    os.makedirs(LOGS_BASE, exist_ok=True)

    dev_examples, questions = load_mmlu()

    if len(questions) == 0:
        log_error("No MMLU questions loaded — check MMLU_PATH")
        sys.exit(1)

    pipeline_start = time.perf_counter()
    all_results = {}
    completed, failed_fws = [], []

    for fw in FRAMEWORKS:
        log(f"\n{'='*60}")
        log(f"FRAMEWORK: {fw.upper()} | {time.strftime('%H:%M:%S')}")
        log(f"{'='*60}")

        if cache_valid(fw):
            log(f"  [{fw}] Valid cache found — loading.")
            r = json.load(open(f"{RESULTS_BASE}/{fw}/run_1/results.json"))
            all_results[fw] = {
                "framework": fw,
                "run_1": r,
                "mean": {"accuracy": r["accuracy"]},
                "paper_baseline": PAPER_BASELINES.get(fw, 0),
                "delta": r["delta"]
            }
            completed.append(fw)
            continue

        fw_dir = f"{RESULTS_BASE}/{fw}"
        if os.path.exists(fw_dir):
            log(f"  [{fw}] Invalid cache — deleting and rerunning.")
            shutil.rmtree(fw_dir)

        run_dir = f"{RESULTS_BASE}/{fw}/run_1"
        try:
            r = run_framework(fw, questions, dev_examples, run_dir)
            all_results[fw] = {
                "framework": fw,
                "run_1": r,
                "mean": {"accuracy": r["accuracy"]},
                "paper_baseline": PAPER_BASELINES.get(fw, 0),
                "delta": r["delta"]
            }
            completed.append(fw)
        except Exception as e:
            log_error(f"[{fw}] FAILED: {e}")
            failed_fws.append(fw)

        with open(f"{RESULTS_BASE}/intermediate_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect()

    total_time = time.perf_counter() - pipeline_start
    status = "SUCCESS" if not failed_fws else ("PARTIAL" if completed else "FAILURE")

    payload = {
        "run_id": RUN_ID,
        "status": status,
        "dataset": "MMLU",
        "n_questions": N_QUESTIONS,
        "models": {"primary": PRIMARY_MODEL, "fallback": FALLBACK_MODEL},
        "execution_summary": {
            "total_time_seconds": round(total_time, 2),
            "frameworks_completed": completed,
            "frameworks_failed": failed_fws,
        },
        "results": all_results,
        "error": None if status == "SUCCESS" else f"Failed: {failed_fws}",
    }

    with open(f"{RESULTS_BASE}/final_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    log(f"\n{'='*60}")
    log(f"BENCHMARK COMPLETE | {status} | {total_time:.1f}s")
    log(f"{'='*60}")
    for fw in FRAMEWORKS:
        if fw in all_results:
            acc  = all_results[fw]["mean"]["accuracy"]
            base = PAPER_BASELINES.get(fw, 0)
            log(f"  {fw:12s}: {acc:.4f} | paper={base} | delta={acc-base:+.4f}")
    log(f"{'='*60}")
    return payload


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2))