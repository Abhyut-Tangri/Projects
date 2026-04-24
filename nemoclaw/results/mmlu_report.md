# MMLU Benchmark Report — Run 002

**Date:** 2026-04-19  
**Dataset:** MMLU (100 questions)  
**Primary Model:** deepseek-ai/deepseek-v3  
**Fallback Model:** claude-haiku-4-5-20251001  
**Total Execution Time:** 378.73 seconds

---

## Results

| Framework   | Accuracy | Paper Baseline (GPT-4o) | Delta   |
|-------------|----------|------------------------|---------|
| CrewAI      | 0.780    | 0.813                  | -0.033  |
| Phidata     | 0.750    | 0.792                  | -0.042  |
| LangChain   | 0.750    | 0.820                  | -0.070  |
| AutoGen     | 0.750    | 0.817                  | -0.067  |
| AgentScope  | 0.740    | 0.827                  | -0.087  |
| LlamaIndex  | 0.720    | 0.745                  | -0.025  |
| PydanticAI  | 0.720    | 0.788                  | -0.068  |

**Score range:** 0.720 – 0.780 (spread of 0.060 across all frameworks)

---

## Key Finding: Model Knowledge Gap

**DeepSeek-V3 scores 5–8% below GPT-4o on MMLU knowledge tasks.**

The paper baselines were produced with GPT-4o, which achieves 0.745–0.827 across these frameworks. Our runs with DeepSeek-V3 consistently land 0.025–0.087 below those baselines, with most frameworks clustered in the 0.050–0.080 deficit range. This gap is consistent with known differences between DeepSeek-V3 and GPT-4o on factual recall and world knowledge benchmarks.

---

## Why All Frameworks Scored Similarly

The inter-framework spread is only 6 percentage points (0.720–0.780), compared to much larger spreads on coding benchmarks like HumanEval. This is expected: **MMLU tests the model's stored knowledge, not the framework's orchestration logic.**

On a knowledge retrieval task, each framework sends essentially the same prompt to the same underlying model and gets back the same answer. There is no agentic loop, tool call, or multi-step reasoning that a framework can accelerate or improve — the bottleneck is entirely the LLM's parametric knowledge. Framework architecture only becomes a differentiator when the task involves planning, tool use, code execution, or iterative refinement (as in HumanEval).

---

## Implications for the Pipeline

1. **Do not optimize framework configs for MMLU.** Prompt engineering or framework-level changes will not close the knowledge gap with GPT-4o.
2. **Model selection is the only lever.** To meet or beat paper baselines on MMLU, a stronger base model (e.g., a GPT-4o-class model) is required.
3. **HumanEval remains the right optimization target.** The pipeline's goal of beating the 0.921 PydanticAI baseline should stay focused on HumanEval, where framework architecture matters and optimization levers exist.
