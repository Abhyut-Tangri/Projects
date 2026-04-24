# NEMOCLAW — AgentRace Reproduction Pipeline

## What This Project Does
This pipeline reproduces and optimizes the AgentRace benchmark paper
(ICLR 2026 submission) on the HumanEval dataset across all 7 LLM agent
frameworks, using open source models via Together.ai.
The goal is to beat the paper's best accuracy of 92.1% (PydanticAI).

## The Three Agents
- @agent1-infra — provisions AWS EC2 infrastructure
- @agent2-orchestrator — runs the benchmark
- @agent3-analyst — analyzes results and generates next config

## Pipeline Order
ALWAYS run in this order:
agent1-infra → agent2-orchestrator → agent3-analyst → loop back to agent2-orchestrator

## API Keys Required
- ANTHROPIC_API_KEY — set in environment (OpenRouter key for now)
- TOGETHER_API_KEY — for open source model inference during benchmarks
- AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY — for EC2 provisioning

## Current Status
- Dataset: HumanEval (164 problems)
- Frameworks: LangChain, AutoGen, AgentScope, CrewAI, LlamaIndex, Phidata, PydanticAI
- Primary benchmark model: deepseek-ai/DeepSeek-Coder-V2-Instruct via Together.ai
- Target: beat paper baseline accuracy of 0.921

## Paper Baselines (HumanEval, Table 8)
- PydanticAI: 0.921 (BEST — this is what we must beat)
- Phidata: 0.902
- AutoGen: 0.884
- AgentScope: 0.884
- CrewAI: 0.872
- LlamaIndex: 0.872
- LangChain: 0.573

## Key Rules
- Never run frameworks in parallel
- Always run 3 repeated runs per framework per benchmark execution
- Agent 3 changes only ONE optimization lever at a time
- Results live in /results/, configs in /configs/, logs in /logs/