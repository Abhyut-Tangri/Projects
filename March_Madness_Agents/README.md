# 2026 March Madness AI Agent Simulator

## Setup
1. conda create -n march_madness python=3.11 -y
2. conda activate march_madness
3. pip install google-generativeai python-dotenv pandas numpy jupyter ipykernel
4. python -m ipykernel install --user --name march_madness --display-name "March Madness Agent"
5. Copy .env.template → .env and add your Gemini API key

## Run Order
01_bracket.ipynb     → Bracket data & matchup builders
02_utils.ipynb       → Gemini API connection & helpers  
03_agents.ipynb      → The three AI agents
04_orchestrator.ipynb → Full tournament simulation (RUN THIS)

