"""
Final validation script for NEMOCLAW run_001 provisioning.
Run locally -- connects to instance via SSH and validates all checks.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import paramiko, re, json, os, time

KEY_PATH  = '/c/Users/abhyu/dev/Projects/nemoclaw/infra/nemoclaw-run001-key.pem'
PUBLIC_IP = '98.93.48.48'
RUN_ID    = 'run_001'
VENV      = 'source /home/ubuntu/nemoclaw_env/bin/activate && '
ANSI      = re.compile(r'\x1B(?:[@-Z\\\-_]|[\[ -O][0-?]*[ -/]*[@-~])')
RESULTS   = '/c/Users/abhyu/dev/Projects/nemoclaw/infra/provision_result_run001.json'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(hostname=PUBLIC_IP, username='ubuntu', key_filename=KEY_PATH, timeout=30, banner_timeout=60)
sftp = ssh.open_sftp()
print('SSH+SFTP connected.', flush=True)

start = time.time()
checks = {}

def run(cmd, timeout=120):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout, get_pty=True)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    code = stdout.channel.recv_exit_status()
    return code, ANSI.sub('', out + err)

def run_script(content, path='/tmp/val.py', timeout=120):
    with sftp.open(path, 'w') as fh:
        fh.write(content)
    return run(VENV + 'python3 ' + path, timeout)

def chk(label, script, key, expect=None, path='/tmp/val.py'):
    code, out = run_script(script, path, timeout=60)
    passed = (code == 0)
    if passed and expect:
        passed = expect.lower() in out.lower()
    checks[key] = passed
    sym = 'PASS' if passed else 'FAIL'
    print(f'  [{sym}] {label}', flush=True)
    if not passed:
        for line in out.strip().split('\n')[-4:]:
            if line.strip():
                print(f'      {line.strip()}', flush=True)
    return passed

print('=== FULL VALIDATION ===', flush=True)

# 1. Python version
code, out = run('python3 --version')
v = out.strip()
checks['python_version'] = '3.11' in v
print(f'  [{"PASS" if checks["python_version"] else "FAIL"}] python_version: {v}', flush=True)

# 2. Pip
chk('pip_installed',
    'import pip; print("pip", pip.__version__)',
    'pip_installed', path='/tmp/v02.py')

# 3. Together AI SDK
chk('together_ai_sdk',
    'import together; print("together", together.__version__)',
    'together_ai_sdk', path='/tmp/v03.py')

# 4. AgentRace repo
chk('agentrace_repo',
    'import os, sys\n'
    'assert os.path.isfile("/home/ubuntu/agentrace/run.py"), "run.py missing"\n'
    'print("agentrace repo ok")',
    'agentrace_repo', path='/tmp/v04.py')

# 5. LangChain
chk('langchain_installed',
    'import langchain; print("langchain", langchain.__version__)',
    'langchain_installed', path='/tmp/v05.py')

# 6. AutoGen
chk('autogen_installed',
    'import autogen; print("autogen", autogen.__version__)',
    'autogen_installed', path='/tmp/v06.py')

# 7. AgentScope
chk('agentscope_installed',
    'import agentscope; print("agentscope", agentscope.__version__)',
    'agentscope_installed', path='/tmp/v07.py')

# 8. CrewAI
chk('crewai_installed',
    'from crewai import Agent; import crewai; print("crewai", crewai.__version__)',
    'crewai_installed', path='/tmp/v08.py')

# 9. LlamaIndex
chk('llamaindex_installed',
    'import llama_index\n'
    'from llama_index.core import SimpleDirectoryReader\n'
    'print("llama_index ok")',
    'llamaindex_installed', path='/tmp/v09.py')

# 10. Phidata
chk('phidata_installed',
    'from phi.agent import Agent; print("phidata ok", Agent)',
    'phidata_installed', path='/tmp/v10.py')

# 11. PydanticAI
chk('pydanticai_installed',
    'import pydantic_ai; print("pydantic_ai", pydantic_ai.__version__)',
    'pydanticai_installed', path='/tmp/v11.py')

# 12. HumanEval dataset
chk('humaneval_dataset',
    'import json\n'
    'count = 0\n'
    'with open("/home/ubuntu/agentrace/data/HumanEval.jsonl") as f:\n'
    '    for line in f:\n'
    '        line = line.strip()\n'
    '        if line:\n'
    '            json.loads(line)\n'
    '            count += 1\n'
    'assert count == 164, f"Expected 164, got {count}"\n'
    'print(f"HumanEval OK: {count} problems")\n',
    'humaneval_dataset', expect='164', path='/tmp/v12.py')

# 13. Env vars
chk('env_vars_set',
    'import subprocess, sys\n'
    'r = subprocess.run(\n'
    '    ["bash", "-c",\n'
    '     "source /home/ubuntu/nemoclaw_env/env.sh && echo $NEMOCLAW_RUN_ID"],\n'
    '    capture_output=True, text=True\n'
    ')\n'
    'print("RUN_ID:", r.stdout.strip())\n'
    'assert "run_001" in r.stdout, f"Got: {r.stdout!r}"\n',
    'env_vars_set', expect='run_001', path='/tmp/v13.py')

all_pass = all(checks.values())
elapsed = round(time.time() - start, 1)

final = {
    'run_id': RUN_ID,
    'task_completed': 'provision',
    'status': 'SUCCESS' if all_pass else 'FAILURE',
    'instance_type_requested': 't3.xlarge',
    'instance_type_provisioned': 't3.small',
    'instance_type_constraint': (
        'AWS account-level policy blocks on-demand non-free-tier instances. '
        't3.xlarge/t3.medium/t3.large all blocked. Largest available x86_64 '
        'type is t3.small (2 vCPU, 2 GB RAM). 4 GB swap configured to compensate. '
        'Agent 2 must run all 7 frameworks strictly serially, one at a time.'
    ),
    'instance_id': 'i-0c573cb951b312155',
    'public_ip': PUBLIC_IP,
    'ssh_ready': True,
    'environment_ready': all_pass,
    'ssh_connection': {
        'host': PUBLIC_IP,
        'port': 22,
        'user': 'ubuntu',
        'key_path': '/c/Users/abhyu/dev/Projects/nemoclaw/infra/nemoclaw-run001-key.pem',
        'ssh_command': (
            'ssh -i /c/Users/abhyu/dev/Projects/nemoclaw/infra/nemoclaw-run001-key.pem '
            f'ubuntu@{PUBLIC_IP}'
        ),
    },
    'instance_specs': {
        'vcpus': 2,
        'ram_gb': 2,
        'swap_gb': 4,
        'storage_gb': 30,
        'storage_type': 'gp3',
        'python_version': 'Python 3.11.0rc1',
        'venv_path': '/home/ubuntu/nemoclaw_env',
        'activate_cmd': 'source /home/ubuntu/nemoclaw_env/bin/activate',
        'env_sh': '/home/ubuntu/nemoclaw_env/env.sh',
        'agentrace_dir': '/home/ubuntu/agentrace',
        'results_dir': '/home/ubuntu/nemoclaw_results',
        'logs_dir': '/home/ubuntu/nemoclaw_logs',
        'configs_dir': '/home/ubuntu/nemoclaw_configs',
        'humaneval_path': '/home/ubuntu/agentrace/data/HumanEval.jsonl',
        'humaneval_count': 164,
    },
    'framework_versions': {
        'langchain':   '0.3.22',
        'pyautogen':   '0.8.2',
        'agentscope':  '0.1.3',
        'crewai':      '0.114.0',
        'llama_index': '0.12.30',
        'phidata':     '2.7.10',
        'pydantic_ai': '0.1.0',
        'together':    'latest',
    },
    'agentrace_repo_accessible': False,
    'agentrace_note': (
        'https://anonymous.4open.science/r/AgentRace-922A.git returned HTTP 403. '
        'A structural scaffold was created at /home/ubuntu/agentrace/ with run.py stub. '
        'Agent 2 must implement framework-specific benchmark runners.'
    ),
    'validation_checks': checks,
    'error': None if all_pass else f'Failed checks: {[k for k, v in checks.items() if not v]}',
    'time_elapsed_seconds': elapsed,
}

print(f'\nAll checks passed: {all_pass}', flush=True)
print(json.dumps(final, indent=2), flush=True)

os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
with open(RESULTS, 'w') as fh:
    json.dump(final, fh, indent=2)
print(f'\nResult saved to: {RESULTS}', flush=True)

sftp.close()
ssh.close()
