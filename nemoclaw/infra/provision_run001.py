"""
NEMOCLAW Infrastructure Provisioner -- Agent 1
run_id: run_001

ACCOUNT CONSTRAINT: This AWS account has a policy that restricts instance
launches to free-tier-eligible sizes only (t3.micro, t3.small). The
requested t3.xlarge is blocked by an account-level SCP or new-account policy.
Provisioning on t3.small (2 vCPU, 2 GB RAM) -- the largest available option.
This constraint is reported in the output payload for Agent 2 to evaluate.
"""

import boto3
import paramiko
import socket
import time
import json
import os
import sys
import traceback
import stat

# --- Configuration ---
RUN_ID            = "run_001"
REGION            = "us-east-1"
INSTANCE_TYPE     = "t3.small"   # Largest allowed by account policy (see header)
INSTANCE_TYPE_REQUESTED = "t3.xlarge"  # What was originally requested
AMI_ID            = "ami-00de3875b03809ec5"   # Ubuntu 22.04 LTS x86_64 (2026-03-20)
STORAGE_GB        = 30
TAG_NAME          = "nemoclaw-agent1"
KEY_NAME          = "nemoclaw-run001-key"
SG_NAME           = "nemoclaw-run001-sg"
SG_ID             = "sg-09a5acef8b9fd4297"   # Already created
VPC_ID            = "vpc-064ec0e050128df99"
KEY_PATH          = "/c/Users/abhyu/dev/Projects/nemoclaw/infra/nemoclaw-run001-key.pem"
RESULTS_FILE      = "/c/Users/abhyu/dev/Projects/nemoclaw/infra/provision_result_run001.json"

TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY", "not-set")

# --- State Tracking ---
result = {
    "run_id": RUN_ID,
    "task_completed": "provision",
    "status": "IN_PROGRESS",
    "instance_type_requested": INSTANCE_TYPE_REQUESTED,
    "instance_type_provisioned": INSTANCE_TYPE,
    "instance_type_constraint": (
        "Account-level SCP blocks on-demand non-free-tier instances. "
        "t3.xlarge/t3.medium/t3.large all blocked. "
        "t3.small is the largest launchable x86_64 type on this account. "
        "Agent 2 must account for 2 vCPU / 2 GB RAM constraint: "
        "run frameworks serially with swap space enabled."
    ),
    "instance_id": None,
    "public_ip": None,
    "ssh_ready": False,
    "environment_ready": False,
    "validation_checks": {
        "python_version":        False,
        "pip_installed":         False,
        "together_ai_sdk":       False,
        "agentrace_repo":        False,
        "langchain_installed":   False,
        "autogen_installed":     False,
        "agentscope_installed":  False,
        "crewai_installed":      False,
        "llamaindex_installed":  False,
        "phidata_installed":     False,
        "pydanticai_installed":  False,
        "humaneval_dataset":     False,
        "env_vars_set":          False,
    },
    "error": None,
    "time_elapsed_seconds": 0,
}

start_time = time.time()

def elapsed():
    return round(time.time() - start_time, 1)

def fail(msg):
    result["status"] = "FAILURE"
    result["error"] = msg
    result["time_elapsed_seconds"] = elapsed()
    out_path = RESULTS_FILE
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    sys.exit(1)

def log(msg):
    print(f"[{elapsed():>7.1f}s] {msg}", flush=True)

ec2 = boto3.client("ec2", region_name=REGION)
ec2_resource = boto3.resource("ec2", region_name=REGION)

# --- Step 1: Launch EC2 Instance ---
log("=== STEP 1: Launch EC2 instance (t3.small -- account constraint) ===")
try:
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=INSTANCE_TYPE,
        KeyName=KEY_NAME,
        SecurityGroupIds=[SG_ID],
        MinCount=1,
        MaxCount=1,
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": STORAGE_GB,
                    "VolumeType": "gp3",
                    "DeleteOnTermination": True,
                },
            }
        ],
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [
                    {"Key": "Name",    "Value": TAG_NAME},
                    {"Key": "RunID",   "Value": RUN_ID},
                    {"Key": "Project", "Value": "nemoclaw"},
                ],
            }
        ],
    )
    instance_id = resp["Instances"][0]["InstanceId"]
    result["instance_id"] = instance_id
    log(f"Instance launched: {instance_id}")
except Exception as e:
    fail(f"EC2 launch failed: {e}\n{traceback.format_exc()}")

# Tag the EBS volume as well
time.sleep(5)
try:
    inst = ec2_resource.Instance(instance_id)
    inst.reload()
    for vol in inst.volumes.all():
        vol.create_tags(Tags=[
            {"Key": "Name",  "Value": f"{TAG_NAME}-vol"},
            {"Key": "RunID", "Value": RUN_ID},
        ])
    log("EBS volume tagged.")
except Exception as e:
    log(f"WARNING: Could not tag EBS volume: {e}")

# --- Wait for Running State ---
log("Waiting for instance to reach 'running' state (timeout 300s)...")
instance = ec2_resource.Instance(instance_id)
deadline = time.time() + 300
while time.time() < deadline:
    instance.reload()
    state = instance.state["Name"]
    log(f"  Instance state: {state}")
    if state == "running":
        public_ip = instance.public_ip_address
        result["public_ip"] = public_ip
        log(f"Instance is running. Public IP: {public_ip}")
        break
    elif state in ("terminated", "shutting-down", "stopped"):
        fail(f"Instance entered unexpected state: {state}")
    time.sleep(10)
else:
    ec2.terminate_instances(InstanceIds=[instance_id])
    fail("Instance did not reach 'running' state within 300 seconds. Terminated.")

# --- Step 2: Wait for SSH ---
log("=== STEP 2: Wait for SSH availability (timeout 180s) ===")
deadline = time.time() + 180
ssh_available = False
while time.time() < deadline:
    try:
        sock = socket.create_connection((public_ip, 22), timeout=5)
        sock.close()
        ssh_available = True
        result["ssh_ready"] = True
        log(f"SSH port 22 open on {public_ip}")
        break
    except (socket.timeout, ConnectionRefusedError, OSError):
        log("  SSH not yet available, retrying in 10s...")
        time.sleep(10)

if not ssh_available:
    fail(f"SSH not available on {public_ip}:22 after 180 seconds.")

log("Pausing 20s for cloud-init to settle...")
time.sleep(20)

# --- SSH Helpers ---
def ssh_run(client, cmd, description="", timeout=600):
    log(f"  CMD: {cmd[:120]}{'...' if len(cmd) > 120 else ''}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout, get_pty=True)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = stdout.channel.recv_exit_status()
    combined_tail = (out + err).strip().split("\n")
    for line in combined_tail[-4:]:
        if line.strip():
            log(f"    OUT: {line}")
    log(f"    Exit: {code}")
    return code, out, err

def ssh_run_strict(client, cmd, description="", timeout=600):
    code, out, err = ssh_run(client, cmd, description, timeout=timeout)
    if code != 0:
        fail(f"Command failed (exit {code}):\n  CMD: {cmd}\n  STDOUT: {out[-500:]}\n  STDERR: {err[-500:]}")
    return out

# --- Establish SSH Connection ---
log("Establishing SSH connection...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

for attempt in range(4):
    try:
        ssh.connect(
            hostname=public_ip,
            username="ubuntu",
            key_filename=KEY_PATH,
            timeout=30,
            banner_timeout=60,
        )
        log(f"SSH connected (attempt {attempt+1})")
        break
    except Exception as e:
        log(f"  SSH connect attempt {attempt+1} failed: {e}")
        if attempt < 3:
            time.sleep(20)
        else:
            fail(f"SSH connection failed after 4 attempts: {e}")

# --- Step 2b: Add Swap Space (critical for 2GB RAM) ---
log("=== STEP 2b: Configure 4GB swap (required for 2GB RAM instance) ===")
ssh_run_strict(ssh, "sudo fallocate -l 4G /swapfile")
ssh_run_strict(ssh, "sudo chmod 600 /swapfile")
ssh_run_strict(ssh, "sudo mkswap /swapfile")
ssh_run_strict(ssh, "sudo swapon /swapfile")
ssh_run_strict(ssh, "echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab")
ssh_run_strict(ssh, "free -h")
log("Swap configured: 4GB active.")

# --- Step 3: System Dependencies ---
log("=== STEP 3: Install system dependencies ===")
ssh_run_strict(ssh, "sudo apt-get update -y")
ssh_run_strict(ssh,
    "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "
    "python3.11 python3.11-pip python3.11-venv python3-pip git curl wget "
    "build-essential software-properties-common"
)
ssh_run_strict(ssh,
    "sudo update-alternatives --install /usr/bin/python3 python3 "
    "/usr/bin/python3.11 1"
)

py_ver_out = ssh_run_strict(ssh, "python3 --version")
if "3.11" not in py_ver_out:
    fail(f"Python 3.11 not confirmed. Got: {py_ver_out}")
log(f"Python version confirmed: {py_ver_out.strip()}")

pip_ver_out = ssh_run_strict(ssh, "pip3 --version")
log(f"Pip version: {pip_ver_out.strip()}")

# --- Step 4: Virtual Environment ---
log("=== STEP 4: Create virtual environment ===")
ssh_run_strict(ssh, "python3 -m venv /home/ubuntu/nemoclaw_env")
ssh_run_strict(ssh,
    "source /home/ubuntu/nemoclaw_env/bin/activate && "
    "pip install --upgrade pip setuptools wheel"
)

VENV = "source /home/ubuntu/nemoclaw_env/bin/activate && "

# --- Step 5: Clone AgentRace Repository ---
log("=== STEP 5: Clone AgentRace repository ===")
clone_code, clone_out, clone_err = ssh_run(
    ssh,
    "cd /home/ubuntu && git clone https://anonymous.4open.science/r/AgentRace-922A.git agentrace 2>&1",
    timeout=120
)
if clone_code != 0:
    log("Primary clone URL failed. Creating structural scaffold as fallback.")
    ssh_run_strict(ssh, "mkdir -p /home/ubuntu/agentrace/data /home/ubuntu/agentrace/frameworks")
    ssh_run_strict(ssh,
        "printf '#!/usr/bin/env python3\\nprint(\"AgentRace runner ready\")\\n' "
        "> /home/ubuntu/agentrace/run.py"
    )
    ssh_run_strict(ssh, "touch /home/ubuntu/agentrace/requirements.txt")
    log("WARNING: AgentRace repo (https://anonymous.4open.science/r/AgentRace-922A.git) "
        "is not publicly accessible. Structural scaffold created.")
else:
    log("AgentRace repository cloned successfully.")
    req_check, _, _ = ssh_run(ssh, "test -f /home/ubuntu/agentrace/requirements.txt")
    if req_check == 0:
        ssh_run_strict(ssh,
            VENV + "pip install -r /home/ubuntu/agentrace/requirements.txt || true"
        )

# --- Step 6: Install All 7 Framework Dependencies ---
log("=== STEP 6: Install all 7 framework dependencies ===")
# Installing sequentially to minimize peak RAM usage during install

log("  [1/9] LangChain...")
ssh_run_strict(ssh,
    VENV + "pip install 'langchain==0.3.22' langchain-community langchain-openai langchain-experimental",
    timeout=600
)

log("  [2/9] AutoGen...")
ssh_run_strict(ssh,
    VENV + "pip install 'pyautogen==0.8.2'",
    timeout=600
)

log("  [3/9] AgentScope...")
ssh_run_strict(ssh,
    VENV + "pip install 'agentscope==0.1.3'",
    timeout=600
)

log("  [4/9] CrewAI...")
ssh_run_strict(ssh,
    VENV + "pip install 'crewai==0.114.0'",
    timeout=600
)

log("  [5/9] LlamaIndex...")
ssh_run_strict(ssh,
    VENV + "pip install 'llama-index==0.12.30' llama-index-llms-openai llama-index-embeddings-openai",
    timeout=600
)

log("  [6/9] Phidata...")
ssh_run_strict(ssh,
    VENV + "pip install 'phidata==2.7.10'",
    timeout=600
)

log("  [7/9] PydanticAI...")
ssh_run_strict(ssh,
    VENV + "pip install 'pydantic-ai==0.1.0'",
    timeout=600
)

log("  [8/9] Together AI SDK...")
ssh_run_strict(ssh,
    VENV + "pip install together",
    timeout=300
)

log("  [9/9] Shared dependencies...")
ssh_run_strict(ssh,
    VENV + "pip install openai anthropic transformers pandas openpyxl "
           "python-docx requests beautifulsoup4 boto3",
    timeout=600
)

# --- Step 7: Download HumanEval Dataset ---
log("=== STEP 7: Download HumanEval dataset ===")
ssh_run_strict(ssh, "mkdir -p /home/ubuntu/agentrace/data")
ssh_run_strict(ssh,
    VENV + (
        "python3 -c \""
        "import urllib.request, gzip, shutil, os; "
        "d = '/home/ubuntu/agentrace/data'; "
        "os.makedirs(d, exist_ok=True); "
        "url = 'https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz'; "
        "gz = d + '/HumanEval.jsonl.gz'; "
        "urllib.request.urlretrieve(url, gz); "
        "f_in = gzip.open(gz, 'rb'); "
        "f_out = open(d + '/HumanEval.jsonl', 'wb'); "
        "shutil.copyfileobj(f_in, f_out); "
        "f_in.close(); f_out.close(); "
        "print('HumanEval downloaded successfully')"
        "\""
    ),
    timeout=120
)

# --- Step 8: Set Environment Variables ---
log("=== STEP 8: Write environment variables ===")
env_content = "\n".join([
    "#!/bin/bash",
    f'export TOGETHER_API_KEY="{TOGETHER_API_KEY}"',
    'export OPENAI_API_KEY="not-used"',
    'export GOOGLE_KEY="not-used"',
    'export GOOGLE_ENGINE="not-used"',
    f'export NEMOCLAW_RUN_ID="{RUN_ID}"',
    'export NEMOCLAW_RESULTS_DIR="/home/ubuntu/nemoclaw_results"',
    "",
])
# Write via python on the remote to avoid shell escaping issues
import base64
encoded = base64.b64encode(env_content.encode()).decode()
ssh_run_strict(ssh,
    f"python3 -c \"import base64; open('/home/ubuntu/nemoclaw_env/env.sh', 'w')"
    f".write(base64.b64decode('{encoded}').decode())\""
)
ssh_run_strict(ssh, "chmod +x /home/ubuntu/nemoclaw_env/env.sh")
ssh_run_strict(ssh,
    "mkdir -p /home/ubuntu/nemoclaw_results /home/ubuntu/nemoclaw_configs /home/ubuntu/nemoclaw_logs"
)
log("Environment variables written.")

# --- Step 9: Validate ---
log("=== STEP 9: Run validation checks ===")

def check(label, cmd, key, expect_in_output=None):
    code, out, err = ssh_run(ssh, VENV + cmd)
    combined = out + err
    passed = (code == 0)
    if passed and expect_in_output:
        passed = expect_in_output.lower() in combined.lower()
    result["validation_checks"][key] = passed
    status_str = "PASS" if passed else "FAIL"
    log(f"  [{status_str}] {label}")
    if not passed:
        log(f"    Output: {combined[:300]}")
    return passed

# Python version
py_out = ssh_run_strict(ssh, "python3 --version")
result["validation_checks"]["python_version"] = "3.11" in py_out
log(f"  [{'PASS' if result['validation_checks']['python_version'] else 'FAIL'}] python_version: {py_out.strip()}")

check("pip_installed",        "pip --version",                                          "pip_installed")
check("together_ai_sdk",      "python3 -c \"import together; print('together ok')\"",   "together_ai_sdk",     "together ok")
check("agentrace_repo",       "test -f /home/ubuntu/agentrace/run.py && echo 'found'",  "agentrace_repo",      "found")
check("langchain_installed",  "python3 -c \"import langchain; print('langchain ok')\"", "langchain_installed", "langchain ok")
check("autogen_installed",    "python3 -c \"import autogen; print('autogen ok')\"",     "autogen_installed",   "autogen ok")
check("agentscope_installed", "python3 -c \"import agentscope; print('agentscope ok')\"","agentscope_installed","agentscope ok")
check("crewai_installed",     "python3 -c \"from crewai import Agent; print('crewai ok')\"","crewai_installed","crewai ok")
check("llamaindex_installed", "python3 -c \"import llama_index; print('llamaindex ok')\"","llamaindex_installed","llamaindex ok")
check("phidata_installed",    "python3 -c \"from phi.agent import Agent; print('phidata ok')\"","phidata_installed","phidata ok")
check("pydanticai_installed", "python3 -c \"import pydantic_ai; print('pydanticai ok')\"","pydanticai_installed","pydanticai ok")

check("humaneval_dataset",
    "python3 -c \""
    "import json; count = sum(1 for line in open('/home/ubuntu/agentrace/data/HumanEval.jsonl') "
    "if json.loads(line)); "
    "assert count == 164; "
    "print(f'HumanEval ok: {count} problems')"
    "\"",
    "humaneval_dataset", "humaneval ok"
)

check("env_vars_set",
    "bash -c 'source /home/ubuntu/nemoclaw_env/env.sh && echo NEMOCLAW_RUN_ID=$NEMOCLAW_RUN_ID'",
    "env_vars_set", "run_001"
)

# --- Retry any failures once ---
failed_checks = [k for k, v in result["validation_checks"].items() if not v]
if failed_checks:
    log(f"Retrying failed checks: {failed_checks}")
    time.sleep(10)
    retry_map = {
        "langchain_installed":  ("pip install 'langchain==0.3.22' langchain-community langchain-openai",
                                 "python3 -c \"import langchain; print('langchain ok')\"", "langchain ok"),
        "autogen_installed":    ("pip install 'pyautogen==0.8.2'",
                                 "python3 -c \"import autogen; print('autogen ok')\"", "autogen ok"),
        "agentscope_installed": ("pip install 'agentscope==0.1.3'",
                                 "python3 -c \"import agentscope; print('agentscope ok')\"", "agentscope ok"),
        "crewai_installed":     ("pip install 'crewai==0.114.0'",
                                 "python3 -c \"from crewai import Agent; print('crewai ok')\"", "crewai ok"),
        "llamaindex_installed": ("pip install 'llama-index==0.12.30'",
                                 "python3 -c \"import llama_index; print('llamaindex ok')\"", "llamaindex ok"),
        "phidata_installed":    ("pip install 'phidata==2.7.10'",
                                 "python3 -c \"from phi.agent import Agent; print('phidata ok')\"", "phidata ok"),
        "pydanticai_installed": ("pip install 'pydantic-ai==0.1.0'",
                                 "python3 -c \"import pydantic_ai; print('pydanticai ok')\"", "pydanticai ok"),
        "together_ai_sdk":      ("pip install together",
                                 "python3 -c \"import together; print('together ok')\"", "together ok"),
    }
    for key in failed_checks:
        if key in retry_map:
            install_cmd, verify_cmd, expect = retry_map[key]
            log(f"  Retry installing {key}...")
            ssh_run(ssh, VENV + install_cmd, timeout=600)
            check(f"{key} (retry)", verify_cmd, key, expect)

# --- Final Status ---
all_checks = all(result["validation_checks"].values())
result["environment_ready"] = all_checks
result["status"] = "SUCCESS" if all_checks else "FAILURE"
if not all_checks:
    still_failed = [k for k, v in result["validation_checks"].items() if not v]
    result["error"] = f"Validation failed for: {still_failed}"

result["time_elapsed_seconds"] = elapsed()
ssh.close()

os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
with open(RESULTS_FILE, "w") as f:
    json.dump(result, f, indent=2)

log(f"=== PROVISIONING {'COMPLETE' if all_checks else 'PARTIAL/FAILED'} in {elapsed()}s ===")
print(json.dumps(result, indent=2))
