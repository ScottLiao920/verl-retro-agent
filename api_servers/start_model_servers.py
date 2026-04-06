import subprocess
import time
import signal
import sys
import os
import logging
import requests

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ModelServerManager")

# Define the models and the ports they should run on
MODEL_SERVERS = {
    "root_aligned": 8008,
    "chemformer": 8002,
    "graph2edits": 8003,
    "localretro": 8004,
    "megan": 8006,
    "retroknn": 8007,
    # "mhnreact": 8009,
    'inventory': 8011 #8010 is used by swanlab
}
SCRIPT_PATH = "predict_standalone.py"
PYTHON_EXECUTABLE = sys.executable

def start_server(model_name: str, port: int) -> subprocess.Popen:
    """Starts a single model server process."""
    env = os.environ.copy()
    # Default to GPU 0 if not specified
    env["CUDA_VISIBLE_DEVICES"] = 0
    
    command = [PYTHON_EXECUTABLE, SCRIPT_PATH, model_name, "--port", str(port), "--host", "0.0.0.0"]
    logger.info(f"Starting server for '{model_name}' on port {port}...")
    process = subprocess.Popen(command, stdout=sys.stdout, stderr=sys.stderr, env=env)
    logger.info(f"  -> PID: {process.pid}")
    return process

def check_and_manage_servers(managed_processes: dict):
    """
    Checks the health of each server and restarts it if it's unresponsive.
    """
    for model_name, p_info in list(managed_processes.items()):
        if model_name == 'inventory':
            continue # inventory is not a model server, it's a special case
        port = p_info['port']
        process = p_info['process']
        health_url = f"http://localhost:{port}/health"
        
        # First, check if the process is even running
        if process.poll() is not None:
            logger.warning(f"Server '{model_name}' (PID {process.pid}) terminated unexpectedly. Restarting...")
            managed_processes[model_name]['process'] = start_server(model_name, port)
            continue
            
        # Next, check if it's responsive via its health endpoint
        try:
            response = requests.get(health_url, timeout=5) # 5-second timeout
            if response.status_code != 200:
                raise requests.exceptions.RequestException("Health check returned non-200 status")
        except requests.exceptions.RequestException as e:
            logger.error(f"Server '{model_name}' (PID {process.pid}) is unresponsive: {e}. Terminating and restarting...")
            # process.terminate()
            # try:
            #     process.wait(timeout=5) # Wait for graceful exit
            # except subprocess.TimeoutExpired:
            #     # process.kill() # Force kill if it doesn't terminate
            os.kill(process.pid, signal.SIGKILL) # kill -9 pid
            # Start a new process to replace the dead one
            # Wait for the process to actually die
            while True:
                try:
                    process.wait(timeout=10)  # Wait up to 10 seconds for process to die
                    break
                except subprocess.TimeoutExpired:
                    logger.warning(f"Process {process.pid} did not die after SIGKILL, continuing anyway...")
                    time.sleep(1)
                    os.kill(process.pid, signal.SIGKILL) # kill -9 pid
            
            managed_processes[model_name]['process'] = start_server(model_name, port)

if __name__ == "__main__":
    managed_processes = {}

    # Initial startup
    for model_name, port in MODEL_SERVERS.items():
        managed_processes[model_name] = {
            "port": port,
            "process": start_server(model_name, port)
        }
    # time.sleep(240)
    # started = {k: False for k in managed_processes.keys()}
    # while True:
    #     for model_name, p_info in list(managed_processes.items()):
    #         port = p_info['port']
    #         process = p_info['process']
    #         health_url = f"http://localhost:{port}/health"
    #         try:
    #             response = requests.get(health_url, timeout=5) # 5-second timeout
    #             if response.status_code != 200:
    #                 raise requests.exceptions.RequestException("Health check returned non-200 status")
    #             elif response.json()['status'] == 'ok':
    #                 started[model_name] = True
    #         except requests.exceptions.RequestException as e:
    #             pass
    #     if all(started.values()):
    #         break
    # logger.info("All servers started. Entering monitoring loop (Press Ctrl+C to shut down).")

    try:
        while True:
            # check_and_manage_servers(managed_processes)
            time.sleep(90) # Check health every 90 seconds
    except KeyboardInterrupt:
        logger.info("Shutdown signal received.")
    finally:
        logger.info("Shutting down all model servers...")
        for p_info in managed_processes.values():
            p_info['process'].terminate()
        logger.info("Shutdown complete.")