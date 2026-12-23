import subprocess
import os
import sys

def main():
    states = ["GA", "IA", "TX"]
    sources = ["fred", "facebook"]
    
    # Get the repository root directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    real_py_path = os.path.join(current_dir, "real.py")
    
    for source in sources:
        for state in states:
            print(f"\n{'='*60}")
            print(f"Running EPIDEMIC/real.py --state {state} --source {source}")
            print(f"{'='*60}")
            
            cmd = [sys.executable, real_py_path, "--state", state, "--source", source]
            
            # Execute with CWD = root_dir so it correctly resolves data_dir="data"
            try:
                subprocess.run(cmd, cwd=root_dir, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error running configuration {state} / {source}: {e}")
                
if __name__ == "__main__":
    main()
