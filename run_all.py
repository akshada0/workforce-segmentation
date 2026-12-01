"""Run the full pipeline: data -> analysis -> report, PCA summary, dashboard."""
import subprocess, sys
for s in ["generate_data.py", "analysis.py", "build_deliverables.py"]:
    subprocess.run([sys.executable, f"src/{s}"], check=True)
