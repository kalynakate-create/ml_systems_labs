import csv
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

CONCURRENCY = [1, 10, 50, 100]
RUN_DURATION = "15s"
SPAWN_RATE = 20
HOST = "http://127.0.0.1:8001"


def wait_for_health(timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"{HOST}/health", timeout=1)
            if r.status_code == 200:
                return True
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(0.5)
    return False


def run_locust(users, csv_prefix):
    cmd = [
        sys.executable, "-m", "locust", "-f", "locustfile.py",
        "--headless", "-u", str(users), "-r", str(SPAWN_RATE),
        "-t", RUN_DURATION, "--host", HOST,
        "--csv", csv_prefix, "--only-summary",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def parse_stats(csv_prefix):
    with open(f"{csv_prefix}_stats.csv") as f:
        rows = list(csv.DictReader(f))
    agg = [r for r in rows if r["Name"] == "Aggregated"][0]
    return {
        "p50": float(agg["50%"]),
        "p95": float(agg["95%"]),
        "p99": float(agg["99%"]),
        "rps": float(agg["Requests/s"]),
        "failures": int(agg["Failure Count"]),
    }


def main():
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001", "--workers", "1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_for_health():
            raise RuntimeError("Server did not become healthy in time")
        print("Server up. Running Locust sweeps...")

        results = {}
        for users in CONCURRENCY:
            print(f"\n--- concurrency={users} ---")
            run_locust(users, f"locust_results_c{users}")
            stats = parse_stats(f"locust_results_c{users}")
            results[users] = stats
            print(f"p50={stats['p50']:.1f}ms p95={stats['p95']:.1f}ms p99={stats['p99']:.1f}ms rps={stats['rps']:.1f} failures={stats['failures']}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    with open("load_test_results.txt", "w") as f:
        for users, s in results.items():
            f.write(f"concurrency={users}\tp50_ms={s['p50']:.2f}\tp95_ms={s['p95']:.2f}\tp99_ms={s['p99']:.2f}\trps={s['rps']:.2f}\tfailures={s['failures']}\n")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = CONCURRENCY
    for pct in ["p50", "p95", "p99"]:
        ax.plot(xs, [results[u][pct] for u in xs], marker="o", label=pct)
    ax.set_xlabel("Concurrency (simultaneous Locust users)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Online /predict latency vs concurrency")
    ax.legend()
    fig.tight_layout()
    fig.savefig("load_test.png", dpi=150)
    print("\nSaved load_test.png and load_test_results.txt")


if __name__ == "__main__":
    main()
