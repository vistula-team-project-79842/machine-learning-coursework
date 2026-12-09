import csv
import json
import subprocess
import sys
from statistics import median


def run_one(config_path, batch_size):
    # Runs in its own process, so peak memory belongs to this run only.
    import psutil

    from train import load_config, run

    config = load_config(config_path)
    config["training"]["batch_size"] = batch_size
    config["training"]["epochs"] = 5
    config["mlflow"]["run_name"] = f"batch_{batch_size}"

    result = run(config)
    throughput = median(row["throughput"] for row in result["history"])
    peak_mib = psutil.Process().memory_info().peak_wset / 1024 ** 2

    print("RESULT " + json.dumps({
        "batch_size": batch_size,
        "throughput": throughput,
        "peak_memory_mib": peak_mib,
        "validation_accuracy": result["history"][-1]["validation_accuracy"],
        "test_accuracy": result["test_accuracy"],
    }), flush=True)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"

    if len(sys.argv) > 2:
        run_one(config_path, int(sys.argv[2]))
        sys.exit()

    rows = []
    for batch_size in [32, 64, 128, 256, 512]:
        print(f"\n=== Batch size {batch_size} ===", flush=True)
        output = subprocess.run(
            [sys.executable, __file__, config_path, str(batch_size)],
            capture_output=True, text=True, check=True,
        ).stdout
        result_line = [line for line in output.splitlines() if line.startswith("RESULT ")][-1]
        result = json.loads(result_line[len("RESULT "):])
        rows.append(result)
        print(
            f"throughput={result['throughput']:.0f} samples/s, "
            f"peak memory={result['peak_memory_mib']:.1f} MiB, "
            f"test accuracy={result['test_accuracy']:.4f}",
            flush=True,
        )

    with open("lab06/results/batch_study.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "batch_size", "throughput_samples_per_s", "peak_memory_mib",
            "validation_accuracy", "test_accuracy",
        ])
        for row in rows:
            writer.writerow([
                row["batch_size"], f"{row['throughput']:.0f}",
                f"{row['peak_memory_mib']:.1f}",
                f"{row['validation_accuracy']:.4f}", f"{row['test_accuracy']:.4f}",
            ])
    print("\nSaved: lab06/results/batch_study.csv")