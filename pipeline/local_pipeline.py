import subprocess
import sys


def run_step(description, command):
    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)

    result = subprocess.run(
        [sys.executable] + command,
        check=False
    )

    if result.returncode != 0:
        print(f"\n❌ Step failed: {description}")
        sys.exit(result.returncode)

    print(f"\n✅ Step completed: {description}")


if __name__ == "__main__":

    run_step(
        "STEP 1 — Validate Dataset",
        ["src/components/validate_dataset.py"]
    )

    run_step(
        "STEP 2 — Clean Dataset",
        ["src/components/clean_dataset.py"]
    )

    run_step(
        "STEP 3 — Split Dataset",
        ["src/components/split_dataset.py"]
    )

    run_step(
        "STEP 4 — Validate TensorFlow Images",
        ["src/components/validate_tensorflow_images.py"]
    )

    run_step(
        "STEP 5 — Train Model",
        ["src/training/train_baseline.py"]
    )

    run_step(
        "STEP 6 — Evaluate Model",
        ["src/components/evaluate_model.py"]
    )

    print("\n" + "=" * 60)
    print("🎉 LOCAL ML PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    
    