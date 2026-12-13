"""Run ORGAN on raw scans without ground truth."""
from lib.runtime import arguments, read_config, run_inference

if __name__ == "__main__":
    args = arguments(__doc__)
    predictions, paths, output = run_inference(read_config(args.config))
    print(f"Saved predictions for {len(paths)} scans to {output}")
