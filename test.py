"""Run ORGAN on raw scans, then evaluate its newly generated predictions."""
import math
import torch
from lib.runtime import arguments, read_config, run_inference, resolve_path, write_json
from lib.datasets.dataset import attach_annotations
from lib.evaluators.metrics import Evaluater


def json_metrics(value):
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_metrics(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def coverage_counts(case, stage):
    """Class-agnostic same-slice IoU >=0.5 coverage, distinct from identification FN."""
    seen, covered = set(), set()
    for sid, golds in case['gold_data'].items():
        preds = [p for p in case[stage].get(sid, []) if p['category'] != 'BG']
        for gold in golds:
            if gold['category'] == 'BG':
                continue
            seen.add(gold['category'])
            points = torch.tensor(gold['keypoint'])
            lo, hi = points.min(0).values, points.max(0).values
            area = (hi - lo).clamp(min=0).prod()
            for pred in preds:
                points = torch.tensor(pred['keypoint'])
                pl, ph = points.min(0).values, points.max(0).values
                intersection = (torch.minimum(hi, ph) - torch.maximum(lo, pl)).clamp(min=0).prod()
                union = area + (ph - pl).clamp(min=0).prod() - intersection
                if union > 0 and intersection / union >= 0.5:
                    covered.add(gold['category'])
                    break
    return len(seen), len(seen - covered)


def evaluate_predictions(cfg, predictions, paths, output):
    # Annotations are attached only after all model inference has completed.
    data = attach_annotations(predictions, paths, resolve_path(cfg.EVALUATION.ANNOTATIONS), cfg.DATA.CATEGORIES)
    evaluator = Evaluater(cfg)
    metrics, failures = evaluator.evaluate(data, plots=False)
    summary, counts = {}, {}
    for stage in ('detect_data', 'refine_data'):
        result = metrics.get(stage + '_all')
        summary[stage] = {key: result[key][-1] for key in ('SDA', 'IDR', 'LE')} if result else {key: None for key in ('SDA', 'IDR', 'LE')}
        totals = dict(GT=0, TP=0, FP=0, identification_FN=0, coverage_GT=0, coverage_missed=0)
        for case in data.values():
            gold, pred = evaluator._build_3d_targets(case['gold_data'], case[stage], torch.tensor(case['image_spacing']))
            gt, dt, _, _ = evaluator._match_vertebrae(gold, pred, torch.tensor(case['image_spacing']))
            totals['GT'] += int((gt >= 0).sum())
            totals['TP'] += int((dt > 0).sum())
            totals['FP'] += int((dt == 0).sum())
            totals['identification_FN'] += int((gt == 0).sum())
            coverage_gt, coverage_missed = coverage_counts(case, stage)
            totals['coverage_GT'] += coverage_gt
            totals['coverage_missed'] += coverage_missed
        counts[stage] = totals
    write_json(output / 'metrics.json', json_metrics(metrics))
    write_json(output / 'summary.json', {
        'cases': len(paths), 'metrics': json_metrics(summary), 'counts': counts,
        'protocol': 'same-class 2-D centroid distance <=20mm; IDR=TP/(GT+FP); scan mean matched LE <6mm',
        'prediction_geometry': cfg.EVAL.PREDICTION_GEOMETRY_MODE,
        'patient_aggregation': cfg.EVAL.PATIENT_AGGREGATION_MODE,
    })
    write_json(output / 'failure_cases.json', failures)
    print(summary)
    return metrics


if __name__ == '__main__':
    args = arguments(__doc__)
    cfg = read_config(args.config)
    predictions, paths, output = run_inference(cfg)
    evaluate_predictions(cfg, predictions, paths, output)
