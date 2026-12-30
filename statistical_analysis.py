"""
Statistical analysis of segmentation performance and annotation time.

Subcommands:

    python statistical_analysis.py segmentation --input per_lesion_metrics.csv \
        --subgroups lesion_type lesion_size bpe hr_status her2_status invasive_upgrade

    python statistical_analysis.py conventional --input per_lesion_metrics.csv \
        --conventional-model SAM2.1-L-conventional --stage4-model SAM2.1-L --expected-cases 50

    python statistical_analysis.py time --input annotation_time.csv

Input for `segmentation` (one row per lesion, model, and stage; CSV or Excel):

    institution  lesion_id  model      stage  dsc   hd95  [subgroup columns ...]
    A            A001       SAM2.1-L   1      0.71  15.2  mass  ...
    A            A001       SAM2.1-L   4      0.83   4.1  mass  ...
    A            A001       nnU-Netv2  4      0.74   6.0  mass  ...

    Each subgroup column must have exactly two levels (for example mass / NME).
    The conventional model must have one row per institution and lesion.
    HD95 inputs must be in millimeters. The conventional command selects the
    iterative model's Stage 4 rows and requires the same lesion IDs in each arm.

Input for `time` (one row per lesion, times in seconds; CSV or Excel):

    lesion_id  marking_s  manual_delineation_s  model_processing_s  human_correction_s

Tests (all two-sided):
  - Stages 1-3 vs stage 4 within each model and institution: Wilcoxon signed-rank
    test with Bonferroni correction (three comparisons, P < 0.05 / 3).
  - Two models at the final stage on the same test lesions: Wilcoxon signed-rank test.
  - Two subgroups within each model and institution at the final stage:
    Mann-Whitney U test.
  - Total annotation time, manual vs model-assisted workflow on the same lesions:
    Wilcoxon signed-rank test.
  - Normality: Shapiro-Wilk test.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METRICS = ['dsc', 'hd95']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_table(path):
    if str(path).lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    return pd.read_csv(path)


def mean_ci_normal(x):
    """Mean and 95% confidence interval using the normal approximation."""
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return mean, mean - half, mean + half


def mean_ci_bootstrap(x, n_boot=10000, seed=0):
    """Mean and 95% confidence interval using the percentile bootstrap (lesion level)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot_means = x[idx].mean(axis=1)
    lower, upper = np.percentile(boot_means, [2.5, 97.5])
    return x.mean(), lower, upper


def wilcoxon_paired(x, y):
    """Two-sided Wilcoxon signed-rank test for paired samples."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.allclose(x, y):
        return np.nan, 1.0
    res = stats.wilcoxon(x, y, alternative='two-sided')
    return res.statistic, res.pvalue


def shapiro_p(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    return stats.shapiro(x).pvalue


def median_iqr(x):
    q1, med, q3 = np.percentile(np.asarray(x, dtype=float), [25, 50, 75])
    return med, q1, q3


def save(df, output_dir, name):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    df.to_csv(path, index=False)
    print(f'\n=== {name} ===')
    print(df.to_string(index=False))


# ---------------------------------------------------------------------------
# Segmentation performance
# ---------------------------------------------------------------------------

def analyze_segmentation(args):
    df = read_table(args.input)
    required = ['institution', 'lesion_id', 'model', 'stage'] + METRICS
    missing = [c for c in required + args.subgroups if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    if df[METRICS].isna().any().any():
        raise ValueError('Missing DSC or HD95 values; every test lesion must have both.')

    mean_ci = mean_ci_bootstrap if args.ci == 'bootstrap' else mean_ci_normal
    final_stage = df['stage'].max()

    # 1. Mean and 95% CI by institution, model, and stage
    rows = []
    for (inst, model, stage), g in df.groupby(['institution', 'model', 'stage']):
        row = {'institution': inst, 'model': model, 'stage': stage, 'n': len(g)}
        for m in METRICS:
            mean, lo, hi = mean_ci(g[m])
            row.update({f'{m}_mean': mean, f'{m}_ci_low': lo, f'{m}_ci_high': hi,
                        f'{m}_shapiro_p': shapiro_p(g[m])})
        rows.append(row)
    save(pd.DataFrame(rows), args.output_dir, 'summary_by_stage.csv')

    # 2. Stage-wise comparisons within each model (earlier stages vs final stage)
    earlier = sorted(s for s in df['stage'].unique() if s != final_stage)
    bonferroni = ALPHA / len(earlier) if earlier else ALPHA
    rows = []
    for (inst, model), g in df.groupby(['institution', 'model']):
        for m in METRICS:
            wide = g.pivot(index='lesion_id', columns='stage', values=m)
            for s in earlier:
                if s not in wide.columns or final_stage not in wide.columns:
                    continue
                pair = wide[[s, final_stage]].dropna()
                stat, p = wilcoxon_paired(pair[s], pair[final_stage])
                rows.append({'institution': inst, 'model': model, 'metric': m,
                             'comparison': f'stage {s} vs stage {final_stage}',
                             'n': len(pair), 'statistic': stat, 'p_value': p,
                             'bonferroni_threshold': bonferroni,
                             'significant': bool(p < bonferroni)})
    save(pd.DataFrame(rows), args.output_dir, 'stagewise_wilcoxon.csv')

    # 3. Between-model comparison at the final stage (paired by lesion)
    final = df[df['stage'] == final_stage]
    models = sorted(final['model'].unique())
    rows = []
    if len(models) == 2:
        for inst, g in final.groupby('institution'):
            for m in METRICS:
                wide = g.pivot(index='lesion_id', columns='model', values=m).dropna()
                stat, p = wilcoxon_paired(wide[models[0]], wide[models[1]])
                rows.append({'institution': inst, 'metric': m,
                             'comparison': f'{models[0]} vs {models[1]}',
                             'n': len(wide), 'statistic': stat, 'p_value': p,
                             'significant': bool(p < ALPHA)})
        save(pd.DataFrame(rows), args.output_dir, 'model_comparison_wilcoxon.csv')
    else:
        print(f'\nBetween-model comparison skipped: expected 2 models, found {models}')

    # 4. Subgroup analysis at the final stage (two independent subgroups)
    rows = []
    for col in args.subgroups:
        for (inst, model), g in final.groupby(['institution', 'model']):
            levels = sorted(g[col].dropna().unique())
            if len(levels) != 2:
                raise ValueError(f'{col} must have exactly two levels in '
                                 f'institution {inst}; found {levels}')
            a, b = (g[g[col] == lv] for lv in levels)
            for m in METRICS:
                res = stats.mannwhitneyu(a[m], b[m], alternative='two-sided')
                mean_a, lo_a, hi_a = mean_ci(a[m])
                mean_b, lo_b, hi_b = mean_ci(b[m])
                rows.append({'institution': inst, 'model': model, 'characteristic': col,
                             'metric': m,
                             'level_1': levels[0], 'n_1': len(a), 'mean_1': mean_a,
                             'ci_low_1': lo_a, 'ci_high_1': hi_a,
                             'level_2': levels[1], 'n_2': len(b), 'mean_2': mean_b,
                             'ci_low_2': lo_b, 'ci_high_2': hi_b,
                             'statistic': res.statistic, 'p_value': res.pvalue,
                             'significant': bool(res.pvalue < ALPHA)})
    if rows:
        save(pd.DataFrame(rows), args.output_dir, 'subgroup_mannwhitney.csv')


# ---------------------------------------------------------------------------
# Conventional SAM vs Stage 4 SAM (Supplementary Table S2)
# ---------------------------------------------------------------------------

def analyze_conventional(args):
    if args.conventional_model == args.stage4_model:
        raise ValueError('Conventional and Stage 4 model labels must be distinct.')
    if args.expected_cases is not None and args.expected_cases < 2:
        raise ValueError('--expected-cases must be at least 2.')
    if args.resamples < 1 or args.seed < 0:
        raise ValueError('--resamples must be positive and --seed must be nonnegative.')
    output_name = 'conventional_vs_stage4.csv'
    output_path = os.path.join(args.output_dir, output_name)
    if os.path.exists(output_path):
        raise FileExistsError(f'Output already exists: {output_path}')

    df = read_table(args.input)
    key = ['institution', 'lesion_id']
    required = key + ['model', 'stage'] + METRICS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    baseline = df.loc[df['model'] == args.conventional_model, key + METRICS].copy()
    stage4 = df.loc[
        (df['model'] == args.stage4_model) & (pd.to_numeric(df['stage'], errors='coerce') == 4),
        key + METRICS,
    ].copy()
    for name, frame in (('Conventional', baseline), ('Stage 4', stage4)):
        if frame.empty:
            raise ValueError(f'{name}: no lesions match the requested model and stage.')
        if frame[key].isna().any().any() or frame[key].astype(str).apply(
            lambda column: column.str.strip().eq('')
        ).any().any():
            raise ValueError(f'{name}: institution and lesion IDs must be present.')
        if frame.duplicated(key).any():
            raise ValueError(f'{name}: duplicate institution/lesion pairs.')
        frame[METRICS] = frame[METRICS].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(frame[METRICS].to_numpy(dtype=float)).all():
            raise ValueError(f'{name}: finite DSC and HD95 are required for every lesion.')
        if not frame['dsc'].between(0, 1).all() or (frame['hd95'] < 0).any():
            raise ValueError(f'{name}: invalid DSC or HD95.')
    if set(baseline['institution']) != set(stage4['institution']):
        raise ValueError('Conventional and Stage 4 must have the same institutions.')

    pairs = baseline.merge(stage4, on=key, how='outer', validate='one_to_one',
                           indicator=True, suffixes=('_conventional', '_stage4'))
    unmatched = pairs['_merge'] != 'both'
    if unmatched.any():
        raise ValueError(f'{int(unmatched.sum())} lesions are missing a conventional or Stage 4 partner.')
    rows = []
    for institution, group in pairs.groupby('institution'):
        group = group.sort_values('lesion_id')
        n = len(group)
        if n < 2 or (args.expected_cases is not None and n != args.expected_cases):
            raise ValueError(f'Institution {institution}: unexpected matched-lesion count {n}.')
        for metric in METRICS:
            conventional = group[f'{metric}_conventional'].to_numpy()
            iterative = group[f'{metric}_stage4'].to_numpy()
            row = {
                'institution': institution, 'metric': metric, 'n': n,
                'conventional_model': args.conventional_model, 'stage4_model': args.stage4_model,
            }
            for label, values in (('conventional', conventional), ('stage4', iterative)):
                mean, lower, upper = mean_ci_bootstrap(values, n_boot=args.resamples, seed=args.seed)
                row.update({f'{label}_mean': mean, f'{label}_ci_low': lower, f'{label}_ci_high': upper})
            statistic, p_value = wilcoxon_paired(conventional, iterative)
            row.update(statistic=statistic, p_value=p_value, significant=bool(p_value < ALPHA),
                       bootstrap_resamples=args.resamples, bootstrap_seed=args.seed)
            rows.append(row)
    os.makedirs(args.output_dir, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False, mode='x')
    print(f'\n=== {output_name} ===')
    print(result.to_string(index=False))


# ---------------------------------------------------------------------------
# Annotation time
# ---------------------------------------------------------------------------

def analyze_time(args):
    df = read_table(args.input)
    cols = [args.marking, args.manual, args.processing, args.correction]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    df = df[cols].apply(pd.to_numeric, errors='raise')
    if df.isna().any().any():
        raise ValueError('Missing time values.')

    steps = {
        'Manual: lesion marking': df[args.marking],
        'Manual: delineation': df[args.manual],
        'Manual: total': df[args.marking] + df[args.manual],
        'Model processing': df[args.processing],
        'Model-assisted: human correction': df[args.correction],
        'Model-assisted: after marking': df[args.processing] + df[args.correction],
        'Model-assisted: total': df[args.marking] + df[args.processing] + df[args.correction],
    }
    rows = []
    for name, x in steps.items():
        mean, lo, hi = mean_ci_normal(x)
        med, q1, q3 = median_iqr(x)
        rows.append({'step': name, 'n': len(x), 'mean': mean, 'sd': x.std(ddof=1),
                     'ci_low': lo, 'ci_high': hi, 'median': med, 'q1': q1, 'q3': q3,
                     'shapiro_p': shapiro_p(x)})
    save(pd.DataFrame(rows), args.output_dir, 'annotation_time_summary.csv')

    stat, p = wilcoxon_paired(steps['Manual: total'], steps['Model-assisted: total'])
    test = pd.DataFrame([{'comparison': 'total manual vs total model-assisted time',
                          'n': len(df), 'statistic': stat, 'p_value': p,
                          'significant': bool(p < ALPHA)}])
    save(test, args.output_dir, 'annotation_time_wilcoxon.csv')


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    seg = sub.add_parser('segmentation', help='DSC and HD95 analyses')
    seg.add_argument('--input', required=True)
    seg.add_argument('--subgroups', nargs='*', default=[],
                     help='Columns defining two-level subgroups')
    seg.add_argument('--ci', choices=['normal', 'bootstrap'], default='bootstrap',
                     help='Method for 95%% confidence intervals of the mean')
    seg.add_argument('--output_dir', default='./stats_results')
    seg.set_defaults(func=analyze_segmentation)

    conv = sub.add_parser('conventional', help='Conventional SAM vs Stage 4 SAM (Table S2)')
    conv.add_argument('--input', required=True)
    conv.add_argument('--conventional-model', required=True, help='Model label used for conventional SAM in the input')
    conv.add_argument('--stage4-model', required=True, help='Model label used for iterative SAM in the input')
    conv.add_argument('--expected-cases', type=int, help='Expected matched test lesions per institution')
    conv.add_argument('--resamples', type=int, default=10000)
    conv.add_argument('--seed', type=int, default=0, help='Bootstrap seed for this run')
    conv.add_argument('--output_dir', default='./stats_results')
    conv.set_defaults(func=analyze_conventional)

    tm = sub.add_parser('time', help='Annotation time analysis')
    tm.add_argument('--input', required=True)
    tm.add_argument('--marking', default='marking_s')
    tm.add_argument('--manual', default='manual_delineation_s')
    tm.add_argument('--processing', default='model_processing_s')
    tm.add_argument('--correction', default='human_correction_s')
    tm.add_argument('--output_dir', default='./stats_results')
    tm.set_defaults(func=analyze_time)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
