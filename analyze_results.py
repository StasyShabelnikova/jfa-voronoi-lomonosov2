#!/usr/bin/env python3
"""Convert validated SLURM suite CSV files into tables and publication-quality plots.
Requires only Python stdlib for CSV/Markdown; matplotlib for PNG charts.
Does not claim missing or incomplete measurements were performed.
"""
import argparse
import csv
import math
import re
import statistics as stats
from collections import defaultdict
from pathlib import Path

EXPECTED_COUNTS = {
    'validate': 23, 'grid': 40, 'sites': 50, 'blocks': 20,
    'scaling': 30, 'accuracy': 80, 'repeat': 20,
}
FIELDS = ['suite','backend','N','sites','seed','threads','block','passes',
          'compute_ms','total_ms','reference_ms','mismatches','invalid','hash']
NUMERIC_INT = {'N','sites','seed','threads','block','passes','mismatches','invalid'}
NUMERIC_FLOAT = {'compute_ms','total_ms','reference_ms'}


def load_latest(input_dir, logs_dir):
    candidates = {}
    for path in input_dir.glob('*.csv'):
        m = re.fullmatch(r'([a-z]+)_(\d+)\.csv', path.name)
        if not m or m.group(1) not in EXPECTED_COUNTS:
            continue
        suite, job = m.group(1), int(m.group(2))
        if suite not in candidates or job > candidates[suite][0]:
            candidates[suite] = (job, path)
    rows = []
    states = {}
    for suite, (job, path) in sorted(candidates.items()):
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError('Unexpected column structure in ' + str(path))
            data = list(reader)
        for row in data:
            for key in NUMERIC_INT:
                row[key] = int(row[key])
            for key in NUMERIC_FLOAT:
                row[key] = float(row[key])
            row['job'] = job
            row['suite_job'] = suite
            rows.append(row)
        expected = EXPECTED_COUNTS[suite]
        log_candidates = sorted(logs_dir.glob(f'*_{job}.out'))
        matching_logs = []
        expected_end = (f'SUITE_OK {suite} ROWS={expected} '
                        f'FILE=results/{suite}_{job}.csv')
        for log in log_candidates:
            content = log.read_text(errors='replace')
            if f'BEGIN_SUITE {suite} JOB_ID={job}' in content:
                matching_logs.append((log, expected_end in content))
        if not matching_logs:
            state = 'LOG_MISSING' if len(data) == expected else 'INCOMPLETE'
        else:
            state = ('OK' if len(data) == expected and
                     any(complete for _, complete in matching_logs)
                     else 'INCOMPLETE')
        states[suite] = (state, len(data), expected, job)
    return rows, states


def mean(values):
    return stats.mean(values) if values else float('nan')


def format_val(value, digits=3):
    return f'{value:.{digits}f}' if math.isfinite(value) else '—'


def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows]
    return '\n'.join(lines) + '\n'


def group_means(rows, group_by):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_by)].append(row)
    result = []
    for k, part in sorted(groups.items()):
        rec = dict(zip(group_by, k))
        rec['runs'] = len(part)
        for metric in ('compute_ms', 'total_ms', 'reference_ms', 'mismatches'):
            values = [r[metric] for r in part if r[metric] >= 0]
            rec[metric + '_mean'] = mean(values)
            rec[metric + '_std'] = stats.stdev(values) if len(values) > 1 else 0.0
        rec['mismatch_pct_mean'] = mean([100*r['mismatches']/(r['N']**2)
                                        for r in part if r['mismatches'] >= 0])
        rec['max_mismatches'] = max([r['mismatches'] for r in part], default=-1)
        rec['invalid_sum'] = sum(r['invalid'] for r in part)
        result.append(rec)
    return result


def write_summary_csv(records, target):
    with target.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(rows, states, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = [r for r in rows if states[r['suite_job']][0] in ('OK', 'LOG_MISSING')]
    # For missing logs, tables remain available but are explicitly marked unconfirmed.
    summaries = group_means(selected, ('suite','backend','N','sites','threads','block'))
    if summaries:
        write_summary_csv(summaries, output_dir / 'summary_all.csv')
    lines = ['# JFA: результаты экспериментов',
             '', 'Отчёт создан автоматически по реальным CSV. Никакие времена не моделируются.',
             '', '## Проверка завершения SLURM-заданий', '']
    status_rows=[]
    for suite in EXPECTED_COUNTS:
        if suite in states:
            state, count, expected, job = states[suite]
            status_rows.append((suite, job, f'{count}/{expected}', state))
        else:
            status_rows.append((suite, '—', '0/'+str(EXPECTED_COUNTS[suite]), 'NOT_RUN'))
    lines.append(markdown_table(['Серия','Job ID','Строки','Статус'], status_rows))
    lines += ['**Только серии со статусом OK подтверждены одновременно CSV и логом завершения.**',
              'LOG_MISSING означает, что данных достаточно, но соответствующий лог не приложен.',
              'INCOMPLETE и NOT_RUN не включаются в таблицы ниже.', '']
    by_suite = defaultdict(list)
    for r in selected:
        by_suite[r['suite']].append(r)

    if by_suite['grid']:
        lines += ['## Зависмость времени от размера сетки (K=128, 5 seeds)', '']
        grouped = group_means(by_suite['grid'], ('backend','N','sites','threads','block'))
        table=[]
        for n in (256,512,1024,2048):
            cpu=next((r for r in grouped if r['backend']=='cpu' and r['N']==n),None)
            gpu=next((r for r in grouped if r['backend']=='gpu' and r['N']==n),None)
            if not cpu or not gpu: continue
            speedup_compute=cpu['compute_ms_mean']/gpu['compute_ms_mean']
            speedup_total=cpu['total_ms_mean']/gpu['total_ms_mean']
            table.append((f'{n}×{n}',format_val(cpu['compute_ms_mean']),format_val(gpu['compute_ms_mean']),
                          format_val(cpu['total_ms_mean']),format_val(gpu['total_ms_mean']),
                          format_val(speedup_compute,2),format_val(speedup_total,2)))
        lines.append(markdown_table(['Сетка','CPU JFA вычисл., мс','GPU JFA вычисл., мс',
                    'CPU JFA полный участок, мс','GPU JFA полный участок, мс',
                    'CPU/GPU вычисл.','CPU/GPU полный участок'],table))

    if by_suite['sites']:
        lines += ['## Влияние количества сайтов при N=1024', '']
        grouped = group_means(by_suite['sites'],('backend','sites'))
        table=[]
        for k in (1,8,32,128,512):
            cpu=next((r for r in grouped if r['backend']=='cpu' and r['sites']==k),None)
            gpu=next((r for r in grouped if r['backend']=='gpu' and r['sites']==k),None)
            if cpu and gpu:
                table.append((k,format_val(cpu['compute_ms_mean']),format_val(gpu['compute_ms_mean'])))
        lines.append(markdown_table(['Сайтов','CPU JFA, мс','GPU JFA, мс'], table))

    if by_suite['blocks']:
        lines += ['## Параметры CUDA (N=1024, K=128)', '']
        grouped = group_means(by_suite['blocks'],('block',))
        table=[(r['block'],format_val(r['compute_ms_mean']),format_val(r['compute_ms_std'])) for r in grouped]
        lines.append(markdown_table(['Потоков в блоке','Среднее, мс','Стандартное отклонение, мс'],table))

    if by_suite['scaling']:
        lines += ['## Сильная масштабируемость OpenMP JFA',
                  '', 'Фиксируются N, K и seed; меняется число CPU-потоков.', '']
        grouped = group_means(by_suite['scaling'],('N','threads'))
        table=[]
        for n in sorted(set(r['N'] for r in grouped)):
            t1=next((r['compute_ms_mean'] for r in grouped if r['N']==n and r['threads']==1),float('nan'))
            for r in grouped:
                if r['N']!=n: continue
                p=r['threads']; sp=t1/r['compute_ms_mean']
                table.append((f'{n}×{n}',p,format_val(r['compute_ms_mean']),
                              format_val(sp,3),format_val(sp/p,3)))
        lines.append(markdown_table(['Сетка','Потоков','Время, мс','Ускорение','Эффективность'],table))
        lines.append('Это **сильная масштабируемость CPU/OpenMP**, не масштабирование по GPU.\n')

    if by_suite['accuracy']:
        lines += ['## Точность CUDA JFA относительно точной диаграммы', '']
        grouped=group_means([r for r in by_suite['accuracy'] if r['backend']=='gpu'],('N','sites'))
        table=[(f"{r['N']}×{r['N']}",r['sites'],r['runs'],
                format_val(r['mismatch_pct_mean'],6),r['max_mismatches'],r['invalid_sum']) for r in grouped]
        lines.append(markdown_table(['Сетка','Сайтов','Запусков','Средняя ошибка, %',
                                     'Макс. несовпадений','Сумма invalid'],table))

    if by_suite['repeat']:
        lines += ['## Повторяемость (одна и та же входная конфигурация)', '']
        grouped = group_means(by_suite['repeat'],('backend',))
        table=[(r['backend'],r['runs'],format_val(r['compute_ms_mean'],4),
                format_val(r['compute_ms_std'],4)) for r in grouped]
        lines.append(markdown_table(['Реализация','Повторений','Среднее, мс','Ст. откл., мс'],table))

    lines += ['## Интерпретация и ограничения',
              '', '- `compute_ms`: CPU -- время проходов JFA, GPU -- CUDA events вокруг проходов JFA.',
              '- `total_ms`: время участка выделения буферов, инициализации и получения результата; без генерации сайтов, проверки эталоном и сохранения изображения.',
              '- Измерение `reference_ms` -- время **другого**, точного последовательного CPU-алгоритма; не следует называть отношение к GPU ускорением JFA.',
              '- Для ускорения CPU/GPU JFA сравниваются два исполнения **одного** алгоритма и на одинаковых входных данных.',
              '- Сильная масштабируемость измерена на OpenMP-реализации, без изменения размера задачи.',
              '- GPU тестировался на одном ускорителе; многогпу масштабируемость этим экспериментом не установлена.',
              '- При изменении seed меняется геометрия входных точек; серия `repeat` оценивает колебания времени на строго одинаковом входе.',
              '- Перед публикацией проверьте логи SLURM, модель CPU/GPU и итоговые показатели.', '']
    (output_dir/'report_tables.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Saved',output_dir/'report_tables.md')
    return by_suite


def plot_all(by_suite, output_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not installed; tables generated; run: py -3.13 -m pip install matplotlib')
        return
    images=output_dir/'figures'
    images.mkdir(parents=True,exist_ok=True)
    def save(name):
        plt.grid(True,alpha=.25)
        plt.tight_layout()
        plt.savefig(images/name,dpi=190)
        plt.close()
        print('Saved',images/name)
    if by_suite['grid']:
        data=group_means(by_suite['grid'],('backend','N'))
        for metric,title,outfile in [('compute_ms','JFA passes: CPU vs GPU','grid_compute.png'),
                                     ('total_ms','JFA pipeline: CPU vs GPU','grid_total.png')]:
            plt.figure(figsize=(7,4.5))
            for backend in ('cpu','gpu'):
                points=sorted([r for r in data if r['backend']==backend],key=lambda r:r['N'])
                plt.plot([r['N'] for r in points],[r[metric+'_mean'] for r in points],'-o',label=backend.upper())
            plt.yscale('log');plt.xticks([256,512,1024,2048]);plt.xlabel('N (grid N × N)')
            plt.ylabel('Milliseconds (log scale)');plt.title(title);plt.legend();save(outfile)
    if by_suite['sites']:
        plt.figure(figsize=(7,4.5))
        data=group_means(by_suite['sites'],('backend','sites'))
        for backend in ('cpu','gpu'):
            points=sorted([r for r in data if r['backend']==backend],key=lambda r:r['sites'])
            plt.plot([r['sites'] for r in points],[r['compute_ms_mean'] for r in points],'-o',label=backend.upper())
        plt.yscale('log');plt.xscale('log');plt.xlabel('Site count (N=1024)')
        plt.ylabel('JFA passes, ms (log scale)');plt.title('Effect of site count');plt.legend();save('sites.png')
    if by_suite['blocks']:
        data=group_means(by_suite['blocks'],('block',))
        plt.figure(figsize=(7,4.5))
        plt.errorbar([r['block'] for r in data],[r['compute_ms_mean'] for r in data],
                     yerr=[r['compute_ms_std'] for r in data],fmt='-o',capsize=4)
        plt.xticks([64,128,256,512]);plt.xlabel('CUDA threads per block')
        plt.ylabel('GPU JFA passes, ms');plt.title('CUDA launch configuration');save('blocks.png')
    if by_suite['scaling']:
        data=group_means(by_suite['scaling'],('N','threads'))
        for name,func,ylabel in [('scaling_speedup.png',lambda sp,p:sp,'Speedup T(1)/T(p)'),
                                 ('scaling_efficiency.png',lambda sp,p:sp/p,'Efficiency S(p)/p')]:
            plt.figure(figsize=(7,4.5))
            for n in sorted(set(r['N'] for r in data)):
                points=sorted([r for r in data if r['N']==n],key=lambda r:r['threads'])
                t1=next((r['compute_ms_mean'] for r in points if r['threads']==1),float('nan'))
                plt.plot([r['threads'] for r in points],
                         [func(t1/r['compute_ms_mean'],r['threads']) for r in points],'-o',label=f'N={n}')
            plt.xticks([1,2,4]);plt.xlabel('OpenMP CPU threads');plt.ylabel(ylabel)
            plt.title('OpenMP JFA strong scaling');plt.legend();save(name)
    if by_suite['accuracy']:
        data=group_means([r for r in by_suite['accuracy'] if r['backend']=='gpu'],('N','sites'))
        plt.figure(figsize=(7,4.5))
        plt.plot([r['N'] for r in data],[r['mismatch_pct_mean'] for r in data],'-o')
        plt.xticks([256,512,1024,2048]);plt.xlabel('N (grid N × N)')
        plt.ylabel('Mismatched pixels, %');plt.title('JFA error vs exact Voronoi');save('accuracy.png')
    if by_suite['repeat']:
        plt.figure(figsize=(7,4.5))
        for backend in ('cpu','gpu'):
            points=[r for r in by_suite['repeat'] if r['backend']==backend]
            plt.plot(range(1,len(points)+1),[r['compute_ms'] for r in points],'-o',label=backend.upper())
        plt.yscale('log');plt.xlabel('Repetition (same N, sites and seed)')
        plt.ylabel('JFA passes, ms (log scale)');plt.title('Timing repeatability');plt.legend();save('repeat.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='results',help='directory with SLURM result CSV files')
    p.add_argument('--logs',default='logs',help='directory with SLURM .out files')
    p.add_argument('--output',default='analysis',help='output directory')
    args=p.parse_args()
    rows, states=load_latest(Path(args.input),Path(args.logs))
    if not rows:
        raise SystemExit('No suite CSV files found: first complete the SLURM jobs.')
    for suite,(status,count,expected,job) in sorted(states.items()):
        print(f'{suite}: {status} {count}/{expected} rows (job {job})')
    if any(status=='INCOMPLETE' for status,*_ in states.values()):
        print('WARNING: incomplete suites were excluded. Check job .err/.out logs.')
    groups=summarize(rows, states, Path(args.output))
    plot_all(groups,Path(args.output))

if __name__=='__main__':
    main()
