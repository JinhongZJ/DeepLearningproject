from pathlib import Path
import csv,json,statistics
root=Path(__file__).resolve().parents[1]
p=root/'03_实验结果'/'synthetic_5seeds'
rows=list(csv.DictReader((p/'toy_results.csv').open(encoding='utf-8-sig')))
s=json.loads((p/'toy_summary.json').read_text(encoding='utf-8'))
assert len(rows)==35
for k,v in s.items():
 a=[float(r['test_macro_f1']) for r in rows if r['model']==k]
 assert len(a)==5 and abs(statistics.mean(a)-v['mean'])<1e-12 and abs(statistics.stdev(a)-v['std'])<1e-12
 print(k, f"{statistics.mean(a):.6f} +/- {statistics.stdev(a):.6f}")
print('PASS: 35 records; 7 model summaries matched.')
