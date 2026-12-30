"""Per-scenario medians for each variant, and paired comparisons against `off`."""
import csv
import statistics as st
import sys

rows = [r for p in sys.argv[1:] for r in csv.DictReader(open(p))]
T = {(r["scenario"], r["seed"], r["variant"]): r for r in rows}
print("| scenario | variant | final m | rmse m | map F1 | lower final | >0.5 m worse | closures | false | ms/step q1->q4 | max ms |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for s in dict.fromkeys(r["scenario"] for r in rows):
    for v in dict.fromkeys(r["variant"] for r in rows):
        R = [r for r in rows if (r["scenario"], r["variant"]) == (s, v)]
        if not R:
            continue
        m = lambda k: st.median(float(r[k]) for r in R)
        d = [float(r["final_err"]) - float(T[s, r["seed"], "off"]["final_err"]) for r in R if (s, r["seed"], "off") in T]
        print(f"| {s} | {v} | {m('final_err'):.3f} | {m('rmse'):.3f} | {m('map_f1'):.3f} | {sum(x < 0 for x in d)}/{len(d)} "
              f"| {sum(x > .5 for x in d)} | {sum(int(r['closures']) for r in R)} | {sum(int(r['false_closures']) for r in R)} "
              f"| {m('ms_first_q'):.1f}->{m('ms_last_q'):.1f} | {max(float(r['ms_max']) for r in R):.0f} |")
