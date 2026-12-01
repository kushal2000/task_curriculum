"""Per hypothesis and design: success @1 cm / @2 cm, best error, drag, footprint, lift, divergences, peak speed."""
import glob, json, sys
import numpy as np
for f in sorted(glob.glob('outputs/realworld_repro/hyp/*/eval__*.json')):
    H = f.split('/')[-2]; d = json.load(open(f)); ep = d['env_params']; des = np.array(ep['design'])
    b = np.array(d['surface']['best_layered_dist']) * 1000; s = d['signature']; pk = np.array(d['stability']['peak_speed'])
    print(f"== {H}  (nonfinite {d['termination_reasons']['nonfinite']}, timeouts {d['termination_reasons']['timeout']})")
    for dn in sorted(set(des)):
        m = des == dn; g = lambda k: np.array(s[k])[m]
        print(f"  {dn[:26]:26s} 1cm {100*(b[m]<=10).mean():3.0f}%  2cm {100*(b[m]<=20).mean():3.0f}%  best med {np.median(b[m]):5.1f}mm"
              f" | drag max {100*np.median(g('drag_max_m')):4.1f}cm last {100*np.median(g('drag_last_m')):4.1f}cm"
              f" | area last {np.median(g('area_last')):.2f} | lift {100*np.median(g('lift_max_m')):4.1f}cm | peak v p90 {np.percentile(pk[m],90):.1f}")
