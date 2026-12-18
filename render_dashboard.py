"""Generate the offline ULB evaluation dashboard from aggregate benchmark data."""
from pathlib import Path
import argparse
import json

TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Credit card fraud detection | ULB benchmark</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;font:15px/1.5 system-ui,sans-serif;color:#142d43}header{background:#142d43;color:#fff;padding:19px max(3vw,20px);display:flex;justify-content:space-between;align-items:center}header b{font-size:17px}header span{font-size:13px;color:#bdcddb}main{max-width:1450px;margin:auto;padding:22px 28px}.top{display:flex;align-items:end;justify-content:space-between;gap:20px;margin-bottom:16px}h1{font-size:30px;line-height:1.15;letter-spacing:-.6px;margin:0 0 6px}p{margin:0}.subtitle{font-size:14px;color:#577084}.controls{display:flex;gap:10px;flex-wrap:wrap}.field{display:grid;font-size:12px;gap:4px;font-weight:650}select{font:inherit;font-size:14px;background:white;color:#163047;border:1px solid #c1ced9;padding:9px 13px;border-radius:8px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 14px}.metric{border:1px solid #d5e0e8;background:#fff;border-radius:10px;padding:12px 16px}.metric span{display:block;color:#546d80;font-size:12px}.metric strong{display:block;font-variant-numeric:tabular-nums;font-size:25px;color:#086f73;margin-top:3px}.panel{background:white;border:1px solid #d5e0e8;border-radius:11px;padding:15px 20px;margin-bottom:14px}.toolbar{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:8px}h2{font-size:18px;margin:0}.links{display:flex;gap:15px}a{color:#087d79;text-decoration:none;font-weight:650;font-size:13px}a:hover{text-decoration:underline}figure{margin:0;display:grid;justify-items:center;gap:6px}img{display:block;max-width:100%;max-height:430px;object-fit:contain}figcaption{width:100%;font-size:12px;color:#465d70;padding:8px 11px;background:#edf3f7;border-left:3px solid #84a1b0}.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:9px 8px;text-align:right;border-bottom:1px solid #e0e9ef;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{font-size:12px;color:#536c80}.note{font-size:12px;color:#4f6476;margin-top:9px}.accent{color:#087d79;font-weight:700}@media(max-width:850px){main{padding:15px}.top{align-items:start;flex-direction:column}header{padding:12px 16px}.toolbar{align-items:start;flex-direction:column}.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:25px}}
</style></head>
<body><header><b>Credit card fraud detection</b><span>Kim Phuc Tran · OCSVM &amp; Hotelling T²</span></header>
<main><div class="top"><div><h1>ULB / Worldline evaluation</h1><p class="subtitle">284,807 transactions · 492 frauds · September 2013</p></div><div class="controls"><label class="field" for="view">Evaluation protocol<select id="view"><option value="balanced">Balanced (200 + 200)</option><option value="randomized">Randomized holdout</option><option value="chronological">Chronological holdout</option></select></label><label class="field" for="alpha">Normal-calibration level<select id="alpha"><option value="0.01">1%</option><option selected value="0.05">5%</option><option value="0.085">8.5%</option><option value="0.16">16%</option></select></label></div></div>
<div class="cards" id="cards"></div>
<section class="panel"><div class="toolbar"><h2>Detection performance</h2><div class="links"><a id="chartlink" target="_blank" rel="noopener">Open full chart</a><a href="../results/ulb/metrics.csv" target="_blank" rel="noopener">Metrics CSV</a></div></div>
<figure><img id="image" alt="ROC and precision–recall curves"><figcaption id="scope"></figcaption></figure></section>
<section class="panel"><div class="toolbar"><h2>Calibrated decisions</h2><a href="../results/ulb/summary.json" target="_blank" rel="noopener">Evaluation record</a></div><div class="tablewrap"><table><thead><tr><th>Method</th><th>Recall</th><th>FPR</th><th>Precision</th><th>Accuracy</th><th>F1</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>ROC AUC</th><th>AP</th></tr></thead><tbody id="results"></tbody></table></div><p class="note">Thresholds are determined by legitimate calibration transactions. Chart markers show the 5% calibration level. AP is average precision. The balanced subset changes the fraud prevalence; precision and accuracy are not operational estimates.</p></section>
</main><script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const d=JSON.parse(document.getElementById("data").textContent),el=id=>document.getElementById(id);
const fmt=x=>(100*x).toFixed(2)+"%",n=x=>x.toLocaleString("en-US");
const descriptions={balanced:"Group-disjoint randomized protocol; 200 real frauds and 200 legitimate records drawn from its held-out partition. Neither fraud labels nor test scores define the calibration thresholds.",randomized:"Group-disjoint holdout; identical feature vectors are assigned together. Includes the full held-out legitimate partition and the same 200 real frauds.",chronological:"Final chronological block, preserving its natural prevalence. Equal timestamps remain in the same partition; repeated feature patterns may occur at different times."};
function render(){const name=el("view").value,v=d.views[name],a=el("alpha").value,m=v.metrics[a],protocol=d.protocols[name==="chronological"?"chronological":"randomized"];
 el("image").src="../results/ulb/"+name+".png";el("chartlink").href=el("image").src;el("scope").textContent=descriptions[name];
 el("cards").replaceChildren();for(const [label,value] of [["Test transactions",n(v.test_transactions)],["Real fraud cases",n(v.fraud)],["Legitimate fit rows",n(protocol.normal_fit)],["Legitimate calibration rows",n(protocol.normal_calibration)]]){let c=document.createElement("div"),l=document.createElement("span"),s=document.createElement("strong");c.className="metric";l.textContent=label;s.textContent=value;c.append(l,s);el("cards").append(c)}
 el("results").replaceChildren();for(const [name,r] of Object.entries(m)){let tr=document.createElement("tr");let vals=[name==="Hotelling T2"?"Hotelling T²":name,fmt(r.recall),fmt(r.fpr),fmt(r.precision),fmt(r.accuracy),r.f1.toFixed(3),n(r.tp),n(r.fp),n(r.fn),n(r.tn),r.roc_auc.toFixed(3),r.average_precision.toFixed(3)];vals.forEach((v,i)=>{let td=document.createElement("td");td.textContent=v;if(i===5||i===10)td.className="accent";tr.append(td)});el("results").append(tr)}}
el("view").addEventListener("change",render);el("alpha").addEventListener("change",render);render();
</script></body></html>'''

def render(summary, output):
    data=json.loads(summary.read_text())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(TEMPLATE.replace("__DATA__",json.dumps(data,ensure_ascii=False).replace("<","\\u003c")),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=Path("results/ulb/summary.json"))
    p.add_argument("--output",type=Path,default=Path("docs/results-dashboard.html"))
    a=p.parse_args();render(a.summary,a.output)
