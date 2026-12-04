"""Minimal single-page demo console served at ``/`` (no build step, no external assets)."""

INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Healthcare Multi-Agent Assistant</title>
<style>
:root{--bg:#0b1220;--card:#121a2b;--muted:#8a97b1;--txt:#e6ecf7;--acc:#38bdf8;--red:#f87171;--amb:#fbbf24;--grn:#34d399}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--txt)}
header{padding:20px 28px;border-bottom:1px solid #1f2a40}h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:var(--muted)}
main{display:grid;grid-template-columns:420px 1fr;gap:20px;padding:20px 28px}
.card{background:var(--card);border:1px solid #1f2a40;border-radius:12px;padding:16px}
label{display:block;color:var(--muted);margin:10px 0 4px}textarea,input,select{width:100%;background:#0b1220;color:var(--txt);border:1px solid #26324d;border-radius:8px;padding:8px}
textarea{min-height:90px}button{margin-top:12px;background:var(--acc);color:#04111d;border:0;border-radius:8px;padding:9px 14px;font-weight:600;cursor:pointer}
.ex{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.ex button{background:#1d2840;color:var(--txt);font-weight:400;margin:0;padding:5px 9px;font-size:12px}
pre{white-space:pre-wrap;background:#0b1220;border-radius:8px;padding:12px;max-height:420px;overflow:auto}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin-right:6px;background:#1d2840}
.emergent{background:var(--red);color:#200}.urgent{background:var(--amb);color:#210}.routine,.self_care,.approve{background:var(--grn);color:#021}
.deny{background:var(--red);color:#200}.review{background:var(--amb);color:#210}.reply{white-space:pre-wrap;font-size:15px}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #1f2a40;padding:6px;text-align:left}
</style></head><body>
<header><h1>🩺 Healthcare Multi-Agent Assistant</h1>
<p>Supervisor → Triage · Clinical RAG · Claims Validation agents. Synthetic data only — not medical advice.</p></header>
<main>
<section class="card">
<label>Message</label><textarea id="msg">I have crushing chest pain spreading to my left arm and I'm sweating.</textarea>
<div class="ex">
<button onclick="ex(0)">Chest pain</button><button onclick="ex(1)">Guideline Q</button>
<button onclick="ex(2)">Patient EHR</button><button onclick="ex(3)">Claim check</button></div>
<label>Patient ID (scopes EHR retrieval)</label><input id="pid" placeholder="SYN-1001">
<label>Age</label><input id="age" type="number" placeholder="58">
<label>Claim JSON (optional)</label><textarea id="claim" placeholder='{"claim_id": ...}'></textarea>
<button onclick="send()">Send to supervisor</button>
</section>
<section class="card"><div id="out">Response will appear here.</div></section>
</main>
<script>
const CLAIM={claim_id:"CLM-DEMO-1",patient_id:"SYN-1002",provider_npi:"1234567890",date_of_service:"2026-03-02",
place_of_service:"11",patient_age:52,patient_sex:"M",lines:[{cpt_code:"99215",icd10_codes:["J06.9"],units:1,charge_amount:310},
{cpt_code:"80053",icd10_codes:["J06.9"],units:1,charge_amount:28},{cpt_code:"80048",icd10_codes:["J06.9"],units:1,charge_amount:22},
{cpt_code:"G0101",icd10_codes:["Z00.00"],units:1,charge_amount:60}]};
const EX=[["I have crushing chest pain spreading to my left arm and I'm sweating.","",""],
["What is the first-line pharmacologic treatment for type 2 diabetes and what A1C target is recommended?","",""],
["Summarize this patient's discharge medications and follow-up plan.","SYN-1001",""],
["Please validate this claim for coding issues before we submit it to the payer.","",JSON.stringify(CLAIM,null,1)]];
function ex(i){msg.value=EX[i][0];pid.value=EX[i][1];claim.value=EX[i][2];}
const esc=s=>String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
async function send(){
  out.innerHTML="Thinking…";
  const body={message:msg.value};if(pid.value)body.patient_id=pid.value;if(age.value)body.age=+age.value;
  if(claim.value.trim()){try{body.claim=JSON.parse(claim.value)}catch(e){out.textContent="Invalid claim JSON";return}}
  const r=await fetch("/v1/assist",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(body)});
  const d=await r.json();if(!r.ok){out.innerHTML="<pre>"+esc(JSON.stringify(d,null,2))+"</pre>";return}
  let h=`<div>${d.intents.map(i=>`<span class="pill">${i}</span>`).join("")}<span class="pill">${esc(d.orchestrator)}</span></div>`;
  if(d.triage)h+=`<p><span class="pill ${d.triage.acuity}">${d.triage.acuity}</span>${esc(d.triage.recommended_action)}</p>`;
  if(d.claims)h+=`<p><span class="pill ${d.claims.status}">${d.claims.status}</span>anomaly score ${d.claims.anomaly_score}</p>`;
  h+=`<h3>Reply</h3><div class="reply">${esc(d.reply)}</div>`;
  if(d.clinical&&d.clinical.citations.length)h+=`<h3>Citations</h3><table>${d.clinical.citations.map(c=>`<tr><td>[${c.ref}]</td><td>${esc(c.title)}</td><td>${c.score}</td></tr>`).join("")}</table>`;
  h+=`<h3>Agent trace</h3><table><tr><th>Agent</th><th>Output</th><th>ms</th></tr>${d.trace.map(s=>`<tr><td>${s.agent}</td><td>${esc(s.output_summary)}</td><td>${s.latency_ms}</td></tr>`).join("")}</table>`;
  h+=`<details><summary>Raw JSON</summary><pre>${esc(JSON.stringify(d,null,2))}</pre></details>`;
  out.innerHTML=h;}
</script></body></html>"""
