"""Author an editable, deterministic HyperFrames video from actual inference receipts."""
import html
import json
from pathlib import Path
from datasets.registry import ROOT

PROJECT=ROOT/"demo-video"
COLORS={"normal":"#a0ddc7","benign":"#a9c9ee","malignant":"#e9b2c6"}

BASE="""
@font-face{font-family:Manrope;src:url('assets/fonts/Manrope.woff2') format('woff2');font-weight:200 800;font-display:block}
*{box-sizing:border-box}#root{position:absolute;inset:0;color:#edf4f1;font-family:Manrope,sans-serif;background:#101416;overflow:hidden}
.bg{position:absolute;inset:0;background:#101416}.body{position:absolute;inset:0}
h1,h2,h3,p,figure{margin:0}h1{font-weight:650;letter-spacing:-.045em;line-height:1.1}h2{font-weight:600;letter-spacing:-.025em}
.footer{position:absolute;left:120px;right:120px;top:985px;border-top:1px solid #35443f;padding-top:18px;font-size:28px;color:#b9cdc4;display:flex;justify-content:space-between;gap:30px;line-height:1.3}
.footer span{display:block}.muted{color:#aec3bb}.line{position:absolute;background:#34433e;height:1px}.light{background:#e8f0e9;color:#172b22}.light .muted{color:#52685e}
.counter{font-size:28px;color:#b9cdc4;letter-spacing:.04em}.image-stage{position:absolute;background:#050707;overflow:hidden}
.image-stage img,.image-stage svg{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.label{font-size:28px;letter-spacing:.06em;font-weight:600}.copy{font-size:32px;line-height:1.5;letter-spacing:-.015em}
.tile{overflow:hidden;background:#050707;position:absolute}.tile img{width:100%;height:100%;object-fit:contain}
"""

def footer(tail="Public research data · Local inference"):
    return f'<div class="footer"><span>RESEARCH ONLY · NOT FOR CLINICAL DIAGNOSIS</span><span>{tail}</span></div>'

def scene(scene_id,duration,css,body,script,variables=None):
    values=html.escape(json.dumps(variables or []),quote=True)
    text=f'''<template>
<style>{BASE}\n{css}</style>
<div id="root" data-composition-id="{scene_id}" data-width="1920" data-height="1080" data-duration="{duration}" data-composition-variables="{values}">
<div class="bg"></div><div class="body">{body}</div>
</div>
<script>
const tl=gsap.timeline({{paused:true}});
{script}
window.__timelines["{scene_id}"]=tl;
</script>
</template>'''
    (PROJECT/"compositions"/f"{scene_id}.html").write_text(text,encoding="utf-8")

def build():
    d=json.loads((PROJECT/"cases.json").read_text());cases=d["cases"]
    (PROJECT/"compositions").mkdir(exist_ok=True)
    hosts=[]
    def host(s,start,duration):
        hosts.append(f'<div id="{s}" class="clip" data-composition-id="{s}" data-composition-src="compositions/{s}.html" data-start="{start}" data-duration="{duration}" data-track-index="1" data-track-kind="graphics" data-width="1920" data-height="1080"></div>')
    # First frame is already a useful, true photograph-led poster.
    tiles="".join(f'<div class="tile opener-tile" style="left:{1020+(i%3)*240}px;top:{135+(i//3)*190}px;width:225px;height:172px"><img id="intro-image-{i}" class="clip" data-start="0" data-duration="8" src="{c["image"]}" alt="BUSI {c["sample_id"]}"/></div>' for i,c in enumerate(cases))
    body=f'''<h1 id="intro-title" style="position:absolute;left:120px;top:150px;width:825px;font-size:90px;line-height:1.12">12 real<br/>ultrasound scans</h1>
<p id="intro-categories" class="copy" style="position:absolute;left:124px;top:430px;width:790px;font-size:43px;line-height:1.6"><span style="color:{COLORS['normal']}">Normal</span> · <span style="color:{COLORS['benign']}">Benign</span> · <span style="color:{COLORS['malignant']}">Malignant</span></p>
<p id="intro-truth" class="copy muted" style="position:absolute;left:124px;top:550px;width:750px">Real public images.<br/>Actual saved model outputs.</p>
<p id="intro-count" class="copy" style="position:absolute;left:124px;top:730px;width:770px;color:#a0ddc7">Four source examples per category</p>
{tiles}{footer('BreastCancer AI · BUSI ultrasound')}'''
    script='''tl.fromTo('#intro-title',{x:-35},{x:0,duration:.5,ease:'power3.out'},0);
tl.fromTo('.opener-tile',{opacity:.35},{opacity:1,duration:.7,stagger:.13,ease:'power2.out'},.3);
tl.fromTo('#intro-truth',{opacity:0},{opacity:1,duration:.45},2.2);
tl.fromTo('#intro-count',{opacity:0},{opacity:1,duration:.45},4.1);'''
    scene("intro",8,"",body,script);host("intro",0,8)
    # A light explanatory spread distinguishes annotation from prediction.
    body='''<div style="position:absolute;inset:0;background:#e8f0e9"></div>
<h1 id="how-title" style="position:absolute;left:120px;top:125px;width:1650px;font-size:76px;color:#172b22">Read labels and outputs separately</h1>
<div id="how-source" style="position:absolute;left:125px;top:350px;width:780px;color:#172b22"><p class="label" style="color:#52685e">SOURCE ANNOTATION</p><h2 style="font-size:65px;margin-top:30px;line-height:1.35">Normal, benign<br/>or malignant</h2><p class="copy" style="margin-top:35px">The label supplied by the public dataset.</p></div>
<div style="position:absolute;left:960px;top:340px;width:1px;height:470px;background:#a5b9aa"></div>
<div id="how-model" style="position:absolute;left:1045px;top:350px;width:735px;color:#172b22"><p class="label" style="color:#52685e">SAVED CNN OUTPUT</p><h2 style="font-size:65px;margin-top:30px;line-height:1.35">Class scores<br/>and abstention</h2><p class="copy" style="margin-top:35px">An uncertain model does not issue a diagnosis.</p></div>
<p class="copy" style="position:absolute;left:125px;top:900px;color:#52685e">Calibrated class scores are not a patient’s cancer risk.</p>'''
    scene("how-to",6,"",body,"tl.fromTo('#how-source',{opacity:0,x:-24},{opacity:1,x:0,duration:.5,ease:'power3.out'},0);tl.fromTo('#how-model',{opacity:0,x:24},{opacity:1,x:0,duration:.5,ease:'power3.out'},.8);");host("how-to",8,6)
    # Case scenes preserve source pixels; contour overlays are actual source annotations.
    for c in cases:
        n=c["number"];sid=f"case-{n:02d}";color=COLORS[c["source_label"]]
        reference=''.join(f'<path d="{path}"/>' for path in c["reference_paths"])
        svg=f'<svg id="{sid}-reference" viewBox="0 0 {c["width"]} {c["height"]}" preserveAspectRatio="xMidYMid meet" aria-label="Reference annotation, not model detection" data-layout-ignore="true"><g fill="none" stroke="{color}" stroke-width="3.5">{reference}</g></svg>'
        reference_copy="Reference mask: empty" if not c["reference_paths"] else "Reference outline: dataset annotation"
        bars="".join(f'''<div class="score-row" style="top:{400+i*104}px"><span>{label.capitalize()}</span><strong>{100*c['calibrated_scores'][i]:.1f}%</strong><div class="score-track"><div class="score-fill" style="width:{100*c['calibrated_scores'][i]:.7f}%"></div></div></div>''' for i,label in enumerate(["benign","malignant","normal"]))
        decision="ABSTAINED" if c["abstain"] else c["calibrated_top_class"].upper()
        partition="Test split" if c["partition"]=="test" else "Validation split · used for calibration"
        css=f'''.score-row{{position:absolute;left:1050px;width:710px;font-size:32px;line-height:1.4;display:flex;justify-content:space-between}}.score-row strong{{font-weight:500;font-variant-numeric:tabular-nums}}.score-track{{position:absolute;left:0;right:0;top:55px;height:10px;background:#33423d}}.score-fill{{height:10px;background:#a0ddc7;transform-origin:left center;scale:var(--hf-grow,1) 1}}.reference-note{{color:{color}}}'''
        body=f'''<p class="counter" style="position:absolute;left:125px;top:80px">SCAN {n:02d} / 12 · PUBLIC ULTRASOUND</p>
<h1 id="{sid}-id" data-var-text="sample_id" style="position:absolute;left:125px;top:129px;font-size:58px">{c['sample_id']}</h1>
<div class="image-stage" style="left:120px;top:230px;width:820px;height:630px"><img id="{sid}-image" class="clip" data-start="0" data-duration="7" data-var-src="source_image" src="{c['image']}" alt="Actual public BUSI ultrasound {c['sample_id']}"/>{svg}</div>
<p id="{sid}-reference-note" class="reference-note" style="position:absolute;left:130px;top:871px;font-size:28px">{reference_copy}</p>
<p style="position:absolute;left:130px;top:923px;font-size:36px;line-height:1.3">Dataset label: <strong data-var-text="source_label" style="color:{color};font-weight:650">{c['source_label'].upper()}</strong></p>
<p class="label muted" style="position:absolute;left:1050px;top:130px">ACTUAL MODEL DECISION</p>
<h2 id="{sid}-decision" style="position:absolute;left:1045px;top:183px;font-size:72px;color:#eed09b">{decision}</h2>
<p id="{sid}-decision-note" class="copy muted" style="position:absolute;left:1050px;top:285px;width:720px">{'Insufficient model confidence' if c['abstain'] else 'Exploratory research output'}</p>
<p class="label muted" style="position:absolute;left:1050px;top:350px;font-size:28px">CALIBRATED CLASS SCORES</p>
<div id="{sid}-scores">{bars}</div>
<div id="{sid}-details" data-hold="true"><p class="copy muted" style="position:absolute;left:1050px;top:755px;width:710px">Raw top class: <span style="color:#edf4f1">{c['raw_top_class'].capitalize()}</span></p>
<p class="copy muted" style="position:absolute;left:1050px;top:817px;width:710px;font-size:28px">Class scores are not patient risk.</p>
<p style="position:absolute;left:1050px;top:896px;width:710px;font-size:28px;color:#b9cdc4">{partition}</p></div>
{footer('BreastNet-CNN · v'+c['model_version'])}'''
        variables=[{"id":"sample_id","type":"string","label":"Dataset sample ID","default":c['sample_id']},{"id":"source_label","type":"string","label":"Source dataset label","default":c['source_label'].upper()},{"id":"source_image","type":"string","label":"Approved public source image","default":c['image']}]
        script=f'''tl.fromTo('#{sid}-id',{{x:22}},{{x:0,duration:.35,ease:'power3.out'}},0);
tl.fromTo('#{sid}-decision',{{opacity:0}},{{opacity:1,duration:.35}},.65);
tl.fromTo('#{sid}-decision-note',{{opacity:0}},{{opacity:1,duration:.3}},.9);
tl.fromTo('#{sid}-scores',{{'--hf-grow':0}},{{'--hf-grow':1,duration:1.2,ease:'power3.out'}},1.2);
tl.fromTo('#{sid}-reference',{{opacity:0}},{{opacity:1,duration:.4}},3.4);
tl.fromTo('#{sid}-reference-note',{{opacity:0}},{{opacity:1,duration:.3}},3.4);'''
        scene(sid,7,css,body,script,variables);host(sid,14+(n-1)*7,7)
    tiles="".join(f'''<div class="summary-tile" style="left:{950+(i%4)*205}px;top:{175+(i//4)*236}px"><img id="summary-image-{i}" class="clip" data-start="0" data-duration="12" src="{c['image']}" alt="Review {c['sample_id']}"/><p style="color:{COLORS[c['source_label']]}">{c['source_label'].capitalize()}</p></div>''' for i,c in enumerate(cases))
    body=f'''<h1 style="position:absolute;left:120px;top:140px;width:760px;font-size:86px;line-height:1.18">Twelve scans.<br/>Honest uncertainty.</h1>
<p id="summary-count" style="position:absolute;left:125px;top:425px;font-size:60px;font-weight:650;color:#eed09b">{d['abstentions']} / 12 abstained</p>
<p class="copy muted" style="position:absolute;left:125px;top:535px;width:720px">Four normal, four benign,<br/>four malignant source labels.</p>
<p id="summary-boundary" class="copy" data-hold="true" style="position:absolute;left:125px;top:700px;width:700px">This is a curated demonstration,<br/>not a performance evaluation.</p>
{tiles}{footer('11 test scans · 1 calibration-validation scan')}'''
    css='.summary-tile{position:absolute;width:190px;height:220px;background:#050707;overflow:hidden}.summary-tile img{width:190px;height:165px;object-fit:contain}.summary-tile p{position:absolute;left:10px;top:178px;font-size:28px;line-height:1.2}'
    script="tl.fromTo('.summary-tile',{opacity:.3},{opacity:1,duration:.4,stagger:.12},0);tl.fromTo('#summary-count',{opacity:0},{opacity:1,duration:.5},2.5);tl.fromTo('#summary-boundary',{opacity:0},{opacity:1,duration:.4},5.5);"
    scene("summary",12,css,body,script);host("summary",98,12)
    body=f'''<h1 style="position:absolute;left:120px;top:135px;width:1650px;font-size:88px">A source label is not<br/>a validated AI diagnosis</h1>
<div id="closing-source" style="position:absolute;left:125px;top:420px;width:1650px"><p class="copy">Images: BUSI public research dataset · MedOtter mirror</p><p class="copy muted" style="margin-top:16px;font-size:28px">huggingface.co/datasets/MedOtter/BUSI · CC BY 4.0 declared by mirror</p><p class="copy muted" style="margin-top:16px;font-size:28px">Al-Dhabyani et al. · Data in Brief · doi.org/10.1016/j.dib.2019.104863</p></div>
<div id="closing-model" style="position:absolute;left:125px;top:635px;width:1650px"><p class="copy">Model: BreastNet-CNN · Three-epoch development run</p><p class="copy muted" style="margin-top:16px">Patient identifiers unavailable. Patient independence is not verified.</p></div>
<h2 id="closing-warning" data-hold="true" style="position:absolute;left:125px;top:830px;width:1650px;font-size:46px;color:#a0ddc7;line-height:1.35">FOR RESEARCH AND EDUCATIONAL USE ONLY<br/>NOT FOR CLINICAL DIAGNOSIS</h2>'''
    script="tl.fromTo('#closing-source',{opacity:0},{opacity:1,duration:.4},.2);tl.fromTo('#closing-model',{opacity:0},{opacity:1,duration:.4},2.3);tl.fromTo('#closing-warning',{opacity:0},{opacity:1,duration:.5},4.5);"
    scene("closing",10,"",body,script);host("closing",110,10)
    main='''<!doctype html><html lang="en" data-composition-variables='[{"id":"video_title","type":"string","label":"Project title","default":"BreastCancer AI — 12 real ultrasound scans"}]'><head><meta charset="UTF-8"/><meta name="viewport" content="width=1920,height=1080"/><title>BreastCancer AI · Public ultrasound research demo</title><script src="assets/vendor/gsap.min.js"></script><style>html,body{margin:0;padding:0;width:1920px;height:1080px;background:#101416;overflow:hidden}*{box-sizing:border-box}#root{position:relative;width:1920px;height:1080px}.clip{position:absolute;inset:0}</style></head><body><div id="root" data-composition-id="main" data-start="0" data-duration="120" data-fps="30" data-width="1920" data-height="1080">'''+"\n".join(hosts)+'''</div><script>window.__timelines=window.__timelines||{};const mainTimeline=gsap.timeline({paused:true});mainTimeline.to({progress:0},{progress:1,duration:120,ease:'none'},0);window.__timelines.main=mainTimeline;</script></body></html>'''
    (PROJECT/"index.html").write_text(main,encoding="utf-8")
    print(f"Authored {len(hosts)} editable scene compositions; 120 seconds / 3600 frames")

if __name__=="__main__":build()

