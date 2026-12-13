from pathlib import Path
import json,re
root=Path('out')
names=['encoder','complete','embedding','block','expanded','attention','head','rope','swiglu','logits','sae-input','sae','sae-output']
pages={k:(root/(k+'.html')).read_text() for k in names}
js={k.name:k.read_text() for k in root.glob('*.js')}
def esc(o):return json.dumps(o).replace('<',r'\u003c')
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ESM C 6B · Circuits</title>
<style>*{box-sizing:border-box}body{color-scheme:dark;background:#1e1e1e;color:#dedede;font:14px system-ui;margin:0;height:100dvh;display:flex;flex-direction:column}body.light{color-scheme:light;background:#fff;color:#222}header,footer{display:flex;align-items:center;gap:8px;padding:12px 16px;flex-wrap:wrap}header{border-bottom:1px solid #8885}footer{border-top:1px solid #8885;font-size:13px;line-height:1.45}button,select{font:inherit;color:inherit;background:transparent;border:1px solid #8887;border-radius:6px;padding:6px 10px;cursor:pointer}select{max-width:100%;background:Canvas}button:hover{background:#8883}b{margin-right:10px}iframe{width:100%;border:none;flex:1;min-height:0}small{font-size:12px;margin-left:auto}a{color:inherit}dialog{max-width:min(640px,93vw);line-height:1.6;border:1px solid #8885;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 monospace}button:focus-visible,select:focus-visible{outline:2px solid #bc9a51}@media(max-width:640px){header,footer{gap:5px;padding:7px}select{width:100%}footer{font-size:12px}button{padding:4px 8px}}</style>
<header><b>ESM C 6B</b><select id="list" aria-label="Diagram"></select><button id="prev" aria-label="Previous">‹</button><button id="next" aria-label="Next">›</button><small id="pct"></small><button id="minus" aria-label="Zoom out">−</button><button id="fit">Fit</button><button id="plus" aria-label="Zoom in">+</button><button id="theme">Light</button><button id="info">Guide</button></header>
<iframe id="frame" title="Interactive neural circuit"></iframe>
<footer id="caption"></footer>
<dialog id="guide"><button onclick="this.parentNode.close()" style="float:right">Close</button><h2>Reading the circuits</h2>
<p>Read left to right. Each wire is a tensor axis. Dashed lines separate tensors. A wire passing through an operation marks an axis over which the operation is broadcast. A wire ending there is consumed. Braces count consecutive blocks with different parameters.</p>
<p>Hover an operation to inspect it. Select a yellow box to open its diagram. Click a legend row to lock its axes. Drag to pan, use + or − to zoom and 0 to fit. Browser Back retraces your path.</p>
<p>The batch axis is implicit. The complete view follows a layer-60 state SAE with k = 64 and 16,384 features. The two upper outputs are token logits and final representations. The lower outputs are SAE features and the standalone reconstruction loss. The registered encoder exposes only the features from that pair.</p>
<p>The diagrams describe the native padded forward path. Separate Q, K, V and gate/up matrices show slices of packed projections. The attention mask is implicit in M. The source uses two distinct pre-normalizations with offsets, and scale-only query, key and final normalization.</p>
<p><a href="https://github.com/Biohub/esm/tree/0e49787c701f63416d39b0007a2ee4269e740620/esm/models/esmc" target="_blank">Biohub source</a> · <a href="https://huggingface.co/biohub/ESMC-6B/blob/17c95870d5a8f28aca5b01978d2a3a56af567dda/config.json" target="_blank">6B configuration</a> · <a href="https://rfd4-proteina.org/latest/architecture/index.html" target="_blank">RFD4-Proteina reference</a></p><details><summary>Renderer credits and licenses</summary><pre id="credits"></pre></details></dialog>
<script>
const pages=PAGES, scripts=SCRIPTS, keys=Object.keys(pages)
const captions=CAPTIONS
const $=id=>document.getElementById(id), frame=$('frame'), list=$('list')
$('credits').textContent=CREDITS
keys.forEach((k,i)=>list.add(new Option(String(i+1).padStart(2,'0')+'   '+pages[k].match(/<title>(.*?) ·/)[1],k)))
let light=false
function send(type,args={}){frame.contentWindow.postMessage({type:'ncd:'+type,...args},'*')}
function load(){
 let key=keys.includes(location.hash.slice(1))?location.hash.slice(1):'encoder'
 list.value=key
 $('caption').textContent=captions[list.selectedIndex]
 $('pct').textContent=''
 let doc=pages[key].replace(/<script src="([^"]+)"><\\/script>/g,(_,s)=>'<script>'+scripts[s].replaceAll('</scr'+'ipt','<\\\\/script')+'<\\/script>')
 if(light)doc=doc.replace('"darkMode": true','"darkMode": false')
 frame.srcdoc=doc
}
onhashchange=load
list.onchange=()=>location.hash=list.value
$('prev').onclick=()=>location.hash=keys[(list.selectedIndex+keys.length-1)%keys.length]
$('next').onclick=()=>location.hash=keys[(list.selectedIndex+1)%keys.length]
$('fit').onclick=()=>send('zoom',{fit:true})
$('plus').onclick=()=>send('zoom',{step:1})
$('minus').onclick=()=>send('zoom',{step:-1})
$('info').onclick=()=>$('guide').showModal()
$('theme').onclick=()=>{light=!light;document.body.classList.toggle('light',light);$('theme').textContent=light?'Dark':'Light';send('set-theme',{theme:light?'light':'dark'})}
onmessage=e=>{if(e.source!==frame.contentWindow)return
 if(e.data?.type==='ncd:state')$('pct').textContent=Math.round(100*e.data.scale)+'%'
 if(e.data?.type==='ncd:navigate'){const k=new URL(e.data.href).pathname.split('/').pop().split('.')[0];if(keys.includes(k))location.hash=k}}
load()
</script></html>"""
captions=['The first 60 blocks feed both the SAE and the remaining 20 blocks. Choose 02 for the complete circuit.','Drag to follow block 60 from QKV to both readouts. Click a legend row to trace an axis.','The tokenizer adds CLS and EOS. Its 33 named symbols use a 64-row table. The default mask excludes padding ID 1.','Both updates divide by s = √(80/36) before addition. The MLP reads the updated state.','Two residual branches in sequence. The attention core A expands into the score and value contractions.','Q and K are normalized over 2,560 channels before splitting into 40 heads of width 64. V bypasses rotation.','x indexes queries and y indexes keys. M excludes invalid keys. Softmax runs over y, then attention contracts y against V.','For pair j, rotate channels j and j + 32 by p · 10000^(−2j/64). Q and K use the same rule.','The fused projection has 13,824 outputs. SiLU gates the first half before multiplication by the second half.','Separate biased dense layers surround GELU and LayerNorm. The 64 outputs are logits.','Choose one path per SAE. The mlp release reads adjacent-state differences. Layer 0 uses the embedding directly.','TopK returns values and indices. The sparse code feeds both the feature readout and the reconstruction branch.','By default the detached code goes straight to COO. The middle group runs only when normalize_sae is enabled.']
credits='Using the RFD4-Proteina diagram shell with adapted local links and zoom range. The tsncd bundle is unchanged.\\n'+(root/'RFD4-LICENSE.txt').read_text()+(root/'THIRD_PARTY_NOTICES.txt').read_text()
(root/'index.html').write_text(html.replace('CAPTIONS',esc(captions)).replace('CREDITS',esc(credits)).replace('PAGES',esc(pages)).replace('SCRIPTS',esc(js)))
Path('order.json').write_text(json.dumps(names))
