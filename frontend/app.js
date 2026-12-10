const $=id=>document.getElementById(id);
function inferApiUrl(){
  const {hostname,protocol,origin}=window.location;
  if(hostname.endsWith('.app.github.dev')&&/-8000\.app\.github\.dev$/.test(hostname))return origin;
  if(hostname.endsWith('.app.github.dev')&&/-8080\.app\.github\.dev$/.test(hostname))return protocol+'//'+hostname.replace(/-8080(?=\.app\.github\.dev$)/,'-8000');
  if(hostname==='localhost'||hostname==='127.0.0.1')return protocol+'//'+hostname+':8000';
  return origin;
}
let api=inferApiUrl(),activeRun=null,poll=null,losses=[],lastModel=null;
$('api-url').value=api;
async function request(path,options={}){let res;try{res=await fetch(api+path,options)}catch(e){throw new Error('Cannot reach backend at '+api+'. Check that Codespaces port 8000 is running. '+e.message)}const data=await res.json().catch(()=>({detail:res.statusText}));if(!res.ok)throw new Error(data.detail||('HTTP '+res.status+' from backend'));return data}
function setConnection(ok,msg){$('connection').textContent=msg;$('header-state').textContent=ok?'Backend connected':'Backend offline';document.querySelector('.status-chip .live-indicator').style.background=ok?'#82edc0':'#f17c8a'}
async function connect(){api=$('api-url').value.trim().replace(/\/$/,'');try{const h=await request('/api/health');setConnection(true,'Connected · '+String(h.device).toUpperCase());$('device-label').textContent=String(h.device).toUpperCase();$('chart-device').textContent=String(h.device).toUpperCase();await refresh()}catch(e){setConnection(false,e.message);$('network').innerHTML='<div class="network-loading">Backend unavailable · '+esc(e.message)+'</div>'}}
async function refresh(){
  const d=await request('/api/datasets');$('doc-count').textContent=d.count;$('char-count').textContent=Number(d.characters).toLocaleString();$('source-count').textContent=d.count+' SOURCE'+(d.count===1?'':'S');renderDocs(d.documents);
  const m=await request('/api/model');lastModel=m;$('param-count').textContent=m.trained?Number(m.parameters).toLocaleString():'—';$('model-state').textContent=m.trained?'Checkpoint · epoch '+m.epoch:'Architecture initialized · no checkpoint';renderNetwork(m);
  const rs=await request('/api/runs');if(rs.runs.length){const r=rs.runs[rs.runs.length-1];activeRun=r.id;applyRun(r);if(['running','queued'].includes(r.status)){setRunControls(true);beginPolling()}else{setRunControls(false)}}
}
function renderDocs(docs){$('documents').innerHTML=docs.length?docs.map(d=>'<tr><td>'+esc(d.filename)+'</td><td>'+Number(d.characters).toLocaleString()+'</td><td>'+new Date(d.created_at).toLocaleDateString()+'</td><td>'+esc(String(d.sha256).slice(0,12))+'…</td></tr>').join(''):'<tr><td colspan="4" class="empty">No documents ingested yet.</td></tr>'}
function parseWidth(shape){const m=String(shape||'').match(/(\d+)\s*[→x×]/);return m?Number(m[1]):null}
function parseVocab(layers){const s=String(layers?.[0]?.shape||'');const m=s.match(/^\s*(\d+)/);return m?Number(m[1]):null}
function parseHidden(layers){const s=String(layers?.[1]?.shape||'');const m=s.match(/[→]\s*(\d+)/);return m?Number(m[1]):null}
function renderNetwork(model){
  const layers=model.layers||[],vocab=model.vocab_size||parseVocab(layers),hidden=parseHidden(layers);
  $('architecture-state').textContent=model.trained?'CHECKPOINT LOADED':'MODEL CONFIGURATION';
  $('vocab-label').textContent=vocab?vocab.toLocaleString()+' tokens':'—';$('hidden-label').textContent=hidden?hidden+' units':'—';$('trained-epoch').textContent=model.trained?model.epoch:'Not saved';
  $('topology-label').textContent=layers.map(l=>l.type).join(' → ')||'Awaiting model definition';
  if(!layers.length){$('network').innerHTML='<div class="network-loading">The backend has not reported a model architecture.</div>';return}
  const count=layers.length,cols=layers.map((l,i)=>({x:95+i*(810/Math.max(1,count-1)),name:l.name,type:l.type,shape:l.shape}));
  const ns=cols.map((c,i)=>{let n=c.type==='GRU'?9:(i===0?7:(i===count-1?7:6));return Array.from({length:n},(_,j)=>({x:c.x,y:78+j*(150/(n-1))}))});
  let svg='<svg viewBox="0 0 1000 290" role="img" aria-label="Neural network architecture diagram">';
  svg+='<defs><filter id="glow"><feGaussianBlur stdDeviation="3" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter><linearGradient id="edge" x1="0" x2="1"><stop stop-color="#68c9ed" stop-opacity=".42"/><stop offset="1" stop-color="#82edc0" stop-opacity=".34"/></linearGradient></defs>';
  for(let i=0;i<ns.length-1;i++){for(let a=0;a<ns[i].length;a++){for(let b=0;b<ns[i+1].length;b++){if((a*3+b*5+i)%3!==0)continue;const p=ns[i][a],q=ns[i+1][b];svg+='<line data-edge="'+i+'-'+a+'-'+b+'" x1="'+p.x+'" y1="'+p.y+'" x2="'+q.x+'" y2="'+q.y+'" stroke="url(#edge)" stroke-width="1.2" opacity=".42"/>'}}}
  ns.forEach((nodes,i)=>{const color=i===0?'#68c9ed':(i===count-1?'#82edc0':'#a99aff');nodes.forEach((p,j)=>{svg+='<circle data-node="'+i+'-'+j+'" cx="'+p.x+'" cy="'+p.y+'" r="5.2" fill="#101a27" stroke="'+color+'" stroke-width="1.7" filter="url(#glow)"/>'});if(cols[i].type==='GRU'){const x=cols[i].x;svg+='<path d="M '+(x-15)+' 66 C '+(x-62)+' 5, '+(x+62)+' 5, '+(x+15)+' 66" fill="none" stroke="#a99aff" stroke-width="1.5" stroke-dasharray="4 4"/><path d="M '+(x+10)+' 61 l5 7 5 -7" fill="none" stroke="#a99aff" stroke-width="1.5"/>'}});
  cols.forEach((c,i)=>{const color=i===0?'#68c9ed':(i===count-1?'#82edc0':'#a99aff');svg+='<text x="'+c.x+'" y="251" text-anchor="middle" fill="#dce7f2" font-size="12" font-family="DM Sans, sans-serif" font-weight="600">'+esc(c.type)+'</text><text x="'+c.x+'" y="268" text-anchor="middle" fill="#8194a9" font-size="10" font-family="DM Mono, monospace">'+esc(c.shape)+'</text><circle cx="'+c.x+'" cy="52" r="2.5" fill="'+color+'"/>'});
  svg+='</svg>';$('network').innerHTML=svg;
  $('layer-details').innerHTML=layers.map((l,i)=>'<div class="layer-card"><b>'+esc(l.name)+'</b><small>'+esc(l.type)+' · '+esc(l.shape)+'</small><em>STAGE 0'+(i+1)+'</em></div>').join('');
}
function renderLiveTrace(trace){
  if(!trace||!Array.isArray(trace.layers))return;
  const svg=$('network').querySelector('svg');if(!svg)return;
  trace.layers.forEach((layer,i)=>(layer.values||[]).forEach((value,j)=>{
    const node=svg.querySelector('[data-node="'+i+'-'+j+'"]');if(!node)return;
    const mag=Math.min(1,Math.abs(Number(value)||0));
    node.setAttribute('r',(4.5+mag*5.5).toFixed(2));
    node.setAttribute('fill-opacity',(0.25+mag*.75).toFixed(2));
    node.setAttribute('stroke-width',(1.2+mag*2.4).toFixed(2));
  }));
  svg.querySelectorAll('[data-edge]').forEach(edge=>{edge.setAttribute('opacity','.16');edge.setAttribute('stroke-width','1')});
  trace.layers.slice(0,-1).forEach((layer,i)=>(layer.values||[]).forEach((value,j)=>(trace.layers[i+1].values||[]).forEach((target,k)=>{
    const edge=svg.querySelector('[data-edge="'+i+'-'+j+'-'+k+'"]');
    if(edge){const strength=Math.min(1,(Math.abs(Number(value)||0)+Math.abs(Number(target)||0))/2);edge.setAttribute('opacity',(0.12+strength*.78).toFixed(2));edge.setAttribute('stroke-width',(0.7+strength*2.1).toFixed(2))}
  })));
  $('flow-status').textContent='LIVE · STEP '+(trace.step||'—')+' / '+(trace.steps_per_epoch||'—');
  $('flow-loss').textContent=trace.loss==null?'—':Number(trace.loss).toFixed(4);
  $('flow-prediction').textContent=trace.predicted_token_id??'—';
  $('flow-input').textContent=(trace.input_token_ids||[]).join(' · ');
  $('flow-activation').textContent=trace.layers.map(l=>l.name+': '+Number(l.mean_abs||0).toFixed(3)).join(' | ');
}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function upload(file){if(!api)throw new Error('Backend URL is missing.');$('connection').textContent='Uploading '+file.name+' ('+(file.size/1048576).toFixed(1)+' MiB)…';let result;if(file.size>8*1024*1024||file.name.toLowerCase().endsWith('.pdf')){const session=await request('/api/uploads/init',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:file.name,size:file.size})});const chunkSize=session.chunk_bytes;for(let offset=0;offset<file.size;offset+=chunkSize){const chunk=file.slice(offset,Math.min(file.size,offset+chunkSize));await request('/api/uploads/'+session.upload_id+'/chunk?offset='+offset,{method:'PUT',headers:{'Content-Type':'application/octet-stream'},body:chunk});const pct=Math.min(100,Math.round((offset+chunk.size)/file.size*100));$('connection').textContent='Uploading '+file.name+' · '+pct+'%';}result=await request('/api/uploads/'+session.upload_id+'/complete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:file.name,size:file.size})});}else{const fd=new FormData();fd.append('file',file);result=await request('/api/upload',{method:'POST',body:fd});}const box=document.createElement('div');box.className='preview';box.innerHTML='<b>'+esc(result.document.filename)+' · '+Number(result.document.characters).toLocaleString()+' characters extracted</b><pre></pre>';box.querySelector('pre').textContent=result.preview+(result.truncated?'\n… preview truncated; full extracted text stored in corpus.':'');$('upload-results').prepend(box);await refresh()}
$('connect').onclick=connect;$('choose-files').onclick=()=>$('file-input').click();
async function processFiles(files){let added=0;for(const f of files){try{await upload(f);added++}catch(err){alert(f.name+': '+err.message)}}if(added&&$('auto-train').checked)await startTraining()}
$('file-input').onchange=async e=>{await processFiles(Array.from(e.target.files));e.target.value=''};
const dz=$('dropzone');
['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('dragover')}));
['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('dragover')}));
dz.addEventListener('drop',e=>processFiles(Array.from(e.dataTransfer.files)));
function setRunControls(running){$('start-training').disabled=running;$('stop-training').disabled=!running;$('console-state').textContent=running?'RUNNING':'IDLE'}
async function startTraining(){try{const d=await request('/api/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({epochs:+$('epochs').value,sequence_length:+$('seq-len').value,hidden_size:+$('hidden').value,learning_rate:+$('lr').value,resume:$('resume').checked})});activeRun=d.run_id;losses=[];setRunControls(true);$('run-message').textContent='Training queued…';beginPolling();await pollRun()}catch(e){$('run-message').textContent=e.message}}
function beginPolling(){if(poll)clearInterval(poll);poll=setInterval(pollRun,1500)}
$('start-training').onclick=startTraining;
$('stop-training').onclick=async()=>{if(activeRun){try{await request('/api/runs/'+activeRun+'/stop',{method:'POST'});$('run-message').textContent='Stop requested…'}catch(e){$('run-message').textContent=e.message}}};
async function pollRun(){if(!activeRun)return;try{const r=await request('/api/runs/'+activeRun);applyRun(r);if(['completed','failed','stopped'].includes(r.status)){if(poll)clearInterval(poll);poll=null;setRunControls(false);try{const m=await request('/api/model');lastModel=m;$('param-count').textContent=m.trained?Number(m.parameters).toLocaleString():'—';$('model-state').textContent=m.trained?'Checkpoint · epoch '+m.epoch:'No checkpoint yet';renderNetwork(m)}catch{} }}catch(e){$('run-message').textContent=e.message}}
function applyRun(r){const status=String(r.status||'unknown').toUpperCase();if(r.trace)renderLiveTrace(r.trace);$('run-message').textContent=status+(r.error?' · '+r.error:r.message?' · '+r.message:'');$('run-status').textContent=status;$('console-state').textContent=status;$('epoch-label').textContent=r.epoch||0;$('current-loss').textContent=r.loss==null?'—':Number(r.loss).toFixed(4);if(Array.isArray(r.history)){losses=r.history;drawChart(losses)}if(r.device){$('device-label').textContent=String(r.device).toUpperCase();$('chart-device').textContent=String(r.device).toUpperCase()}$('run-id').textContent='RUN '+r.id;$('telemetry-label').textContent=(r.history?.length||0)+' EPOCH SAMPLES';const target=Number($('epochs').value)||10;$('run-progress').style.width=Math.min(100,((Number(r.epoch)||0)/target)*100)+'%'}
function drawChart(data){const c=$('loss-chart'),ctx=c.getContext('2d'),ratio=window.devicePixelRatio||1,w=Math.max(320,c.clientWidth),h=190;c.width=Math.round(w*ratio);c.height=Math.round(h*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);$('chart-empty').style.display=data.length?'none':'block';$('chart-range').textContent=data.length?data.length+' epochs · '+Math.min(...data).toFixed(4)+'–'+Math.max(...data).toFixed(4):'Awaiting samples';if(!data.length)return;const min=Math.min(...data),max=Math.max(...data),range=max-min||Math.max(.01,Math.abs(max)*.05),pad=26;ctx.strokeStyle='#263646';ctx.lineWidth=1;ctx.font='9px DM Mono';ctx.fillStyle='#6f8297';for(let i=0;i<4;i++){const y=pad+i*(h-2*pad)/3;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-pad,y);ctx.stroke()}ctx.strokeStyle='#82edc0';ctx.lineWidth=2;ctx.beginPath();data.forEach((v,i)=>{const x=pad+i*(w-2*pad)/Math.max(1,data.length-1),y=pad+(max-v)*(h-2*pad)/range;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke();data.forEach((v,i)=>{const x=pad+i*(w-2*pad)/Math.max(1,data.length-1),y=pad+(max-v)*(h-2*pad)/range;ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fillStyle='#82edc0';ctx.fill()})}
window.addEventListener('resize',()=>drawChart(losses));
/* Chat */
const chatMessages=[];
function chatAdd(role,text,meta){const log=$('chat-log');log.querySelector('.chat-empty')?.remove();const el=document.createElement('div');el.className='chat-msg chat-'+role;const b=document.createElement('div');b.className='chat-bubble';b.textContent=text;el.appendChild(b);if(meta){const m=document.createElement('small');m.textContent=meta;el.appendChild(m)}log.appendChild(el);log.scrollTop=log.scrollHeight;return el}
async function sendChat(){
  const input=$('chat-input'),text=input.value.trim();if(!text)return;
  input.value='';$('chat-send').disabled=true;chatAdd('user',text);
  const history=$('chat-history').checked?chatMessages.slice(-12):[];
  const payload={messages:[...history,{role:'user',content:text}],temperature:Number($('chat-temp').value)||0.7,top_k:Math.max(0,Math.round(Number($('chat-topk').value)||0)),max_new_tokens:Math.min(1000,Math.max(1,Math.round(Number($('chat-max').value)||300)))};
  const pending=chatAdd('assistant','…','sampling');
  try{
    const r=await request('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(payload)});
    const reply=r.reply||'(empty reply)';chatMessages.push({role:'user',content:text},{role:'assistant',content:r.reply||''});
    pending.querySelector('.chat-bubble').textContent=reply;
    pending.querySelector('small').textContent='epoch '+r.epoch+(r.finished?'':' · stopped at character limit')+(r.dropped_prompt_characters?' · '+r.dropped_prompt_characters+' prompt characters outside the model alphabet were dropped':'');
    $('chat-model').textContent='CHECKPOINT · EPOCH '+r.epoch;
  }catch(e){pending.classList.add('chat-error');pending.querySelector('.chat-bubble').textContent=e.message;pending.querySelector('small').textContent='error'}
  finally{$('chat-send').disabled=false;input.focus();$('chat-log').scrollTop=$('chat-log').scrollHeight}
}
$('chat-form').addEventListener('submit',e=>{e.preventDefault();sendChat()});
$('chat-input').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendChat()}});
$('chat-clear').addEventListener('click',()=>{chatMessages.length=0;$('chat-log').innerHTML='<div class="chat-empty">Send a message to sample from the latest checkpoint.</div>'});

connect();
