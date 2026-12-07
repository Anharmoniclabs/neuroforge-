const $=id=>document.getElementById(id);
function inferApiUrl(){
  const host=window.location.hostname;
  if(host.endsWith('.app.github.dev')) return window.location.protocol+'//'+host.replace(/-8080(?=\.app\.github\.dev$)/,'-8000');
  if(host==='localhost'||host==='127.0.0.1') return window.location.protocol+'//'+host.replace(/:\d+$/,'')+':8000';
  return 'http://127.0.0.1:8000';
}
let api=inferApiUrl(),activeRun=null,poll=null,losses=[];
$('api-url').value=api;
async function request(path,options={}){const res=await fetch(api+path,options);const data=await res.json().catch(()=>({detail:res.statusText}));if(!res.ok)throw new Error(data.detail||'Request failed');return data}
function setConnection(ok,msg){$('connection').textContent=msg;$('header-state').textContent=ok?'Backend connected':'Backend offline';document.querySelector('.header-status .dot').style.background=ok?'#8de0b2':'#d18b69'}
async function connect(){api=$('api-url').value.trim().replace(/\/$/,'');try{const h=await request('/api/health');setConnection(true,'Connected · '+h.device.toUpperCase());$('device-label').textContent='Device '+h.device.toUpperCase();await refresh()}catch(e){setConnection(false,e.message)}}
async function refresh(){const d=await request('/api/datasets');$('doc-count').textContent=d.count;$('char-count').textContent=d.characters.toLocaleString();renderDocs(d.documents);const m=await request('/api/model');$('param-count').textContent=m.trained?m.parameters.toLocaleString():'—';$('model-state').textContent=m.trained?'Checkpoint · epoch '+m.epoch:'No checkpoint yet';renderNetwork(m);const rs=await request('/api/runs');if(rs.runs.length){const r=rs.runs[rs.runs.length-1];if(r.id===activeRun||!activeRun){activeRun=r.id;applyRun(r)}}}
function renderDocs(docs){$('documents').innerHTML=docs.length?docs.map(d=>'<tr><td>'+esc(d.filename)+'</td><td>'+d.characters.toLocaleString()+'</td><td>'+new Date(d.created_at).toLocaleDateString()+'</td><td>'+d.sha256.slice(0,12)+'…</td></tr>').join(''):'<tr><td colspan="4" class="empty">No documents ingested yet.</td></tr>'}
function renderNetwork(m){$('network').innerHTML=m.layers.map(l=>'<div class="layer"><div><b>'+esc(l.name)+'</b><div style="color:#718093;font-size:10px;margin-top:4px">'+esc(l.type)+'</div></div><span>'+esc(l.shape)+'</span></div>').join('')}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function upload(file){const fd=new FormData();fd.append('file',file);const result=await request('/api/upload',{method:'POST',body:fd});const box=document.createElement('div');box.className='preview';box.innerHTML='<b>'+esc(result.document.filename)+' · '+result.document.characters.toLocaleString()+' characters extracted</b><pre></pre>';box.querySelector('pre').textContent=result.preview+(result.truncated?'\n… preview truncated; full text stored in corpus.':'');$('upload-results').prepend(box);await refresh()}
$('connect').onclick=connect;
$('choose-files').onclick=()=>$('file-input').click();
$('file-input').onchange=async e=>{let added=0;for(const f of e.target.files){try{await upload(f);added++}catch(err){alert(f.name+': '+err.message)}}e.target.value='';if(added&&$('auto-train').checked)startTraining()};
const dz=$('dropzone');
['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.style.borderColor='#8de0b2'}));
['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.style.borderColor=''}));
dz.addEventListener('drop',async e=>{let added=0;for(const f of e.dataTransfer.files){try{await upload(f);added++}catch(err){alert(f.name+': '+err.message)}}if(added&&$('auto-train').checked)startTraining()});
async function startTraining(){try{const d=await request('/api/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({epochs:+$('epochs').value,sequence_length:+$('seq-len').value,hidden_size:+$('hidden').value,learning_rate:+$('lr').value,resume:$('resume').checked})});activeRun=d.run_id;losses=[];$('run-id').textContent='Run '+d.run_id;$('run-message').textContent='Training queued…';$('start-training').disabled=true;$('stop-training').disabled=false;if(poll)clearInterval(poll);poll=setInterval(pollRun,1500);await pollRun()}catch(e){$('run-message').textContent=e.message}}
$('start-training').onclick=startTraining;
$('stop-training').onclick=async()=>{if(activeRun)await request('/api/runs/'+activeRun+'/stop',{method:'POST'});$('run-message').textContent='Stop requested…'};
async function pollRun(){if(!activeRun)return;try{const r=await request('/api/runs/'+activeRun);applyRun(r);if(['completed','failed','stopped'].includes(r.status)){clearInterval(poll);poll=null;$('start-training').disabled=false;$('stop-training').disabled=true;await refresh()}}catch(e){$('run-message').textContent=e.message}}
function applyRun(r){$('run-message').textContent=r.status.toUpperCase()+(r.error?' · '+r.error:r.message?' · '+r.message:'');$('epoch-label').textContent='Epoch '+(r.epoch||0);$('current-loss').textContent=r.loss==null?'—':Number(r.loss).toFixed(4);if(r.history){losses=r.history;drawChart(losses)}if(r.device)$('device-label').textContent='Device '+r.device.toUpperCase();$('run-id').textContent='Run '+r.id+' · '+r.status}
function drawChart(data){const c=$('loss-chart'),ctx=c.getContext('2d'),w=c.width=c.clientWidth*devicePixelRatio,h=180*devicePixelRatio;ctx.clearRect(0,0,w,h);$('chart-empty').style.display=data.length?'none':'block';if(data.length<1)return;const min=Math.min(...data),max=Math.max(...data),range=max-min||1,pad=24*devicePixelRatio;ctx.strokeStyle='#2a3745';ctx.lineWidth=devicePixelRatio;for(let i=0;i<4;i++){const y=pad+i*(h-2*pad)/3;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-pad,y);ctx.stroke()}ctx.strokeStyle='#8de0b2';ctx.lineWidth=2*devicePixelRatio;ctx.beginPath();data.forEach((v,i)=>{const x=pad+i*(w-2*pad)/Math.max(1,data.length-1),y=pad+(max-v)*(h-2*pad)/range;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}
window.addEventListener('resize',()=>drawChart(losses));
connect();
