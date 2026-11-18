'use strict';
const packet=window.PACKET, $=id=>document.getElementById(id);
const canvas=$('canvas'), ctx=canvas.getContext('2d'), key='region-review:'+packet.packet_id;
let index=0, image=new Image(), start=null, polygon=[], sequence=0;
const blank=f=>({image_id:f.image_id,sha256:f.sha256,reviewed:false,faces:[],persons:[],history:[]});
let state={packet_id:packet.packet_id,protocol_sha256:packet.protocol_sha256,reviewer:'',frames:packet.frames.map(blank)};
function status(s){$('status').textContent=s;}
function persist(){state.reviewer=$('reviewer').value;try{localStorage.setItem(key,JSON.stringify(state));status('');}catch(e){status('Sem salvamento local: exporte o JSON para preservar o progresso.');}}
function loadState(value){if(value.packet_id!==packet.packet_id||value.protocol_sha256!==packet.protocol_sha256||!Array.isArray(value.frames)||value.frames.length!==packet.frames.length)throw Error('Pacote incompativel');
value.frames.forEach((r,i)=>{if(r.image_id!==packet.frames[i].image_id||r.sha256!==packet.frames[i].sha256||!Array.isArray(r.faces)||!Array.isArray(r.persons))throw Error('Inventario incompativel');r.history=r.history||[];});state=value;$('reviewer').value=state.reviewer||'';}
try{const saved=localStorage.getItem(key);if(saved)loadState(JSON.parse(saved));}catch(e){status('Nao foi possivel restaurar as anotacoes locais.');}
packet.frames.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${f.video} / ${f.time_s.toFixed(2)} s`; $('frame').appendChild(o);});
function draw(temp=null){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0);ctx.lineWidth=2;ctx.font='15px Arial';
 const row=state.frames[index];ctx.strokeStyle='#ff4a8b';ctx.fillStyle='#fff';
 row.faces.forEach(f=>{const [x,y,r,b]=f.bbox;ctx.strokeRect(x,y,r-x,b-y);ctx.fillText('ID '+f.track_id,x,Math.max(y-4,15));});
 ctx.strokeStyle='#11dfc1';[...row.persons,polygon].forEach(p=>{if(!p.length)return;ctx.beginPath();p.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(p!==polygon)ctx.closePath();ctx.stroke();});
 if(temp){ctx.strokeStyle='#ff4a8b';ctx.strokeRect(...temp);} $('counts').textContent=`${row.faces.length} rosto(s), ${row.persons.length} pessoa(s)`;
 $('progress').textContent=`${index+1}/${packet.frames.length} | ${state.frames.filter(r=>r.reviewed).length} revisados`;
}
function show(i){index=Math.max(0,Math.min(packet.frames.length-1,i));polygon=[];start=null;const f=packet.frames[index];$('frame').value=index;$('reviewed').checked=state.frames[index].reviewed;$('prev').disabled=index===0;$('next').disabled=index===packet.frames.length-1;
 const token=++sequence;const nextImage=new Image();nextImage.onload=()=>{if(token!==sequence)return;image=nextImage;canvas.width=f.width;canvas.height=f.height;draw();};nextImage.onerror=()=>status('Erro ao carregar frame');nextImage.src=f.image;
}
function changed(){state.frames[index].reviewed=false;$('reviewed').checked=false;persist();draw();}
function point(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(e.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(e.clientY-r.top)*canvas.height/r.height))];}
function mode(){return document.querySelector('input[name=mode]:checked').value;}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);if(mode()==='person'){polygon.push(point(e));draw();}else start=point(e);};
canvas.onpointermove=e=>{if(start){const p=point(e);draw([start[0],start[1],p[0]-start[0],p[1]-start[1]]);}};
canvas.onpointerup=e=>{if(!start)return;const p=point(e),a=start;start=null;const box=[Math.min(a[0],p[0]),Math.min(a[1],p[1]),Math.max(a[0],p[0]),Math.max(a[1],p[1])];if(box[2]-box[0]<2||box[3]-box[1]<2){draw();return;}
const track=String($('track').value);if(!track||Number(track)<1){status('ID invalido');draw();return;}
const row=state.frames[index];if(row.faces.some(f=>f.track_id===track)){status('Este ID ja existe no frame');draw();return;}
row.faces.push({bbox:box,track_id:track,pose:$('pose').value});row.history.push('face');changed();};
canvas.onpointercancel=()=>{start=null;draw();};
$('close').onclick=()=>{if(polygon.length<3){status('Contorno precisa de pelo menos tres pontos');return;}state.frames[index].persons.push(polygon);state.frames[index].history.push('person');polygon=[];changed();};
$('undo').onclick=()=>{if(polygon.length){polygon.pop();draw();return;}const row=state.frames[index],kind=row.history.pop();if(kind==='face')row.faces.pop();if(kind==='person')row.persons.pop();changed();};
$('clear').onclick=()=>{if(!confirm('Remover todas as anotacoes deste frame?'))return;state.frames[index]=blank(packet.frames[index]);polygon=[];changed();};
$('reviewed').onchange=()=>{if(polygon.length){$('reviewed').checked=false;status('Conclua ou desfaça o contorno antes de revisar');return;}state.frames[index].reviewed=$('reviewed').checked;persist();draw();};
$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('frame').onchange=()=>show(Number($('frame').value));$('reviewer').onchange=persist;
$('export').onclick=()=>{persist();if(!state.reviewer.trim()){status('Preencha o nome do revisor');return;}const blob=new Blob([JSON.stringify(state,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='anotacoes_regioes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('import').onchange=async e=>{try{loadState(JSON.parse(await e.target.files[0].text()));persist();show(index);}catch(error){status('Importacao recusada: '+error.message);}};
show(0);
