'use strict';
(()=>{
const $=id=>document.getElementById(id),all=q=>[...document.querySelectorAll(q)],data=window.DEMO_DATA;
const original=all('[data-zh]').map(e=>[e,e.innerHTML]);
let zh=false;try{zh=localStorage.getItem('hydra-lang')==='zh'}catch{}
const L=(a,b)=>zh?b:a, pad=n=>String(n).padStart(2,'0');
const names=[['Open boulevard','城市直道'],['Approaching bus','对向巴士'],['Passing the coach','巴士交会'],['Covered pickup lane','有顶棚的接客区'],['Approach to the crossing','驶向路口'],['Park entrance','公园入口'],['Riverside crossing','滨河路口'],['Downtown corner','市区街角'],['Turning at a junction','交叉路口转向'],['Steel bridge','钢架桥面'],['Curbside traffic','路边车流'],['Road bend','道路弯道']];
const queen=!!(data.queenstown||data.nuScenes);
const cams=queen?[['Front','前视'],['Front left','左前'],['Front right','右前'],['Rear','后视']]:[['Front','前视'],['Left','左视'],['Right','右视'],['Rear','后视']],keys=queen?['F','FL','FR','B']:['CAM_F0','CAM_L0','CAM_R0','CAM_B0'];
const real=!!data.frames;
const s=real?[data]:data.scenarios,vocab=data.vocab.map(a=>[[0,0,0],...a]),colors=['#63e4fb','#ff96c3'];
let index=real?0:7,camera=0,layer=real?1:0,three=true,paths=!real,rank=2,order=[],clock=0,rate=1,last=0,inside=false,running=!matchMedia('(prefers-reduced-motion: reduce)').matches,split=0;
const url=new URL(location.href),sceneId=Number(url.searchParams.get('scene'));
if(Number.isInteger(sceneId)&&sceneId>=1&&sceneId<=s.length)index=sceneId-1;
// Decode the five independent frames of a timestamped MP4 once per scene.
// Each mosaic, BEV raster and ranking is presented in the same animation frame.
let frame=0,images=null,controller=null,status='loading';
const scene=()=>s[index],current=()=>scene().frames[frame],alt=()=>order[rank-1],best=()=>current().best_k;
const start=()=>-scene().frames[4].us/1000,at=i=>real?scene().frames[i].us/1000:(scene().frames[i].us-scene().frames[4].us)/1000;
const cv=$('bev'),g=cv.getContext('2d'),background=document.createElement('canvas'),ctx=background.getContext('2d');
let W=0,H=0,project,footprint,segments=[],zoom=false;
const pressed=(q,i)=>all(q+' button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
const swap=(id,fn)=>all('#'+id+' button').forEach((b,i)=>b.onclick=()=>{pressed('#'+id,i);fn(i)});
$('menu').onclick=()=>$('menu').setAttribute('aria-expanded',$('nav').classList.toggle('open'));
const close=()=>{$('menu').setAttribute('aria-expanded',false);$('nav').classList.remove('open')};
document.addEventListener('click',e=>{if(!e.target.closest('#menu'))close()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')close()});
function scroll(){
 const progress=scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight);
 $('scrollbar').style.transform='scaleX('+progress+')';
 let active='overview';
 for(const k of ['demo','results','notes'])if($(k).getBoundingClientRect().top<innerHeight*.35)active=k;
 if(progress>.992)active='notes';
 all('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+active))
}
window.addEventListener('scroll',scroll,{passive:true});scroll();
// One MP4 sample holds the four cameras at one log timestamp.
// Cache a short run of frames, and commit a complete mosaic and its plan together.
let pending=0,decoded=new Map(),decoding=false,driveVideo=null;
const duration=real?data.duration/1000:4000;
function driveUI(){
 const f=current();
 $('mediaState').textContent=status==='loading'?L('Loading…','加载中…'):status==='error'?L('Retry video','重试视频'):pad(frame+1)+' / '+data.frames.length+(queen?'':' · '+(f.us/1e6).toFixed(2)+' s');
 $('mediaState').disabled=status!=='error';
 $('context').textContent=status==='error'?L('Video unavailable. Tap retry.','视频不可用，请点击重试。'):L('4 s rolling forecast','滚动预测未来 4 秒');
 $('scrub').setAttribute('aria-valuetext',(clock/1000).toFixed(2)+' s');
 $('stepBack').disabled=status!=='ready'||frame===0;
 $('stepAhead').disabled=status!=='ready'||frame===data.frames.length-1;
 $('go').disabled=$('scrub').disabled=$('replay').disabled=status!=='ready';
 $('executionKey').hidden=!layer||f.observed.length<2;
 $('historyKey').hidden=true;
 $('elapsed').textContent=(clock/1000).toFixed(2)+' s';$('scrub').value=clock;
}
async function loadDrive(){
 if(driveVideo?.src)URL.revokeObjectURL(driveVideo.src);
 status='loading';driveUI();
 const v=driveVideo=document.createElement('video');
 v.preload='auto';v.muted=true;v.playsInline=true;
 v.onerror=()=>{if(v===driveVideo){status='error';decoding=false;driveUI()}};
 v.onloadeddata=()=>{
  if(v!==driveVideo)return;
  if(v.videoWidth!==1024||v.videoHeight!==512||Math.abs(v.duration*1000-duration)>5){v.onerror();return}
  bufferDrive()
 };
 try{
  const response=await fetch(data.src);
  if(!response.ok)throw Error('Drive missing');
  v.src=URL.createObjectURL(await response.blob());v.load()
 }catch{v.onerror()}
}
function bufferDrive(){
 const v=driveVideo;
 if(decoding||!v||v.readyState<2||status==='error')return;
 const wanted=Array.from({length:queen?15:7},(_,i)=>(pending+i)%data.frames.length);
 const n=wanted.find(i=>!decoded.has(i));
 if(n===undefined)return;
 decoding=true;
 v.onseeked=()=>{
  if(v!==driveVideo)return;
  const pic=document.createElement('canvas');pic.width=1024;pic.height=512;
  pic.getContext('2d').drawImage(v,0,0);
  decoded.set(n,pic);decoding=false;
  if(decoded.has(pending)&&(!images||pending!==frame))presentDrive();
  bufferDrive()
 };
 v.currentTime=at(n)/1000+.03
}
function presentDrive(){
 frame=pending;status='ready';images={[frame]:decoded.get(frame)};
 for(const [i,pic] of decoded){
  const offset=(i-frame+data.frames.length)%data.frames.length;
  if(offset>(queen?14:6)&&offset<data.frames.length-2){decoded.delete(i);pic.width=0}
 }
 showFrame();sync()
}
function seekDrive(ms){
 clock=Math.max(0,Math.min(duration,ms));
 let n=data.frames.length-1;while(n>0&&at(n)>clock+.0001)n--;
 pending=n;
 if(n!==frame&&decoded.has(n))presentDrive();
 else if(n===frame){$('elapsed').textContent=(clock/1000).toFixed(2)+' s';$('scrub').value=clock}
 bufferDrive()
}
function drawDrive(){
 const q=current();
 for(const [k,col,isBest] of [[alt(),colors[1],false],[best(),colors[0],true]]){
  const points=vocab[k].map(([x,y])=>project(x,y));
  g.setLineDash(isBest?[]:[5,5]);g.shadowColor=col;g.shadowBlur=isBest?9:0;
  line(g,points,col,isBest?3.6:2);g.setLineDash([]);g.shadowBlur=0;
  for(const p of points.slice(1))dot(g,...p,isBest?3.2:2.1,col);
  dot(g,...points[8],isBest?5:3,col)
 }
 if(layer){
  const p=q.observed.map(v=>project(...v));
  g.setLineDash([3,5]);line(g,p,'#97fbba',2.4);g.setLineDash([]);
  for(const [x,y] of p.slice(1)){g.beginPath();g.arc(x,y,4,0,Math.PI*2);g.strokeStyle='#97fbba';g.lineWidth=1.8;g.stroke()}
 }
 car();
 $('bev').dataset.frame=frame;$('bev').dataset.scene=index;
 driveUI()
}

function statusUI(){
 if(real)return driveUI();
 const short=frame<3;
 $('mediaState').textContent=status==='loading'?L('Loading…','加载中…'):status==='error'?L('Retry video','重试视频'):clock>0?L('Last frame · 0 s','末帧定格 · 0 秒'):L('Frame ','帧 ')+(frame+1)+' / 5 · '+(at(frame)/1000).toFixed(2)+' s';
 $('mediaState').disabled=status!=='error';
 $('context').textContent=status==='loading'?L('Loading synchronized views…','载入同步画面…'):status==='error'?L('Video unavailable. Retry in the camera view.','视频加载失败，请点击相机画面中的重试按钮。'):short?L('Short history · unscored','短历史补齐 · 不计分'):clock>0?L('4 s forecast · camera held','四秒预测 · 相机定格'):L('Full history · evaluated','完整历史 · 已评测');
 $('timelineMode').textContent=clock>0?L('Forecast','未来预测'):L('History','历史回放');
 $('scrub').setAttribute('aria-valuetext',$('timelineMode').textContent+' '+(clock/1000).toFixed(3)+' s');
 $('executionKey').hidden=!current().execution;
 $('historyKey').hidden=frame===0;
 $('stepBack').disabled=status!=='ready'||frame===0;
 $('stepAhead').disabled=status!=='ready'||frame===4;
 $('go').disabled=$('scrub').disabled=status!=='ready';
 $('replay').disabled=$('forecast').disabled=status!=='ready';
 $('replay').setAttribute('aria-pressed',clock<0);
 $('forecast').setAttribute('aria-pressed',clock>=0);
}
function cropViews(){
 if(!images)return;
 const pic=images[frame];
 const tile=(el,k)=>el.getContext('2d').drawImage(pic,k%2*512,Math.floor(k/2)*256,512,256,0,0,el.width,el.height);
 tile($('moving'),camera);
 all('#cams canvas').forEach(tile);
 $('moving').dataset.frame=frame;$('moving').dataset.scene=index;
}
async function loadVideo(){
 controller?.abort();
 controller=new AbortController();
 const {signal}=controller;
 const v=document.createElement('video');
 v.muted=true;v.playsInline=true;v.preload='auto';
 const wait=event=>new Promise((resolve,reject)=>{
  const finish=e=>{
   clearTimeout(timer);v.removeEventListener(event,finish);v.removeEventListener('error',finish);signal.removeEventListener('abort',finish);
   e?.type===event?resolve():reject(new Error('Video '+event+' failed'))
  };
  const timer=setTimeout(finish,20000);
  v.addEventListener(event,finish);v.addEventListener('error',finish);signal.addEventListener('abort',finish)
 });
 let blob;
 try{
  const frames=scene().frames;
  const response=await fetch(scene().src,{signal});
  if(!response.ok)throw new Error(response.status);
  blob=URL.createObjectURL(await response.blob());
  if(signal.aborted)return;
  const ready=wait('loadeddata');v.src=blob;v.load();await ready;
  if(v.videoWidth!==1024||v.videoHeight!==512||v.duration<frames[4].us/1e6)throw Error('Video layout');
  const stack=[];
  for(const f of frames){
   if(signal.aborted)return;
   const seek=wait('seeked');v.currentTime=f.us/1e6+.025;await seek;
   if(signal.aborted)return;
   const pic=document.createElement('canvas');pic.width=1024;pic.height=512;pic.getContext('2d').drawImage(v,0,0);stack.push(pic)
  }
  images=stack;status='ready';last=0;cropViews();statusUI();sync()
 }catch(e){
  if(signal.aborted)return;
  status='error';statusUI()
 }finally{
  v.removeAttribute('src');v.load();if(blob)URL.revokeObjectURL(blob)
 }
}
function stepFrame(advance){
 if(real){running=false;last=0;seekDrive(at(Math.max(0,Math.min(data.frames.length-1,frame+advance))));sync();return}
 running=false;last=hold=0;seek(at(clock>0?4:Math.min(4,Math.max(0,frame+advance))));sync()
}
$('stepBack').onclick=()=>stepFrame(-1);
$('stepAhead').onclick=()=>stepFrame(1);
$('mediaState').onclick=()=>{if(real){loadDrive();return}status='loading';statusUI();loadVideo()};
function selectCamera(k){
 camera=k;pressed('#cams',k);cropViews();
 $('moving').setAttribute('aria-label',(real?(queen?(data.location||'Queenstown'):'Hazelwood'):L(...names[index]))+' · '+L(...cams[k]));
 $('camName').textContent=L(...cams[k])+'   /   '+keys[k]
}
function scenes(){
 $('filmstrip').innerHTML=s.map((r,i)=>'<button aria-label="'+pad(i+1)+' '+L(...names[i])+'"><img alt="" src="'+r.poster+'"><span>'+pad(i+1)+'</span></button>').join('');
 swap('filmstrip',i=>selectScene(i))
}
function showFrame(){
 const q=current();
 order=q.pred_scores.map((_,n)=>n).filter(n=>n!==best()).sort((a,b)=>q.pred_scores[b]-q.pred_scores[a]);
 order.unshift(best());
 $('speed').textContent=q.speed_mps.toFixed(2)+' m/s';
 const metrics=[[L('Command','指令'),zh?({Straight:'直行',Left:'左转',Right:'右转',Unknown:'未知'})[q.command]:q.command],['Top-1','#'+best()],[L('Scene score','场景得分'),q.epdms==null?'—':(q.epdms*100).toFixed(2)]];
 if(queen)metrics[0]=[L('Time','采集时刻'),(q.us/1e6).toFixed(2)+' s'];
 if(real)metrics[2]=[L('Horizon','预测时长'),'4 s'];
 $('details').innerHTML=metrics.map(([k,v])=>'<div><span>'+k+'</span><b>'+v+'</b></div>').join('');
 $('layer').children[1].disabled=!real&&!q.bev_gt;
 pressed('#layer',layer&&(real||q.bev_gt)?1:0);
 cropViews();statusUI();updateRank(rank)
}
function selectScene(i,reset=true){
 index=(i+s.length)%s.length;
 if(reset||!images&&status==='loading'&&!controller){
  frame=running?0:scene().anchor;rank=2;clock=at(frame);camera=0;zoom=vocab[scene().frames[4].best_k][8][0]<=12;last=hold=0;
  images=null;status='loading';$('scrub').min=start();$('moving').getContext('2d').clearRect(0,0,512,256);loadVideo()
 }
 $('sceneNames').innerHTML='<small>'+L('Scene ','场景 ')+pad(index+1)+' / '+s.length+'</small>'+L(...names[index])+'<b>NavHard · Stage-2</b>';
 $('cams').innerHTML=cams.map(c=>'<button><canvas width="256" height="128" aria-hidden="true"></canvas><span>'+L(...c)+'</span></button>').join('');
 swap('cams',selectCamera);selectCamera(camera);pressed('#filmstrip',index);
 const row=$('filmstrip'),el=row.children[index];row.scrollLeft=Math.max(0,el.offsetLeft-row.offsetLeft-(row.clientWidth-el.clientWidth)/2);
 showFrame();if(reset&&location.protocol!=='file:'){url.searchParams.set('scene',index+1);url.hash='demo';history.replaceState(null,'',url.pathname+url.search+url.hash)}
 sync()
}
if(!real)$('prev').onclick=()=>selectScene(index-1);if(!real)$('nextBtn').onclick=()=>selectScene(index+1);
function updateRank(r){
 rank=Math.max(2,Math.min(128,r));$('slider').value=rank;
 $('order').textContent=L('Rank ','排名 ')+rank+' / 128';
 $('less').disabled=rank===2;$('more').disabled=rank===128;
 $('chosen').textContent=L('Selected #','模型选择 #')+best();$('comparePath').textContent=L('Alternative #','对照轨迹 #')+alt();
 const q=current(),metrics=[[L('Plan score','综合评分'),-1],[L('Collision avoidance','碰撞规避'),1],[L('Drivable area','可行驶区域'),2],[L('Progress','行驶进度'),5],[L('Time to collision','碰撞时间裕度'),6],[L('Comfort','舒适性'),7]];
 $('met').innerHTML=metrics.map(([title,n])=>'<div>'+title+[best(),alt()].map((k,i)=>{
 const v=n<0?q.pred_scores[k]:q.pred_sub[k][n];return '<div class="pair '+(i?'pink':'cyan')+'"><div class="track"><i style="width:'+100*v+'%"></i></div>'+v.toFixed(3)+'</div>'
 }).join('')+'</div>').join('');
 paintMap();draw()
}
$('less').onclick=()=>updateRank(rank-1);$('more').onclick=()=>updateRank(rank+1);
$('slider').oninput=e=>updateRank(+e.target.value);
swap('layer',i=>{layer=i;paintMap();draw()});
$('viewMode').onclick=()=>{three=!three;paintMap();draw()};
$('zoom').onclick=()=>{zoom=!zoom;paintMap();draw()};
$('paths').onclick=()=>{paths=!paths;$('paths').setAttribute('aria-pressed',paths);paintMap();draw()};
function line(c,p,color,width){
 c.beginPath();p.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.strokeStyle=color;c.lineWidth=width;c.lineJoin=c.lineCap='round';c.stroke()
}
function dot(c,x,y,r,col){c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=col;c.fill()}
function poly(c,p,col){c.beginPath();p.forEach(([x,y])=>c.lineTo(x,y));c.closePath();c.fillStyle=col;c.fill()}
function paintMap(){
 const rect=cv.getBoundingClientRect();if(!rect.width||!order.length)return;
 W=rect.width;H=rect.height;
 const ratio=Math.min(2,devicePixelRatio||1);
 for(const can of [cv,background]){if(can.width!==Math.round(W*ratio)||can.height!==Math.round(H*ratio)){can.width=Math.round(W*ratio);can.height=Math.round(H*ratio)}can.getContext('2d').setTransform(can.width/W,0,0,can.height/H,0,0)}
 $('viewMode').textContent=three?'2D':'3D';$('viewMode').setAttribute('aria-label',L('Switch to ','切换到 ')+$('viewMode').textContent);
 const grid=current()[layer&&current().bev_gt?'bev_gt':'bev_pred'], h=H*.82;
 const far=queen?(zoom?62:(data.nuScenes?38:37)):!zoom?62:Math.max(7,vocab[alt()][8][0]+2,vocab[best()][8][0]+2);
 $('zoom').setAttribute('aria-pressed',zoom);
 $('zoom').setAttribute('aria-label',(queen?!zoom:zoom)?L('Show full map','显示全图'):L('Focus on compared paths','聚焦对比轨迹'));
 $('zoom').innerHTML='<svg viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6M7 10h6'+(zoom?'':'M10 7v6')+'"/></svg>';
 const eye=three?Math.max(24,far*.61):1e8,scale=h*.73*(1+far/eye)/far,sy=three?.61:1;
 project=(x,y,z=0)=>{
  const a=scale/(1+x/eye);
  return [W/2-y*a/sy,h-(x+z*(three?1.15:0))*a]
 };
 footprint=scale/sy;
 const bg=ctx.createLinearGradient(0,0,0,H);bg.addColorStop(0,'#111d39');bg.addColorStop(1,'#080e1e');ctx.fillStyle=bg;ctx.fillRect(0,0,W,H);
 const tex=document.createElement('canvas');tex.width=tex.height=64;
 const tc=tex.getContext('2d'),im=tc.createImageData(64,64);
 for(let r=0;r<64;r++)for(let c=0;c<64;c++){
  let road=grid[0][r][c]/100,mid=grid[1][r][c]/100,obj=grid[2][r][c]/100;
  im.data.set([23+road*20+mid*128+obj*179,36+road*57+mid*71,62+road*87+mid*45,255],(r*64+c)*4)
 }
 tc.putImageData(im,0,0);ctx.imageSmoothingEnabled=real||!layer;
 const sub=three?5:1;
 for(let r=0;r<64*sub;r++){
  let x=48-r/sub;if(x<=-eye*.85)break;
  const [left,top]=project(x,32),[right,bt]=project(x-1/sub,-32);
  if(top>H)break;
  ctx.drawImage(tex,0,r/sub,64,1/sub,left,top,right-left,bt-top+.8)
 }
 for(let y=-48;y<=48;y+=4)line(ctx,[project(-12,y),project(90,y)],'#a4cff91a',.8);
 for(let x=-12;x<90;x+=4)line(ctx,[project(x,-64),project(x,64)],'#a4cff91a',.8);
 ctx.font='12px Outfit,sans-serif';ctx.fillStyle='#b5cae9';ctx.textAlign='right';
 let lastY=Infinity;
 for(const x of (far<18?[0,2,4,6,8,10,12,14,16]:[0,10,20,30,40,48,60])){const y=project(x,0)[1];if(y>50&&lastY-y>21&&x<=far){ctx.fillText(x+' m',W-11,y-3);lastY=y}}
 ctx.setLineDash([4,6]);line(ctx,[project(48,-32),project(48,32)],'#a9cffc80',1);ctx.setLineDash([]);
 segments=[];
 if(paths){
  for(let n=127;n>=0;n--){
   const k=order[n],p=vocab[k].map(([x,y])=>project(x,y));
   if(k!==best()&&k!==alt()&&(!zoom||vocab[k][8][0]<far*1.3)){line(ctx,p,n<12?'#93adf880':'#a6bdf23b',n<12?1.25:.85);dot(ctx,...p[8],1.6,'#b9c6ff9c')}
   if(k!==best()&&(!zoom||vocab[k][8][0]<far*1.3||k===alt()))segments.push([k,p])
  }
 }
}
function car(){
 const [px,py]=project(0,0);g.save();g.translate(px,py);
 const w=Math.min(35,Math.max(19,footprint*1.8));
 g.scale(w/50,w/50*(three?.82:1));
 const part=(d,fill)=>{g.fillStyle=fill;g.fill(new Path2D(d))};
 const paint=g.createLinearGradient(-25,0,25,0);
 ['#456586','#cde4fa','#f7fcff','#ddedff','#87aacc'].forEach((v,i)=>paint.addColorStop(i/4,v));
 g.shadowColor='#010b26';g.shadowBlur=10;g.shadowOffsetY=5;
 part('M-23 -51Q-22 -65 -12 -67Q0 -70 12 -67Q22 -65 23 -51L25 24Q24 34 15 36Q0 38 -15 36Q-24 34 -25 24Z',paint);
 g.shadowBlur=0;g.shadowOffsetY=0;
 part('M-22 -38Q0 -47 22 -38L20 21Q0 26 -20 21Z','#142642');
 part('M-19 -37Q0 -44 19 -37L14 -19Q0 -23 -14 -19Z','#475e82');
 part('M-14 -17Q0 -20 14 -17L15 7Q0 10 -15 7Z',paint);
 part('M-14 10Q0 13 14 10L18 19Q0 22 -18 19Z','#344467');
 part('M-23 24Q0 28 23 24L19 31Q0 34 -19 31Z','#18213b');
 line(g,[[-21,26],[0,28],[21,26]],'#ff617f',2.8);
 for(const sign of [-1,1]){
  line(g,[[sign*20,-56],[sign*14,-60],[sign*8,-61]],'#fff',3);
  line(g,[[sign*23,-28],[sign*29,-26]],'#bed9f0',4)
 }
 g.restore()
}
function draw(){
 if(!project)return;
 g.drawImage(background,0,0,W,H);
 if(real)return drawDrive();
 const t=Math.max(clock,0)/500,i=Math.min(7,Math.floor(t)),m=t-i;

 [alt(),best()].forEach((k,j)=>{
  const traj=vocab[k],path=traj.map(([x,y])=>project(x,y)),col=colors[1-j];
  const loc=traj[i].map((a,n)=>a+(traj[i+1][n]-a)*m),tip=project(...loc.slice(0,2));
  g.setLineDash(j?[]:[4,4]);line(g,path,col+'e5',j?3:2.2);g.setLineDash([]);
  g.shadowColor=col;g.shadowBlur=12;line(g,[...path.slice(0,i+1),tip],col,3.8);g.shadowBlur=0;
  for(const p of path.slice(1))dot(g,...p,2.4,col);
  dot(g,...tip,7,col+'66');dot(g,...tip,4.5,col);dot(g,...tip,2.1,'#fff');
 });

 const sim=current().execution;
 if(sim){
  const u=Math.max(clock,0)/100,j=Math.min(39,Math.floor(u)),a=u-j;
  const pt=sim[j].map((v,k)=>v+(sim[j+1][k]-v)*a);
  g.setLineDash([2,5]);line(g,sim.map(p=>project(...p)),'#96f5b4',1.8);g.setLineDash([]);
  if(u>0){
   line(g,[...sim.slice(0,j+1),pt].map(p=>project(...p)),'#93f8b9',1.8);
   const [x,y]=project(...pt);g.beginPath();g.arc(x,y,8,0,2*Math.PI);g.strokeStyle='#96f5b4';g.lineWidth=2.3;g.stroke()
  }
 }
 const [x,y,h]=current().pose,c=Math.cos(h),sn=Math.sin(h);
 if(frame>0){
  const hist=scene().frames.slice(0,frame+1).map(({pose:[px,py]})=>project((px-x)*c+(py-y)*sn,-(px-x)*sn+(py-y)*c));
  line(g,hist,'#ffce89',2.7);hist.slice(0,-1).forEach(p=>dot(g,...p,3,'#ffce89'))
 }
 car();
 $('elapsed').textContent=(clock>0?'+':'')+(clock/1000).toFixed(2)+' s';$('scrub').value=clock;
 $('bev').dataset.frame=frame;$('bev').dataset.scene=index;
 statusUI()

}
cv.onclick=e=>{
 const box=cv.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
 let nearest=21,found;
 for(const [k,p] of segments)for(let i=1;i<p.length;i++){
  const [a,b]=p[i-1],dx=p[i][0]-a,dy=p[i][1]-b;
  let t=Math.min(1,Math.max(0,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1)));
  let d=Math.hypot(x-a-t*dx,y-b-t*dy);
  if(d<nearest){nearest=d;found=k}
 }
 if(found!==undefined)updateRank(order.indexOf(found)+1);
};
let req=0,hold=0;
function seek(ms){
 if(real)return seekDrive(ms);
 clock=Math.max(start(),Math.min(4000,ms));
 let n=4;while(n>0&&at(n)>clock+.0001)n--;
 if(n!==frame){frame=n;showFrame()}else draw()
}
function tick(now){
 req=0;
 if(!inside||document.hidden||!running||status!=='ready'){last=0;return}
 const dt=last?Math.min(now-last,150):0;last=now;
 if(real){
  if(pending===frame){
   const target=(clock+dt*rate)%duration;
   // Preserve intermediate groups on slower displays at normal speed.
   const next=(frame+1)%data.frames.length;
   const limited=rate<=1&&frame+2<data.frames.length&&target>=at(frame+2);
   seekDrive(limited?at(next):target)
  }
  if(!req)req=requestAnimationFrame(tick);
  return
 }
 if(clock>=4000){hold+=dt;if(hold>850){hold=0;seek(start())}}
 else seek(clock+dt*rate);
 req=requestAnimationFrame(tick)
}
function sync(){
 $('go').innerHTML='<svg><use href="#'+(running?'pause':'play')+'"/></svg>';$('go').setAttribute('aria-label',running?L('Pause','暂停'):L('Play','播放'));
 if(!req)req=requestAnimationFrame(tick)
}
function jump(ms){running=true;hold=last=0;seek(ms);sync()}
$('replay').onclick=()=>jump(real?0:start());
if(!real)$('forecast').onclick=()=>jump(0);
$('go').onclick=()=>{running=!running;if(running&&clock>=duration)seek(real?0:start());hold=last=0;sync()};
$('scrub').oninput=e=>{running=false;hold=last=0;seek(+e.target.value);sync()};
$('rate').onclick=()=>{rate=rate===1?.5:rate===.5?2:1;$('rate').textContent=rate+'×'};

new IntersectionObserver(([e])=>{inside=e.isIntersecting;sync()}).observe(cv);
document.addEventListener('visibilitychange',sync);
new ResizeObserver(()=>{paintMap();draw()}).observe(cv);
function results(){
 const m=split?data.warmup:data.test;
 $('set').textContent=split?L('Warmup replay','预热集回放'):L('NavHard test','NavHard 测试集');
 $('score').textContent=m.epdms.toFixed(2);
 $('count').textContent=m.n+L(' scenes',' 个场景');
 $('basis').textContent=split?L('Development replay only. 198 training and 22 validation scenes.','仅作开发回放。含训练场景 198 个、验证场景 22 个。'):L('Mean scene score out of 100. Component scores range from 0 to 1.','场景均分以 100 分计，各分项取值范围为 0 到 1。');
 $('bars').innerHTML=[['nc','No at-fault collision','无主责碰撞'],['dac','Drivable area compliance','可行驶区域合规性'],['ddc','Direction compliance','行驶方向合规性'],['tlc','Traffic light compliance','信号灯合规性'],['ep','Ego progress','自车行驶进度'],['ttc','Time-to-collision margin','碰撞时间裕度'],['hc','History comfort','历史舒适性']].map(([k,a,b])=>'<div class="metric"><span>'+L(a,b)+'</span><div class="track"><i style="width:'+m[k]*100+'%"></i></div><b>'+m[k].toFixed(3)+'</b></div>').join('')
}
swap('splits',n=>{split=n;results()});
function localize(){
 document.documentElement.lang=zh?'zh':'en';
 original.forEach(([e,a])=>{e.innerHTML=zh?e.dataset.zh:a});
 $('lang').querySelector('span').textContent=zh?'EN':'中文';
 if(real){
  document.body.classList.add('drive');
  $('scrub').max=duration;
  $('paths').setAttribute('aria-pressed',paths);
  $('cams').innerHTML=cams.map(c=>'<button><canvas width="256" height="128" aria-hidden="true"></canvas><span>'+L(...c)+'</span></button>').join('');
  swap('cams',selectCamera);selectCamera(camera);showFrame();if(!driveVideo)loadDrive()
 }else{scenes();selectScene(index,false)}
 results();sync()
}
$('lang').onclick=()=>{zh=!zh;try{localStorage.setItem('hydra-lang',zh?'zh':'en')}catch{}localize()};
localize();
})();
