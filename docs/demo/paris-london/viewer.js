// SPDX-License-Identifier: MIT OR Apache-2.0
import {renderer} from './render.js?v=1';
import {loadPlan} from './plan.js?v=1';

const $=id=>document.getElementById(id);
const canvas=$('view'), progress=$('progress');
const format=new Intl.NumberFormat('en-US',{maximumFractionDigits:1});
const state={t:0, zoom:1, cx:.5, cy:.5, size:720};
let worker, draw, ready=false, busy=false, dirty=true, raf=0, playing=false, clock, drag;
const controls=[...document.querySelectorAll('button,input')];
controls.forEach(el=>el.disabled=true);

function requestFrame(){
  dirty=true;
  if(!raf && !busy)raf=requestAnimationFrame(render);
}
function stop(){
  playing=false;
  $('play').textContent='Play';
}
function render(now){
  raf=0;
  if(busy || !ready)return;
  if(playing){
    state.t=Math.min(1,(now-clock)/12000);
    if(state.t>=1)stop();
  }
  progress.value=Math.round(state.t*1000);
  $('time').textContent=Math.round(state.t*100)+' %';
  state.size=Math.max(64,Math.min(1100,Math.round(canvas.clientWidth*Math.min(1.5,devicePixelRatio))));
  dirty=false;
  if(worker){busy=true;worker.postMessage(state);}
  else finish(draw(state));
}
function finish(n){
  busy=false;
  $('count').textContent=format.format(n)+' grains in view';
  $('status').hidden=true;
  if(dirty || playing) requestFrame();
}
function seek(time){stop();state.t=time;requestFrame();}
function togglePlay(){
  if(playing)stop();
  else{
    if(state.t>=1)state.t=0;
    clock=performance.now()-state.t*12000;
    playing=true;$('play').textContent='Pause';
  }
  requestFrame();
}
function clampCenter(){
  const edge=.5/state.zoom;
  state.cx=Math.max(edge,Math.min(1-edge,state.cx));
  state.cy=Math.max(edge,Math.min(1-edge,state.cy));
}
function zoomAt(next,u=.5,v=.5){
  const z=Math.max(1,Math.min(256,next));
  const shift=1/state.zoom-1/z;
  state.cx+=(u-.5)*shift;state.cy+=(v-.5)*shift;
  state.zoom=z;clampCenter();
  $('zoom').textContent='×'+format.format(z);
  requestFrame();
}
$('play').onclick=togglePlay;
progress.oninput=()=>seek(Number(progress.value)/1000);
$('paris').onclick=()=>seek(0);$('london').onclick=()=>seek(1);
$('plus').onclick=()=>zoomAt(state.zoom*2);
$('minus').onclick=()=>zoomAt(state.zoom/2);
$('reset').onclick=()=>zoomAt(1);
// Embedded in a page, the wheel scrolls the page: zoom with Ctrl (or a pinch)
const embedded=document.documentElement.classList.contains('embed');
let hintTimer=0;
function hint(){
  $('hint').classList.add('shown');
  clearTimeout(hintTimer);hintTimer=setTimeout(()=>$('hint').classList.remove('shown'),1200);
}
canvas.addEventListener('wheel',e=>{
  if(!e.deltaY || !ready)return;
  if(embedded && !e.ctrlKey && !e.metaKey){hint();return;}
  e.preventDefault();
  const rect=canvas.getBoundingClientRect();
  const unit=e.deltaMode===1?16:e.deltaMode===2?rect.height:1;
  zoomAt(state.zoom*Math.exp(-e.deltaY*unit*.003),(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height);
},{passive:false});
canvas.onpointerdown=e=>{
  if(drag || e.button!==0)return;
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,cx:state.cx,cy:state.cy};
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove=e=>{
  if(!drag || drag.id!==e.pointerId)return;
  const width=canvas.clientWidth*state.zoom;
  state.cx=drag.cx-(e.clientX-drag.x)/width;state.cy=drag.cy-(e.clientY-drag.y)/width;
  clampCenter();requestFrame();
};
canvas.onlostpointercapture=()=>{drag=null;};
canvas.onkeydown=e=>{
  if(['+','='].includes(e.key))zoomAt(state.zoom*2);
  else if(e.key==='-')zoomAt(state.zoom/2);
  else if(e.key==='Home')zoomAt(1);
  else return;
  e.preventDefault();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
new ResizeObserver(requestFrame).observe(canvas);
// Tells the page that embeds the viewer how tall it is
if(embedded && parent!==window)
  new ResizeObserver(()=>parent.postMessage({deblaisHeight:document.documentElement.scrollHeight},'*')).observe(document.body);

function start(){
  ready=true;
  controls.forEach(el=>el.disabled=false);
  if(!document.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches)togglePlay();
  else requestFrame();
}

function showFilm(){
  ready=false;busy=false;stop();
  worker?.terminate();
  controls.forEach(el=>el.disabled=true);
  canvas.hidden=true;$('zoom').hidden=true;$('status').hidden=true;
  $('fallback').hidden=false;
  $('count').textContent='Film of the optimal transport';
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches)$('fallback').play().catch(()=>{});
}

async function init(){
  if(canvas.transferControlToOffscreen && typeof Worker!=='undefined'){
    worker=new Worker(new URL('./worker.js?v=1',import.meta.url),{type:'module'});
    worker.onmessage=({data})=>{
      if(data.ready) start();
      else if(data.failed)showFilm();
      else finish(data.count);
    };
    worker.onerror=showFilm;
    const offscreen=canvas.transferControlToOffscreen();
    worker.postMessage({canvas:offscreen},[offscreen]);
  }else{
    draw=renderer(canvas,await loadPlan());
    start();
  }
}
init().catch(showFilm);
