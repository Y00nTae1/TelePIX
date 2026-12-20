'use strict';
const $=(s,r=document)=>r.querySelector(s),all=(s,r=document)=>[...r.querySelectorAll(s)];
const phaseName={settle:'초기 안정화',approach:'접근',grasp:'잡고 들기',transport:'운반',capture1:'첫 촬영 단계',rotate:'회전 단계',capture2:'둘째 촬영 단계',sort:'상자에 놓기',SCAN_ENDED:'검사 종료',TIMEOUT:'시간초과',LOST:'지지 상실'};
const modelNames={V4:'기준 모델',V5A:'추가 학습 모델',V5B:'손끝 오차 반영 모델'};
const phaseLabel=x=>phaseName[x]||'상태 확인 중';
const field=(a,u='')=>a==null?'—':a+u,yes=a=>a==null?'—':a?'있음':'없음';
const seconds=t=>(t/500).toFixed(3)+'초';
const probability=score=>(score*100).toFixed(4)+'%';
const tableScores=new Map();
function raw(r,title){
 let row=(label,a)=>'<tr><td>'+label+'</td>'+Array.from({length:6},(_,i)=>'<td>'+(a?a[i].toFixed(4):'—')+'</td>').join('')+'</tr>';
 return '<p><b>'+title+'</b>　'+r.tick+'틱 · '+seconds(r.tick)+'　간격 '+field(r.gap,' mm')+'　높이 '+field(r.z,' mm')+'　닫힘 명령 '+field(r.grip)+'<br>양쪽 지지 '+yes(r.bi)+'　접촉점 '+field(r.contact,'개')+(r.grasp!=null?'　파지 '+seconds(r.grasp):'')+(r.collision!=null?'　충돌 '+seconds(r.collision):'')+(r.end?'　종료 '+phaseLabel(r.end):'')+'</p>'+
 (r.q?'<table><thead><tr><th>각도(rad)</th>'+[1,2,3,4,5,6].map(i=>'<th>J'+i+'</th>').join('')+'</tr></thead><tbody>'+row('실측',r.q)+row('목표',r.target)+'</tbody></table>':'')+
 (r.cap||[]).map(c=>'<div>'+c.face+'면 · '+seconds(c.tick)+' 촬영 · 위치 오차 '+c.mm+' mm · 자세 오차 '+c.angle+'° · 보인 비율 '+c.vis+'% · '+(c.valid?'통과':'미달')+'</div>').join('')+(r.score!=null?'<p>저장 사진 '+r.cap.length+'장의 사후 불량 확률 '+probability(r.score)+'</p>':'');
}
for(const box of all('.movie')){
 const v=$('video',box), sel=$('select',box), btns=all('[data-sec]',box), key=box.dataset.name;
 const seq=streams[key], out=$('.meter',box), state=$('.state',box), detail=$('.joints',box),fold=$('details',box);
 const play=$('.play',box),bar=$('.cursor',box),timer=$('.time',box),expand=$('.expand',box);
 v.controls=false;
 let last=-1;
 function render(t,force=false){
  const f=Math.max(0,Math.min(Math.floor(t*20+1e-5),isFinite(v.duration)?Math.round(v.duration*20)-1:1e5));
  if(!force&&last===f)return;
  last=f;box.dataset.frame=f;
  const focus=btns.filter(b=>Number(b.dataset.sec)<=f/20).pop()||btns[0];
  btns.forEach(b=>{b.classList.toggle('on',b===focus);b.setAttribute('aria-pressed',String(b===focus))});
  bar.max=isFinite(v.duration)?v.duration:40;bar.value=t;timer.textContent=t.toFixed(2)+'초';
  out.innerHTML='<span><b>'+focus.textContent.split('　').pop()+'</b>'+focus.dataset.tip+'</span>';
  if(key==='destination'){
    // Only reveal physics events at or after their timestamps. The last image precedes timeout.
    const panels=destinationData.map(({events,frames},side)=>{
      const [tick,id,j1,j6,gap]=frames[f];
      const title=side?'오른쪽 · 불량 상자':'왼쪽 · 정상 상자';
      const names={opened:'손가락 열림',release:'지지 해제',drop:'낙하',collision:'충돌'};
      const past=Object.entries(events).filter(([,at])=>at!=null&&at<=tick).sort((a,b)=>a[1]-b[1]);
      const status=past.length?past.map(([name])=>names[name]).join(' · '):'이동 중';
      const inline='<div><b>첫 관절 '+j1.toFixed(5)+' rad</b><br>간격 '+gap.toFixed(2)+' mm<br><small>'+status+'</small></div>';
      const log=past.map(([name,at])=>seconds(at-frames[0][0])+' '+names[name]).join(' · ');
      const record='<p><b>'+title+'</b><br>배치 시작 후 '+seconds(tick-frames[0][0])+' · 물리 '+seconds(tick)+' · '+tick+'틱 · 기록 '+id+
        '<br>첫 관절 '+j1.toFixed(5)+' rad · 여섯째 관절 '+j6.toFixed(5)+' rad · 간격 '+gap.toFixed(2)+' mm<br>'+(log||'아직 손가락을 열지 않았다.')+'</p>';
      return {inline,record};
    });
    state.innerHTML=panels.map(x=>x.inline).join('');
    if(fold.open)detail.innerHTML=panels.map(x=>x.record).join('');
  }else if(seq){
    let lo=0,hi=seq.length;
    while(lo+1<hi){const mid=(lo+hi)>>1;if(seq[mid][0]<=f)lo=mid;else hi=mid}
    const [start,tick,phase,gap,z,c,cap,q,target,grip]=seq[lo];
    const ex=key==='expert',ev=key==='events',b=key==='failure'&&f>=233;
    const status=ex?'양쪽 지지 '+yes(c):ev?(tick>=4932?'파지 기준 충족':'파지 확인 전'):b?'전문가 대조':f<79?'자율 검사 · 접촉점 '+field(c):'별도 배치 · 접촉점 '+field(c);
    const face=cap?(ex?tick===4800:ev?tick===6175:phase==='capture1')?'첫 면 촬영':'둘째 면 촬영':ev&&tick===5300?'기존 사진 선택':ev&&tick>6175?'첫 면 촬영 후':ex&&tick>9325?'두 면 촬영 후':ex&&tick>4800?'첫 면 촬영 후':'';
    state.innerHTML='<div><b>'+[cap?face:phaseLabel(phase),'물리 '+seconds(tick)].join('　')+'</b>　'+[status,!cap?face:'',f>start?'정지 화면':''].filter(Boolean).join(' · ')+'</div>';
    if(fold.open)detail.innerHTML=raw({tick,q,target,grip,gap,z,bi:ex?c:null,contact:ex?null:c},ex?'전문가':b?'전문가 사진':ev?'기준 모델':f<79?'공식 검사 모델':'배치 모델');
  }else{
    const cols=Object.entries(compare[key]).map(([model,frames])=>[modelNames[model],frames[Math.min(f,frames.length-1)]]);
    state.innerHTML=cols.map(([m,r])=>{
      const status=r.end?(r.end==='TIMEOUT'?'시간초과':'동작 종료'):phaseLabel(r.phase);
      const grip=r.end?(r.safe?'안전 파지':r.grasp?'파지 · 안전 미달':'파지 실패'):r.grasp?'파지 확인':r.bi?'양쪽 지지':r.bi==null?'지지 미확인':'지지 없음';
      const bad=[r.collision!=null?' · 충돌':'',r.dropped?' · 낙하':'',r.detached?' · 이탈':''].join('');
      return '<div><b>'+status+' · '+(r.tick/500).toFixed(2)+'초</b><br><small>'+grip+bad+'<br>촬영 '+r.cap.length+'장'+(r.cap.length?' · 기준 통과 '+r.cap.filter(c=>c.valid).length+'장':'')+'</small></div>';
    }).join('');
    if(fold.open)detail.innerHTML=cols.map(([m,r],i)=>{
      const id=Object.keys(compare[key])[i]+'_'+key;
      const score=r.end&&r.cap.length?(r.score??tableScores.get(id)):null;
      return raw({...r,score},m);
    }).join('');
  }
 }
 function seek(t){v.pause();v.currentTime=Math.max(0,Math.min(Number(t)+0.001,v.duration||60))}
 function refresh(){render(v.currentTime,true)}
 function toggle(){if(v.paused)v.play().catch(e=>{if(e.name==='AbortError')return;out.textContent='원본 MP4 링크에서 재생할 수 있습니다.'});else v.pause()}
 fold.addEventListener('toggle',refresh);
 if(v.requestVideoFrameCallback){
  const tick=(now,meta)=>{if(!v.seeking&&!v.paused)render(meta.mediaTime);v.requestVideoFrameCallback(tick)};v.requestVideoFrameCallback(tick)
 }else v.addEventListener('timeupdate',()=>render(v.currentTime));
 for(const evt of ['loadedmetadata','seeked','pause','ended'])v.addEventListener(evt,refresh);
 v.addEventListener('play',()=>{for(const other of all('video'))if(other!==v)other.pause();play.textContent='일시 정지'});
 v.addEventListener('pause',()=>play.textContent='재생');
 v.addEventListener('error',()=>out.innerHTML='<a href="assets/'+key+'.mp4">원본 MP4 열기</a>');
 sel.onchange=()=>v.playbackRate=Number(sel.value);
 play.onclick=toggle;$('.screen',box).onclick=toggle;bar.oninput=()=>seek(bar.value);
 expand.onclick=async()=>{if(document.fullscreenElement)await document.exitFullscreen();else if(box.requestFullscreen)await box.requestFullscreen();else window.open(v.src)};
 box.addEventListener('fullscreenchange',()=>expand.textContent=document.fullscreenElement?'축소':'확대');
 for(const b of btns)b.onclick=()=>seek(b.dataset.sec);
 refresh();
}
const nav=$('aside'),toggle=$('#navtoggle');
function toggleNav(state){nav.classList.toggle('open',state);toggle.setAttribute('aria-expanded',state)}
toggle.onclick=()=>toggleNav(!nav.classList.contains('open'));
nav.addEventListener('click',e=>{if(e.target.closest('a'))toggleNav(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape')toggleNav(false)});
const ids=all('main section[id]'),toc=all('nav a[href^="#"]');
function progress(){
 const now=ids.filter(s=>s.getBoundingClientRect().top<innerHeight*.32).pop()||ids[0];
 for(const a of toc)a.classList.toggle('now',a.hash==='#'+now.id);
 $('#progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%';
}
addEventListener('scroll',progress,{passive:true});addEventListener('resize',progress);progress();
const input=$('#lookup');
if(input){
 const norm=s=>s.toUpperCase().replace(/[\s-]+/g,'');
 const aliases={T11:'첫 사진 교체',D09:'안전한 양면 촬영',T08:'시간 제한·촬영 누락',D07:'촬영 누락'};
 const rows=all('.lookup tbody tr').map(r=>{
  const [split,model,code]=r.cells;
  const old=[split,model,code].map(c=>c.textContent.trim());
  const id=old[2];
  split.textContent=({Train:'학습',DEV:'개발'})[old[0]]||old[0];
  model.textContent=modelNames[norm(old[1])]||old[1];
  const position=Number(id.slice(1))+1;
  code.textContent=position+'번 위치 ('+id+')';
  // Keep the published four-decimal probability and one-photo note in the table.
  const percent=r.cells[8].textContent.match(/([0-9.]+)%/);
  if(percent)tableScores.set(norm(old[1])+'_'+id,Number(percent[1])/100);
  const labels=[...old,split.textContent,model.textContent,code.textContent,
    split.textContent+position+'번 위치','위치 '+id.slice(1),aliases[id]||''];
  return {r,search:labels.map(norm).join(' ')};
 });
 input.placeholder='예: 추가 학습 모델';
 $('.lookup thead tr').cells[2].textContent='위치 (원본 ID)';
 $('.lookup thead tr').cells[8].textContent='사후 불량 확률';
 function filter(){
   const q=norm(input.value);
   const loc=q.match(/^(학습|개발)?(\d+)번(?:위치)?$/);
   let count=0;
   for(const {r,search} of rows){
     r.hidden=loc?!((!loc[1]||r.cells[0].textContent===loc[1])&&r.cells[2].textContent.startsWith(Number(loc[2])+'번')):!search.includes(q);
     if(!r.hidden)count++;
   }
   $('#hits').textContent=count+' / '+rows.length+'건';
 }
 input.addEventListener('input',filter);filter();
}

const pairSelect=$('.choose');
if(pairSelect){
 const opts=all('button',pairSelect), imgs=all('.twoshots>div:first-child img',pairSelect);
 opts.forEach((button,index)=>button.addEventListener('click',()=>{
  const percent=['25.27%','99.96%'][index];
  opts.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  imgs.forEach((img,i)=>img.hidden=i!==index);
  $('.twoshots strong',pairSelect).textContent=percent;
  $('.twoshots b',pairSelect).textContent=['정상으로 오판','불량으로 정확히 판정'][index];
  $('.scale span',pairSelect).style.width=percent;
 }));
}

