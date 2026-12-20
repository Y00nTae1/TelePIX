/* Offline reading controls. All numbers, labels and video frames come from the document. */
(()=>{
  const many=(q,r=document)=>Array.from(r.querySelectorAll(q));
  const make=(tag,cls,label)=>{
    const e=document.createElement(tag);
    if(cls)e.className=cls;
    if(label)e.textContent=label;
    if(tag==='button')e.type='button';
    return e;
  };
  // Stack prose by record. Give narrow numeric tables one row per measured value.
  for(const t of many('main .tablewrap table')){
    const labels=Array.from(t.rows[0].cells,c=>c.textContent.trim());
    t.dataset.cols=labels.length;
    const rows=Array.from(t.rows).slice(1);
    for(const th of t.rows[0].cells) th.scope='col';
    for(const r of rows)Array.from(r.cells).forEach((c,i)=>c.dataset.label=labels[i]);
    if(t.matches('.words,.prose,.lookup')) continue;
    if(t.matches('.dense')){
      const special=t.closest('#read28');
      const replacement=make('div','compactstats');
      for(let j=0;j<rows.length;j+=3){
        const group=rows.slice(j,j+3),off=special?1:0;
        const table=make('table','narrow');
        if(special)table.createCaption().textContent=group[0].cells[0].textContent+' 위치 12곳';
        const head=table.createTHead().insertRow();
        for(const label of [special?'항목':labels[0],...group.map(r=>r.cells[off].textContent)]){
          const c=make('th','',label); c.scope='col'; head.append(c);
        }
        const body=table.createTBody();
        for(let i=off+1;i<labels.length;i++){
          const r=body.insertRow(), key=make('th','',labels[i]);key.scope='row';r.append(key);
          for(const item of group)r.insertCell().textContent=item.cells[i].textContent;
        }
        replacement.append(table);
      }
      t.after(replacement);
    }else t.classList.add('values');
  }
  for(const el of many('.prob > div')){
    const col=Array.from(el.parentNode.children).indexOf(el)%5;
    el.dataset.label=el.parentNode.children[col].textContent;
  }
  const directory=document.getElementById('directory');
  if(!directory)return;
  const toggle=document.getElementById('navtoggle');
  document.addEventListener('click',e=>{
    if(directory.classList.contains('open')&&!directory.contains(e.target)&&!toggle.contains(e.target))toggle.click()
  });
  const tocLinks=many('nav a[href^="#"]',directory);
  function sync(){
    const end=scrollY+innerHeight>=document.documentElement.scrollHeight-3;
    for(const a of tocLinks){
      if(end)a.classList.toggle('now',a===tocLinks.at(-1));
      if(a.classList.contains('now'))a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    }
  }
  sync();addEventListener('scroll',sync,{passive:true});addEventListener('resize',sync);
  const docDialog=make('dialog','diagram');
  const top=make('div','dialogbar'),label=make('strong'),close=make('button','','닫기'),area=make('div','pan');
  label.id='zoomname';area.tabIndex=0;
  docDialog.setAttribute('aria-labelledby','zoomname');top.append(label,close);docDialog.append(top,area);
  document.body.append(docDialog);
  close.onclick=()=>docDialog.close();
  docDialog.addEventListener('click',e=>{if(e.target===docDialog)docDialog.close()});
  docDialog.addEventListener('close',()=>{area.replaceChildren();document.documentElement.classList.remove('modalopen')});
  for(const svg of many('figure > svg, figure .scene > svg')){
    const title=svg.getAttribute('aria-label')||svg.querySelector('title')?.textContent||'연구 그림';
    const control=make('button','viewchart','그림 확대');
    control.setAttribute('aria-label',title+' 확대');control.setAttribute('aria-haspopup','dialog');
    const scene=svg.closest('.scene');
    (scene||svg).after(control);
    svg.addEventListener('click',e=>{if(!e.target.closest('a'))control.click()});
    control.onclick=()=>{
      const clone=svg.cloneNode(true);
      // Keep the original fragment identifiers unique when the figure is enlarged.
      for(const elem of many('[id]',clone)){
        const key=elem.id;
        for(const x of many('*',clone))for(const attr of Array.from(x.attributes))
          if(attr.value.includes('#'+key))attr.value=attr.value.replaceAll('#'+key,'#zoom-'+key);
        elem.id='zoom-'+key;
      }
      label.textContent=title;area.classList.toggle('dark',!!scene);
      area.replaceChildren(clone);docDialog.showModal();document.documentElement.classList.add('modalopen');
      area.scrollTo(0,0);
    };
  }
  for(const box of many('.movie.trio,.movie.event')){
    const isThree=box.classList.contains('trio');
    const names=isThree?['전체','기준','추가 학습','손끝 오차 반영']:['전체','현재 화면','첫 사진 비교'];
    const selector=make('div','views');selector.setAttribute('role','group');selector.setAttribute('aria-label','영상 확대 영역');
    names.forEach((name,k)=>{
      const b=make('button','',name);b.setAttribute('aria-pressed',String(k===0));
      b.onclick=()=>{
        box.dataset.panel=String(k);
        for(const item of selector.children)item.setAttribute('aria-pressed',String(item===b));
      };
      selector.append(b);
    });
    box.querySelector('.bar').after(selector);
  }
  // Group the timestamp and the action label without changing the seek target.
  for(const b of many('button[data-sec]')){
    const m=b.textContent.trim().match(/^([\d.]+초)\s*(.+)$/);
    if(m)b.replaceChildren(make('span','stamp',m[1]+'　'),document.createTextNode(m[2]));
  }
  document.documentElement.classList.add('enhanced');
})();

/* Reflow selected charts from their own text labels on narrow screens. */
(()=>{
  const cell=(parent,tag,value,css='')=>{
    const e=document.createElement(tag);e.textContent=value;e.className=css;parent.append(e);return e;
  };
  for(const svg of document.querySelectorAll('figure>svg')){
    const id=svg.closest('article')?.id;
    const v=Array.from(svg.querySelectorAll('text'),t=>t.textContent.trim());
    const wrapper=document.createElement('div');wrapper.className='chartrows';
    const grid=(head,rows,title)=>{
      const t=cell(wrapper,'table','','snapshot');
      if(title)t.createCaption().textContent=title;
      const h=t.createTHead().insertRow(),b=t.createTBody();
      for(const item of head)cell(h,'th',item).scope='col';
      for(const row of rows){
        const tr=b.insertRow();
        row.forEach((s,i)=>{const c=cell(tr,i?'td':'th',s);if(!i)c.scope='row'});
      }
      return t;
    };
    const parts=(arr,n)=>Array.from({length:arr.length/n},(_,i)=>arr.slice(n*i,n*i+n));
    if(id==='read2'&&v.length===19){
      for(let i=0;i<3;i++){
        const step=cell(wrapper,'div','','roleflow');
        cell(step,'span',v[i*5]);cell(step,'strong',v[i*5+2]);
        cell(step,'div',v[i*5+3]);cell(step,'div',v[i*5+4]);
        if(i<2)cell(step,'b','↓　'+v[16+i*2]);
      }
    }
    if(id==='read15'&&v.length===24){
      const t=grid(['검사 사진','검출','정답','오탐'],parts(v.slice(4),4),'불량 50개와 정상 50개');
      for(const r of t.tBodies[0].rows)r.cells[1].style.setProperty('--level',parseInt(r.cells[1].textContent)*2+'%');
    }
    if(id==='read20'&&v.length===12){
      const t=grid(['배치 결과','횟수'],parts(v,2));
      for(const r of t.tBodies[0].rows)r.cells[1].style.setProperty('--level',parseInt(r.cells[1].textContent)*100/72+'%');
    }
    if(id==='read27'&&v.length===25){
      for(let j=0;j<2;j++)grid(['모델','목표','실측'],parts(v.slice(5+9*j,14+9*j),3).map(x=>[x[2],x[0],x[1]]),v[23+j]+'  (mm)');
    }
    if(id==='read28'&&v.length===42){
      const t=grid(['항목',v[2],v[4],v[6]],parts(v,7).map(x=>[x[0],x[1],x[3],x[5]]),'24곳에서 조건을 충족한 횟수');
      for(const r of t.tBodies[0].rows)for(const c of [...r.cells].slice(1))c.style.setProperty('--level',Number(c.textContent)*100/24+'%');
    }
    if(id==='read33'&&v.length===64){
      for(const base of [0,32]){
        const t=grid(['관절',...v.slice(base+1,base+4)],parts(v.slice(base+4,base+32),4),v[base]+' 위치');
        for(const r of t.tBodies[0].rows)if(+r.cells[2].textContent>0.03)r.classList.add('lost');
      }
    }
    if(wrapper.hasChildNodes()){
      svg.after(wrapper);svg.classList.add('reflowed');
    }
  }
})();
