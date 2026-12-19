const $=q=>document.querySelector(q);

// 1. Theme toggle (Light -> Sepia -> Dark) — runs first on EVERY page!
const themeBtn=$('#theme-toggle');
if(themeBtn){
 const themes=['','sepia','dark'];
 const icons={'':'◐','sepia':'◑','dark':'☀'};
 const sync=()=>{const cur=document.documentElement.dataset.theme||'';themeBtn.textContent=icons[cur]||'◐'};
 sync();
 themeBtn.onclick=()=>{
  const cur=document.documentElement.dataset.theme||'';
  const next=themes[(themes.indexOf(cur)+1)%themes.length];
  if(next){document.documentElement.dataset.theme=next;localStorage.setItem('porf-theme',next)}
  else{delete document.documentElement.dataset.theme;localStorage.removeItem('porf-theme')}
  sync();
 };
}

// 2. Global keyboard shortcuts & active nav highlight
document.addEventListener('keydown',e=>{
 if(e.target.matches('textarea,input,button,select')||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==='/'){e.preventDefault();$('.header-search input')?.focus()}
 if(e.key==='m')$('[data-op=done]')?.click();
 if(e.key==='s')$('[data-op=star]')?.click();
 if(e.key==='1')$('[data-depth-btn=brief]')?.click();
 if(e.key==='2')$('[data-depth-btn=full]')?.click();
 if(e.key==='3')$('[data-depth-btn=sources]')?.click();
});
const page=location.pathname;
const active=page.startsWith('/a/')||page.startsWith('/s/')||page.startsWith('/read/')?'/':page.startsWith('/entity/')?'/entities':page.startsWith('/digest/')?'/digests':page==='/sources'?'/claims':page;
document.querySelectorAll('header .main-nav a, header .cab-link').forEach(a=>{if(a.pathname===active)a.setAttribute('aria-current','page')});

function reveal(){
 const target=document.getElementById(location.hash.slice(1));
 if(target?.matches('details')){target.open=true;target.scrollIntoView()}
}
addEventListener('hashchange',reveal);
reveal();

// 3. Article Reading View (/read/{id}) — guarded cleanly by #clip & #sources
const article=$('article[data-id]');
if(article&&$('#clip')){
 const post=async data=>{
  const r=await fetch('/action/'+article.dataset.id,{method:'POST',body:new URLSearchParams(data),keepalive:true});
  if(!r.ok)throw Error(await r.text());
 };
 document.querySelectorAll('[data-op]').forEach(b=>b.onclick=async()=>{
  const on=b.getAttribute('aria-pressed')!=='true';
  b.disabled=true;
  try{await post({op:b.dataset.op,value:+on});b.setAttribute('aria-pressed',String(on));b.textContent=on?b.dataset.on:b.dataset.off}
  catch(e){alert(e.message)}finally{b.disabled=false}
 });
 document.querySelectorAll('[data-remove]').forEach(b=>b.onclick=async()=>{
  if(confirm(T('Удалить заметку?'))){await post({op:'remove',value:b.dataset.remove});b.closest('.note').remove()}
 });
 let quote='';
 document.addEventListener('selectionchange',()=>{
  const s=getSelection();
  if(!s.isCollapsed&&article.contains(s.anchorNode)&&article.contains(s.focusNode)){
   quote=s.toString().slice(0,4000);$('#clip').hidden=false
  }else if(document.activeElement!==$('#clip'))$('#clip').hidden=true
 });
 $('#clip').onmousedown=e=>e.preventDefault();
 $('#clip').onclick=()=>{$('[name=quote]').value=quote;$('#clip').hidden=true;location.hash='notes';$('[name=note]').focus()};
 $('#note').onsubmit=async e=>{
  e.preventDefault();
  const op=e.submitter.value;
  const buttons=e.target.querySelectorAll('button');
  buttons.forEach(b=>b.disabled=true);
  $('output').textContent=op==='ask'?'Редакция читает статью…':'Сохраняем…';
  try{await post({op,...Object.fromEntries(new FormData(e.target))});location.replace('#notes');location.reload()}
  catch(err){$('output').textContent=err.message;buttons.forEach(b=>b.disabled=false)}
 };
 for(const el of document.querySelectorAll('.note blockquote')){
  const text=el.textContent.trim();
  if(!text)continue;
  for(const p of article.querySelectorAll('p')){
   const node=Array.from(p.childNodes).find(n=>n.nodeType===3&&n.data.includes(text));
   if(!node)continue;
   const start=node.data.indexOf(text);
   const range=document.createRange();
   range.setStart(node,start);range.setEnd(node,start+text.length);
   range.surroundContents(document.createElement('mark'));break;
  }
 }
 const srcEl=$('#sources');
 if(srcEl){
  const end=()=>Math.max(1,srcEl.offsetTop-innerHeight);
  if(!location.hash&&+article.dataset.progress>0&&+article.dataset.progress<100)scrollTo(0,end()*article.dataset.progress/100);
  let timer;
  addEventListener('scroll',()=>{
   const pos=scrollY;
   if(pos>end()+30)return;
   clearTimeout(timer);
   timer=setTimeout(()=>post({op:'progress',value:Math.min(100,Math.round(pos/end()*100))}).catch(()=>{}),350);
  });
 }
}

// 4. Background POST buttons
document.querySelectorAll('[data-post]').forEach(button=>button.onclick=async()=>{
 button.disabled=true;
 const status=button.closest('section,main')?.querySelector('output')||$('output');
 if(status)status.textContent='Обновляю ленты…';
 try{
  const res=await fetch(button.dataset.post,{method:'POST'});
  if(!res.ok)throw Error(await res.text());
  location.reload();
 }catch(e){if(status)status.textContent=e.message;button.disabled=false}
});

// 5. Async email subscription forms in footer/pages
document.querySelectorAll('form[data-ajax-sub]').forEach(f=>{
 f.onsubmit=async e=>{
  e.preventDefault();
  const btn=f.querySelector('button'), out=f.querySelector('output');
  if(btn)btn.disabled=true;
  if(out)out.textContent='Сохраняем…';
  try{
   const r=await fetch(f.action,{method:'POST',body:new URLSearchParams(new FormData(f))});
   if(out)out.textContent=await r.text();
   if(r.ok)f.reset();
  }catch{if(out)out.textContent='Сервер недоступен'}
  finally{if(btn)btn.disabled=false}
 };
});

// 6. PorfCMS Editorial Command Center (/desk, /desk/content, /desk/settings)
if($('.cabinet')||$('.mc-page')){
 const fmtAgo=ts=>{if(!ts)return 'ещё не запускалась';const d=Math.max(0,Math.floor(Date.now()/1000-ts));if(d<60)return 'только что';if(d<3600)return Math.floor(d/60)+' мин назад';if(d<86400)return Math.floor(d/3600)+' ч назад';return Math.floor(d/86400)+' дн назад'};
 const cleanErr=raw=>{
  if(!raw)return '';
  return raw.length>140?raw.slice(0,137)+'…':raw;
 };
 const mk=(tag,cls,txt)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e};
 const toast=msg=>{const el=$('#signal');if(!el)return;el.textContent=msg;el.classList.add('show');clearTimeout(el._t);el._t=setTimeout(()=>el.classList.remove('show'),6000)};

 // Tabs inside /desk
 const cabTabs=[...document.querySelectorAll('.cab-tab[data-cab]')];
 const cabPanes=[...document.querySelectorAll('.cab-pane')];
 function showPane(name){
  cabTabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.cab===name)));
  cabPanes.forEach(p=>p.hidden=p.dataset.pane!==name);
  history.replaceState(null,'','#'+name);
 }
 cabTabs.forEach(b=>b.onclick=()=>showPane(b.dataset.cab));
 const hashPane=location.hash.slice(1);
 if(cabPanes.some(p=>p.dataset.pane===hashPane))showPane(hashPane);

 // Order material drawer (Webhook -> Millwright / agents)
 const drawer=$('#mc-inv-drawer');
 $('#mc-open-inv')?.addEventListener('click',()=>{
  if(!drawer)return;
  drawer.hidden=!drawer.hidden;
  if(!drawer.hidden)drawer.querySelector('input[name=topic]')?.focus();
 });
 $('#mc-close-inv')?.addEventListener('click',()=>{if(drawer)drawer.hidden=true});

 // One-click Issue Request (Webhook edition.requested)
 $('#mc-build-btn')?.addEventListener('click',async e=>{
  const b=e.currentTarget;b.disabled=true;
  try{
   const r=await fetch('/build',{method:'POST'});
   toast(await r.text());
  }catch{toast('Сервер недоступен')}
  finally{b.disabled=false}
 });

 // AJAX submit only for forms that declare an inline <output> (standard POST+Redirect CMS forms submit natively!)
 for(const form of document.querySelectorAll('.cabinet form')){
  if(!form.querySelector('output'))continue;
  form.onsubmit=async e=>{
   e.preventDefault();
   const btn=e.submitter||form.querySelector('button[type=submit],button');
   const out=form.querySelector('output');
   if(btn)btn.disabled=true;
   if(out)out.textContent='Выполняется…';
   try{
    const r=await fetch(form.action,{method:'POST',body:new URLSearchParams(new FormData(form))});
    const txt=await r.text();
    if(out)out.textContent=txt;
    if(form.id==='investigate'&&r.ok){
     form.reset();if(drawer)drawer.hidden=true;toast(txt);
    }
   }catch{if(out)out.textContent='Сервер недоступен'}
   finally{if(btn)btn.disabled=false}
  };
 }

 // Delete reader feedback item
 document.querySelectorAll('[data-del-fb]').forEach(btn=>btn.onclick=async()=>{
  const id=btn.dataset.delFb;
  const r=await fetch('/desk/feedback/delete/'+id,{method:'POST'});
  if(r.ok)btn.closest('.fb-row')?.remove();
 });

 // Controls (pause/resume/backup)
 document.querySelectorAll('[data-control]').forEach(b=>b.onclick=async()=>{
  b.disabled=true;
  try{
   const r=await fetch('/control/'+b.dataset.control,{method:'POST'});
   if(!r.ok)throw Error(await r.text());
   if(b.dataset.control==='backup')toast('Резервная копия SQLite сохранена и проверена');
   else location.reload();
  }catch(e){toast(e.message)}
  finally{b.disabled=false}
 });

 // Delegated CMS actions
 $('.cabinet').addEventListener('click',async e=>{
  const unpub=e.target.closest('[data-unpublish]');
  if(unpub){
   if(!confirm('Снять статью с публикации?'))return;
   unpub.disabled=true;
   try{
    const r=await fetch('/desk/unpublish/'+encodeURIComponent(unpub.dataset.unpublish),{method:'POST'});
    const msg=await r.text();
    if(!r.ok)throw Error(msg);
    location.href='/desk';
   }catch(err){toast(err.message);unpub.disabled=false}
   return;
  }
  const jobBtn=e.target.closest('[data-run-job]');
  if(jobBtn){
   const name=jobBtn.dataset.runJob;
   jobBtn.disabled=true;
   try{
    const r=await fetch('/control/run/'+encodeURIComponent(name),{method:'POST'});
    if(!r.ok)throw Error(await r.text());
    toast('Запущена служба «'+name+'»');
    if(typeof updateDesk==='function')setTimeout(updateDesk,600);
   }catch(err){toast(err.message)}
   finally{setTimeout(()=>{jobBtn.disabled=false},1500)}
   return;
  }
  const jumpBtn=e.target.closest('[data-jump-tab]');
  if(jumpBtn){showPane(jumpBtn.dataset.jumpTab);return}
 });

 let streamFilter='all';
 const eventList=[];

 function renderServices(d){
  const box=$('#mc-services');if(!box)return;
  const list=d.services||[];
  box.replaceChildren();
  for(const s of list){
   const isRun=s.state==='running';
   const stCls=isRun?'is-run':(s.state==='error'?'is-err':(s.state==='done'?'is-ok':'is-muted'));
   const row=mk('div','mc-srv '+stCls);
   const left=mk('div','mc-srv-info');
   const head=mk('div','mc-srv-head');
   head.append(mk('span','mc-dot'),mk('b','',s.name));
   let sub='не запускалась';
   if(isRun)sub='выполняется сейчас…';
   else if(s.state==='error')sub='ошибка · '+cleanErr(s.detail);
   else if(s.at)sub=fmtAgo(s.at)+(s.detail?' · '+cleanErr(s.detail):'');
   else if(s.detail)sub=cleanErr(s.detail);
   left.append(head,mk('small','',sub));
   const btn=mk('button','btn-sm','Запустить');
   btn.type='button';btn.dataset.runJob=s.name;
   if(isRun){btn.disabled=true;btn.textContent='Идёт…'}
   row.append(left,btn);box.append(row);
  }
 }

 function renderEventFeed(){
  const box=$('#mc-event-feed');if(!box)return;
  const filtered=eventList.filter(ev=>streamFilter==='all'||ev.level==='error'||ev.level==='warn');
  const cnt=$('#mc-stream-count');
  if(cnt)cnt.textContent=eventList.length?'('+eventList.length+')':'';
  box.replaceChildren();
  if(!filtered.length){
   box.append(mk('p','muted-sm','Событий пока нет — поток подключён по SSE.'));
   return;
  }
  for(const ev of filtered.slice(0,40)){
   const row=mk('div','mc-ev '+(ev.level==='error'?'is-err':ev.level==='warn'?'is-warn':''));
   row.append(mk('time','',ev.time),mk('span','mc-ev-scope',ev.scope),mk('span','mc-ev-msg',ev.text));
   box.append(row);
  }
 }

 document.querySelectorAll('[data-sf]').forEach(b=>b.onclick=()=>{
  streamFilter=b.dataset.sf;
  document.querySelectorAll('[data-sf]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  renderEventFeed();
 });

 async function updateDesk(){
  if(!$('.mc-root'))return;
  try{
   const r=await fetch('/health');
   if(!r.ok)throw Error('Состояние недоступно');
   const d=await r.json();
   const activeTotal=(d.active||[]).length;
   const errJobs=(d.jobs||[]).filter(j=>j.state==='error').length;
   const badge=$('#mc-status-badge'), btxt=$('#mc-status-txt');
   if(badge&&btxt){
    badge.className='mc-badge '+(errJobs>0?'is-warn':activeTotal>0?'is-run':d.paused?'is-warn':'is-ok');
    btxt.textContent=errJobs>0?'Сбои служб ('+errJobs+')':activeTotal>0?'В работе ('+activeTotal+')':d.paused?'На паузе':($('.mc-root').dataset.scheduled==='true'?'Активен':'Ручной режим');
   }
   renderServices(d);
  }catch(e){toast(e.message)}
 }

 async function updateMillwright(){
  const box=$('#mc-millwright-box');
  if(!box)return;
  const escHtml=s=>String(s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
   const stageRu={
   ingest:'Подготовка',
   assignment_meeting:'Планёрка (отбор тем)',
   domain_triage:'Проверка первоисточника',
   triage_gate:'Фильтр качества',
   deep_research:'Глубокое исследование и триангуляция',
   publish_or_update:'Написание и публикация колонки',
   field_report:'Сбор досье и цитат',
   opposite_sides:'Дистилляция тезиса',
   draft_semaform:'Написание эссе',
   reality_check:'Фактчекинг и линтер',
   revise_draft:'Доработка текста',
   editor_signoff:'Ждёт утверждения редактора',
   publish:'Публикация',
   hunt_sources:'Разведка и проверка источников',
   done:'Завершено'
  };
  const statusRu={running:'В работе',in_progress:'В работе',queued:'В очереди',done:'Готово',completed:'Готово',error:'Ошибка',failed:'Ошибка',waiting:'Ждёт решения'};
  try{
   const d=await (await fetch('/desk/millwright-status')).json();
   const mwLink=$('#mc-mw-link');
   if(mwLink&&d.base){mwLink.href=d.base;mwLink.target='_blank';mwLink.rel='noreferrer'}
   if(!d.connected){
    box.innerHTML='<p class="mw-err">Millwright не отвечает ('+escHtml(d.base||'http://127.0.0.1:7420')+'). Проверьте службу <code>mill serve</code>.</p>';
    return;
   }
   const orders=(d.orders||[]).slice(0,8);
   const runs=d.runs||[];
   const runById=Object.fromEntries(runs.map(r=>[r.run_id,r]));
   if(!orders.length&&!runs.length){
    box.innerHTML='<p class="muted-sm">Millwright подключён и свободен — ожидает следующую планёрку или заказ.</p>';
    return;
   }
   const activeCnt=orders.filter(o=>o.status==='running'||o.status==='in_progress'||o.status==='queued').length;
   const lastErr=orders.find(o=>o.status==='error'||o.status==='failed');
   let summary='';
   if(activeCnt>0){
    summary='<div class="mw-summary is-running"><b>● В работе сейчас: '+activeCnt+'</b> · обновляется каждые 10 сек</div>';
   }else if(lastErr&&orders[0]===lastErr){
    summary='<div class="mw-summary is-error"><b>▲ Последний запуск завершился ошибкой</b> ('+fmtAgo(lastErr.updated_at)+')</div>';
   }else{
    summary='<div class="mw-summary is-done"><b>✓ Редакция свободна</b> · ждёт следующую плановую планёрку (раз в 3 ч) или ручной запуск</div>';
   }
   const statusCls=st=>st==='running'||st==='in_progress'?'is-running':st==='done'||st==='completed'?'is-done':st==='error'||st==='failed'?'is-error':'';
   let html=summary+'<div class="mw-strip">';
   for(const o of orders.slice(0,6)){
    const run=o.assigned_run_id?runById[o.assigned_run_id]:null;
    const st=(run&&run.status)||o.status||'queued';
    const stageKey=run&&run.state?run.state:'';
    const stageLbl=stageRu[stageKey]||stageKey;
    const ts=(run&&run.updated_at)||o.updated_at||o.created_at;
    const steps=run&&run.requests?run.requests+' шагов':'';
    const errText=(st==='error'||st==='failed')?(o.note||o.error||(run&&run.note)||''):'';
    const meta=[statusRu[st]||st,stageLbl,steps,ts?fmtAgo(ts):''].filter(Boolean).join(' · ');
    html+='<div class="mw-card '+statusCls(st)+'"><b>'+escHtml(o.title||o.graph_id)+'</b><small>'+escHtml(meta)+'</small>'+(errText?'<div class="mw-err">'+escHtml(cleanErr(errText))+'</div>':'')+'</div>';
   }
   html+='</div>';
   box.innerHTML=html;
  }catch{
   box.innerHTML='<p class="mw-err">Не удалось получить диагностику Millwright.</p>';
  }
 }

 if($('.mc-root')){
  updateDesk();
  updateMillwright();
  setInterval(()=>{if(!document.hidden){updateDesk();updateMillwright()}},10000);
  const es=new EventSource('/stream/events');
  es.addEventListener('journal',e=>{
   try{
    const ev=JSON.parse(e.data);
    if(ev.level==='error'||ev.scope==='job'||ev.scope==='cms'||ev.scope==='seismo'||ev.scope==='alert'){
     eventList.unshift({time:new Date(ev.at).toLocaleTimeString(),scope:ev.scope,text:ev.msg,level:ev.level});
     if(eventList.length>60)eventList.pop();
     renderEventFeed();
     if(ev.scope==='job')updateDesk();
    }
   }catch{}
  });
 }
}

// 7. Dedicated /pulse page filters & hearting
if($('#wire')){
 const items=[...document.querySelectorAll('.wireitem')];
 const filters=['#topic','#window','#kind','#wire-search'].map($);
 const [topic,period,kind,search]=filters;
 const message=$('#message');
 let limit=24;
 const buttons=id=>document.querySelectorAll('[data-heart="'+id+'"]');
 function update(){
  let count=0;
  const cutoff=Date.now()/1000-Number(period.value)*86400;
  for(const item of items){
   const d=item.dataset;
   const match=+d.stamp>=cutoff&&(!topic.value||d.tags.split(' ').includes(topic.value))&&(!kind.value||d.type===kind.value)&&item.textContent.toLowerCase().includes(search.value.trim().toLowerCase());
   item.hidden=!match||++count>limit;
  }
  $('#total').textContent=count?'Показано · '+Math.min(count,limit)+' из '+count:'Ничего не найдено.';
  $('#wire-more')&&($('#wire-more').hidden=count<=limit);
 }
 filters.filter(Boolean).forEach(f=>f.oninput=()=>{limit=24;update()});
 if($('#wire-more'))$('#wire-more').onclick=()=>{limit+=24;update()};
 document.addEventListener('click',async e=>{
  const sb=e.target.closest('[data-sig-act]');
  if(sb){
   const card=sb.closest('[data-sig-key]');
   if(!card)return;
   sb.disabled=true;
   const r=await fetch('/signals/status',{method:'POST',body:new URLSearchParams({key:card.dataset.sigKey,status:sb.dataset.sigAct})});
   if(r.ok)card.remove(); else sb.disabled=false;
   return;
  }
 });
 update();
 document.addEventListener('submit',async e=>{
  const f=e.target.closest('form[action="/investigate"]');
  if(!f)return;
  e.preventDefault();
  const btn=f.querySelector('button');
  const orig=btn?.textContent||'';
  if(btn){btn.disabled=true;btn.textContent='…'}
  try{
   const r=await fetch('/investigate',{method:'POST',body:new URLSearchParams(new FormData(f))});
   const txt=await r.text();
   if(message)message.textContent=txt;
   if(btn)btn.textContent=r.ok?'✓':'!';
   if(!r.ok&&btn)setTimeout(()=>{btn.disabled=false;btn.textContent=orig},1800);
  }catch{
   if(message)message.textContent='Сервер недоступен';
   if(btn){btn.disabled=false;btn.textContent=orig}
  }
 });
 document.addEventListener('click',async e=>{
  const b=e.target.closest('[data-heart]');if(!b)return;
  const id=b.dataset.heart, on=b.getAttribute('aria-pressed')!=='true';
  buttons(id).forEach(btn=>btn.disabled=true);
  try{
   const r=await fetch('/pulse/like/'+id,{method:'POST',body:new URLSearchParams({value:+on})});
   if(!r.ok)throw Error('Не удалось изменить заявку');
   buttons(id).forEach(btn=>{btn.textContent=on?'♥':'♡';btn.setAttribute('aria-pressed',String(on))});
   const lc=$('#like-count');
   if(lc){
    const cur=Math.max(0,(parseInt(lc.textContent||'0',10)||0)+(on?1:-1));
    lc.textContent=String(cur);
   }
   const queue=$('#queue');
   if(queue){
    const existing=queue.querySelector('[data-heart="'+id+'"]')?.closest('.request');
    if(!on&&existing){existing.remove()}
    else if(on&&!existing){
     const row=b.closest('.wireitem');
     const link=row?.querySelector('a');
     if(link){
      queue.querySelector('p')?.remove();
      const req=document.createElement('div');req.className='request';
      const a=document.createElement('a');a.href=link.href;a.target='_blank';a.rel='noreferrer';a.textContent=link.textContent;
      const hb=document.createElement('button');hb.className='heart';hb.dataset.heart=id;hb.setAttribute('aria-pressed','true');hb.textContent='♥';
      req.append(a,hb);queue.prepend(req);
     }
    }
   }
  }catch(err){if(message)message.textContent=err.message}
  finally{buttons(id).forEach(btn=>btn.disabled=false)}
 });
 $('#refresh-wire')?.addEventListener('click',async e=>{
  e.target.disabled=true;message.textContent='Проверяю источники…';
  try{const r=await fetch('/pulse/refresh',{method:'POST'});if(!r.ok)throw Error(await r.text());location.reload()}
  catch(err){message.textContent=err.message;e.target.disabled=false}
 });
}

// 8. Журнал редакции (/journal) — живой лог
if($('#jn-rows')){
 const rows=$('#jn-rows'),form=$('#jn-filter');
 const html=async url=>(await fetch(url)).text();
 const query=after=>'/journal/rows?'+new URLSearchParams({...Object.fromEntries(new FormData(form)),after});
 const reload=async()=>{rows.innerHTML=await html(query(0))};
 form.oninput=reload;
 form.onsubmit=e=>{e.preventDefault();reload()};
 rows.onclick=async e=>{
  const tr=e.target.closest('tr[data-detail]');if(!tr)return;
  const next=tr.nextElementSibling;
  if(next?.classList.contains('jn-detail'))next.remove();
  else tr.insertAdjacentHTML('afterend',await html('/journal/'+tr.dataset.id));
 };
 const es=new EventSource('/stream/events');
 es.addEventListener('journal',e=>{
  if(!form.live.checked)return;
  try{
   const ev=JSON.parse(e.data);
   const fd=Object.fromEntries(new FormData(form));
   if(fd.level&&(fd.level==='error'?ev.level!=='error':(fd.level==='warn'&&ev.level==='info')))return;
   if(fd.scope&&ev.scope!==fd.scope)return;
   if(fd.q&&!(ev.msg+' '+ev.ctx).toLowerCase().includes(fd.q.toLowerCase()))return;
   const tr=document.createElement('tr');
   tr.className=ev.level;tr.dataset.id=ev.id;
   if(ev.detail)tr.dataset.detail='';
   const t=new Date(ev.at).toLocaleTimeString();
   tr.innerHTML='<td class="jt"></td><td class="jl"></td><td class="js"></td><td class="jm"></td>';
   tr.children[0].textContent=t;
   tr.children[1].textContent=ev.level;
   tr.children[2].textContent=ev.scope;
   if(ev.ctx){const b=document.createElement('b');b.textContent=ev.ctx+' ';tr.children[3].append(b)}
   tr.children[3].append(document.createTextNode(ev.msg));
   rows.prepend(tr);
   while(rows.children.length>250)rows.lastElementChild.remove();
  }catch{}
 });
}

// 7b. Living Vertical Intelligence UI (Hero 30s toggle, Feed filters, Liquid depth sync, Reading bar, Entities filter, Copy MD & Story Q&A)
const heroTldrBtn=$('#hero-tldr-btn'), heroTldr=$('#hero-tldr');
if(heroTldrBtn&&heroTldr){
 heroTldrBtn.onclick=()=>{
  const open=heroTldr.hidden;
  heroTldr.hidden=!open;
  heroTldrBtn.setAttribute('aria-expanded',String(open));
  heroTldrBtn.textContent=open?'Скрыть тезисы':'Тезисы · 30 сек';
 };
}

const storyGrid=$('#front-story-grid');
if(storyGrid){
 const cards=[...storyGrid.querySelectorAll('.story-card')];
 const tabs=[...document.querySelectorAll('[data-feed-filter]')];
 const cnt=$('#feed-visible-count');
 tabs.forEach(t=>t.onclick=()=>{
  const f=t.dataset.feedFilter;
  tabs.forEach(x=>x.setAttribute('aria-pressed',String(x===t)));
  let shown=0;
  for(const c of cards){
   const match=f==='all'||c.dataset.fmt===f;
   c.hidden=!match;
   if(match)shown++;
  }
  if(cnt)cnt.textContent=shown+' материалов';
 });
}

const allDepthBtns=[...document.querySelectorAll('[data-depth-btn]')];
const allDepthPanes=[...document.querySelectorAll('[data-depth]')];
if(allDepthBtns.length&&allDepthPanes.length){
 const setDepth=d=>{
  allDepthBtns.forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.depthBtn===d)));
  allDepthPanes.forEach(p=>p.hidden=p.dataset.depth!==d);
 };
 allDepthBtns.forEach(b=>b.onclick=()=>setDepth(b.dataset.depthBtn));
}

const progBar=$('#read-progress');
if(progBar){
 const onScroll=()=>{
  const max=Math.max(1,document.documentElement.scrollHeight-innerHeight);
  progBar.style.width=Math.min(100,Math.max(0,scrollY*100/max))+'%';
 };
 addEventListener('scroll',onScroll,{passive:true});
 onScroll();
}

const entGrid=$('#ent-grid');
if(entGrid){
 const cards=[...entGrid.querySelectorAll('.ent-card')];
 const tabs=[...document.querySelectorAll('[data-ent-kind]')];
 const search=$('#ent-search');
 let curKind='all';
 const applyEnt=()=>{
  const q=(search?.value||'').trim().toLowerCase();
  for(const c of cards){
   const ok=(curKind==='all'||c.dataset.kind===curKind)&&(!q||(c.dataset.name||'').includes(q));
   c.hidden=!ok;
  }
 };
 tabs.forEach(t=>t.onclick=()=>{
  curKind=t.dataset.entKind;
  tabs.forEach(x=>x.setAttribute('aria-pressed',String(x===t)));
  applyEnt();
 });
 search?.addEventListener('input',applyEnt);
}

document.querySelectorAll('[data-copy-md]').forEach(b=>b.onclick=async()=>{
 const orig=b.innerHTML;
 try{
  const r=await fetch(b.dataset.copyMd);
  if(!r.ok)throw Error('HTTP '+r.status);
  await navigator.clipboard.writeText(await r.text());
  b.textContent='Markdown скопирован';
 }catch{b.textContent='Не удалось скопировать'}
 setTimeout(()=>{b.innerHTML=orig},2200);
});

document.querySelectorAll('[data-copy-text]').forEach(b=>b.onclick=async()=>{
 const orig=b.textContent;
 try{
  await navigator.clipboard.writeText(b.dataset.copyText);
  b.textContent='Скопировано';
 }catch{b.textContent='Ошибка'}
 setTimeout(()=>{b.textContent=orig},2000);
});

const claimLedger=$('#claims-ledger');
if(claimLedger){
 const rows=[...claimLedger.querySelectorAll('[data-claim-status]')];
 const tabs=[...document.querySelectorAll('[data-claim-filter]')];
 tabs.forEach(t=>t.onclick=()=>{
  const f=t.dataset.claimFilter;
  tabs.forEach(x=>x.setAttribute('aria-pressed',String(x===t)));
  for(const r of rows)r.hidden=!(f==='all'||r.dataset.claimStatus===f);
 });
}

const askForm=$('#story-ask-form');
if(askForm){
 askForm.onsubmit=async e=>{
  e.preventDefault();
  const btn=askForm.querySelector('button'), out=askForm.querySelector('output');
  const qInput=askForm.querySelector('input[name="question"]');
  const qVal=(qInput?.value||'').trim();
  if(btn)btn.disabled=true;
  if(out)out.textContent='Передаём вопрос редакции…';
  try{
   const r=await fetch(askForm.action,{method:'POST',body:new URLSearchParams(new FormData(askForm))});
   const txt=await r.text();
   if(out)out.textContent=txt;
   if(r.ok&&qVal){
    const item=document.createElement('div');
    item.className='qa-item qa-pending';
    const b=document.createElement('b');b.textContent='В: '+qVal;
    const p=document.createElement('p');p.textContent='Редакция проверяет первоисточники — ответ появится здесь после верификации.';
    item.append(b,p);
    askForm.before(item);
    askForm.reset();
   }
  }catch{if(out)out.textContent='Сервер недоступен'}
  finally{if(btn)btn.disabled=false}
 };
}

// Interactive [1] footnote citation popover (links directly to Claim Graph / Source Vault)
let activePop=null;
function closePop(){if(activePop){activePop.remove();activePop=null}}
document.addEventListener('click',e=>{
 const ref=e.target.closest('a.ref[data-cite-quote]');
 if(!ref){if(activePop&&!e.target.closest('.cite-popover'))closePop();return}
 const q=ref.dataset.citeQuote||'';
 if(!q)return;
 e.preventDefault();
 closePop();
 const pop=document.createElement('div');
 pop.className='cite-popover';
 const head=document.createElement('div');head.className='cp-head';
 const st=document.createElement('span');st.textContent=ref.dataset.citeStatus||'Первоисточник';
 const cl=document.createElement('button');cl.type='button';cl.className='cp-close';cl.textContent='×';cl.onclick=closePop;
 head.append(st,cl);
 const bq=document.createElement('blockquote');bq.textContent='«'+q+'»';
 pop.append(head,bq);
 if(ref.dataset.citeUrl){
  const a=document.createElement('a');a.href=ref.dataset.citeUrl;a.target='_blank';a.rel='noreferrer';
  a.textContent=(ref.dataset.citeSrc||'Открыть первоисточник')+' ↗';
  pop.append(a);
 }
 document.body.append(pop);
 const r=ref.getBoundingClientRect();
 const top=Math.max(12,Math.min(window.innerHeight-pop.offsetHeight-12,r.bottom+8));
 const left=Math.max(12,Math.min(window.innerWidth-pop.offsetWidth-12,r.left-40));
 pop.style.top=top+'px';pop.style.left=left+'px';
 activePop=pop;
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closePop()});

// 8. Язык интерфейса: подписи, которые скрипт вставляет на лету, переводятся тем же словарём,
// что и страница на сервере (src/i18n.rs): целая подпись, шаблон с местами {1}, части через « · ».
const rules=(L.patterns||[]).map(([k,v])=>[new RegExp('^'+k.replace(/[.*+?^$()|[\]\\]/g,'\\$&').replace(/\{\d#\}/g,'([\\d.,:/ \u00a0-]+)').replace(/\{\d\}/g,'(.+?)')+'$'),v]);
function say(t,depth=3){
  if(L.exact&&t in L.exact)return L.exact[t];
  if(!depth)return null;
  for(const [re,v] of rules){const m=t.match(re);if(m)return v.replace(/\{(\d)\}/g,(_,n)=>say(m[n],depth-1)??m[n])}
  for(const sep of [' · ',' \u00a0 / \u00a0 ',' — ']){
    const parts=t.split(sep),done=parts.map(p=>say(p,depth-1));
    if(parts.length>1&&done.some(x=>x!==null))return parts.map((p,i)=>done[i]??p).join(sep);
  }
  return null;
}
function T(t){return say(t)??t}
if(rules.length||Object.keys(L.exact||{}).length){
  const tr=n=>{
    if(n.nodeType===3){const t=n.data.trim(),x=t&&say(t);if(x&&x!==t)n.data=n.data.replace(t,x)}
    else if(n.nodeType===1&&!/^(SCRIPT|STYLE)$/.test(n.tagName)){
      for(const a of ['placeholder','aria-label','title']){const v=n.getAttribute(a),x=v&&say(v);if(x)n.setAttribute(a,x)}
      n.childNodes.forEach(tr);
    }
  };
  new MutationObserver(ms=>ms.forEach(m=>m.type==='characterData'?tr(m.target):m.addedNodes.forEach(tr))).observe(document.body,{subtree:true,childList:true,characterData:true});
}
