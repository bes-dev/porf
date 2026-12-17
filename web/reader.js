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
});
const page=location.pathname;
const active=page.startsWith('/essay/')?'/essays':/^\/(read|issue|section)\//.test(page)||page==='/section'?'/archive':page;
document.querySelectorAll('header a').forEach(a=>{if(a.pathname===active)a.setAttribute('aria-current','page')});

function reveal(){
 const target=document.getElementById(location.hash.slice(1));
 if(target?.matches('details')){target.open=true;target.scrollIntoView()}
 if(location.hash.startsWith('#column-')){
  const col=document.getElementById(location.hash.slice(1));
  if(col?.closest('details')){col.closest('details').open=true;col.scrollIntoView()}
 }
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

// 4. Essays language toggle & background POST buttons
document.querySelectorAll('[data-lang]').forEach(button=>button.onclick=()=>{
 document.querySelectorAll('[data-lang]').forEach(b=>{
  b.setAttribute('aria-pressed',String(b===button));
  document.getElementById(b.dataset.lang).hidden=b!==button;
 });
});
document.querySelectorAll('[data-post]').forEach(button=>button.onclick=async()=>{
 button.disabled=true;
 const status=button.closest('section,main')?.querySelector('output')||$('output');
 if(status)status.textContent=button.dataset.post.startsWith('/translate/')?'Перевод может занять несколько минут. Вкладку можно закрыть.':'Обновляю ленты…';
 try{
  const res=await fetch(button.dataset.post,{method:'POST'});
  if(!res.ok)throw Error(await res.text());
  location.reload();
 }catch(e){if(status)status.textContent=e.message;button.disabled=false}
});

// 5. Homepage Unified Right-Hand «ПУЛЬС» Live Rail
if($('#tweetstream')){
 const tweets=[...document.querySelectorAll('#tweets .ss-entry')];
 const tabs=[...document.querySelectorAll('.stream-tabs button')];
 const qInput=$('#stream-q');
 const scrollBox=$('.pr-scroll');
 const countEl=$('#wire-count');
 let activeTab='all', activeTopic='';

 function renderTweets(){
  const q=(qInput?.value||'').trim().toLowerCase();
  let total=0;
  tabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.tab===activeTab)));
  document.querySelectorAll('[data-topic-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.topicFilter===activeTopic)));
  for(const el of tweets){
   const k=el.dataset.kind, liked=el.dataset.liked==='true', tags=(el.dataset.tags||'').split(' ');
   const tabOk=activeTab==='all'
    ||(activeTab==='news'&&(k==='news'||k==='essay'))
    ||(activeTab==='mine'&&(liked||k==='note'))
    ||k===activeTab;
   const topicOk=!activeTopic||tags.includes(activeTopic);
   const qOk=!q||el.textContent.toLowerCase().includes(q);
   const match=tabOk&&topicOk&&qOk;
   el.hidden=!match;
   if(match)total++;
  }
  if(countEl)countEl.textContent=String(total);
  if(scrollBox)scrollBox.scrollTop=0;
 }

 tabs.forEach(b=>b.onclick=()=>{activeTab=b.dataset.tab;renderTweets()});
 document.querySelectorAll('[data-topic-filter]').forEach(b=>b.onclick=()=>{
  activeTopic=activeTopic===b.dataset.topicFilter?'':b.dataset.topicFilter;
  renderTweets();
 });
 if(qInput)qInput.oninput=()=>renderTweets();
 renderTweets();

 const composer=$('#composer');
 $('#toggle-composer')?.addEventListener('click',()=>{
  if(!composer)return;
  composer.hidden=!composer.hidden;
  if(!composer.hidden)composer.querySelector('textarea')?.focus();
 });
 if(composer){
  composer.onsubmit=async e=>{
   e.preventDefault();
   const mode=e.submitter?.value||'note';
   const btns=composer.querySelectorAll('button');
   btns.forEach(b=>b.disabled=true);
   $('#composer-out').textContent=mode==='investigate'?'Отправляю в редакцию…':'Сохраняю…';
   try{
    const fd=new FormData(composer);fd.set('mode',mode);
    const r=await fetch(composer.action,{method:'POST',body:new URLSearchParams(fd)});
    const txt=await r.text();
    if(!r.ok)throw Error(txt);
    $('#composer-out').textContent=txt;
    setTimeout(()=>location.reload(),600);
   }catch(err){$('#composer-out').textContent=err.message;btns.forEach(b=>b.disabled=false)}
  };
 }

 $('#home-refresh')?.addEventListener('click',async e=>{
  const btn=e.currentTarget;btn.disabled=true;btn.textContent='…';
  try{await fetch('/pulse/refresh',{method:'POST'});location.reload()}
  catch{btn.disabled=false;btn.textContent='↻'}
 });

 $('#tweetstream').addEventListener('click',async e=>{
  const hb=e.target.closest('[data-heart]');
  if(hb){
   const id=hb.dataset.heart, on=hb.getAttribute('aria-pressed')!=='true';
   hb.disabled=true;
   try{
    const r=await fetch('/pulse/like/'+id,{method:'POST',body:new URLSearchParams({value:+on})});
    if(!r.ok)throw Error('Ошибка');
    hb.setAttribute('aria-pressed',String(on));
    hb.textContent=on?'♥':'♡';
    const card=hb.closest('.ss-entry');
    if(card)card.dataset.liked=String(on);
   }finally{hb.disabled=false}
   return;
  }
  const sb=e.target.closest('[data-save]');
  if(sb){
   const id=sb.dataset.save, on=sb.getAttribute('aria-pressed')!=='true';
   sb.disabled=true;
   try{
    const r=await fetch('/stream/save/'+id,{method:'POST',body:new URLSearchParams({value:+on})});
    if(r.ok){sb.setAttribute('aria-pressed',String(on));sb.textContent=on?'★':'☆'}
   }finally{sb.disabled=false}
   return;
  }
  const db=e.target.closest('[data-dig]');
  if(db){
   const id=db.dataset.dig;
   db.disabled=true;db.textContent='…';
   try{
    const r=await fetch('/stream/investigate/'+id,{method:'POST'});
    db.textContent=r.ok?'✓':'!';
    db.title=await r.text();
   }catch{db.disabled=false;db.textContent='⚡'}
   return;
  }
  const del=e.target.closest('[data-del-note]');
  if(del){
   const id=del.dataset.delNote;
   if(!confirm(T('Удалить заметку из ленты?')))return;
   const r=await fetch('/stream/delete/'+id,{method:'POST'});
   if(r.ok){del.closest('.ss-entry')?.remove();renderTweets()}
  }
 });

 const dl=$('.front-stage');
 const latest=Number(dl?.dataset.latest||0);
 const pill=$('#new-tweets');
 if(pill){
  pill.onclick=()=>location.reload();
  setInterval(async()=>{
   if(document.hidden)return;
   try{
    const d=await (await fetch('/stream/check?since='+latest)).json();
    if(d.count>0){pill.hidden=false;pill.textContent='↑ Новые публикации: '+d.count+' — показать'}
   }catch{}
  },45000);
 }
}

// 6. Newsroom Mission Control (/desk) & Live Run Inspector (/runs/{id})
if($('.cabinet')){
 const STAGE_RU={
  ingest:'Стартовые источники',field_report:'Полевая разведка',verify_vault:'Проверка цитат',
  viable_check:'Отбор',beat_sheet:'Драматургия',draft:'Черновик',qa_loop:'Цикл ОТК',
  lint_check:'Линтер стиля',factcheck:'Фактчекер',qa_gate:'Вердикт ОТК',qa_route:'Маршрут ОТК',
  surgical_fix:'Точечная правка',final_route:'Итог ОТК',polish:'Заголовок и лид',
  approval_check:'Проверка HITL',human_review:'Ручное утверждение',publish:'Публикация',
  gather:'Сбор лент',ideas:'Планёрка',plan:'План номера',write:'Написание статей',
  extras:'Очерки и лайки',cover:'Обложка',audit:'Аудит лент',search:'Поиск лент',
  probe:'Проверка кандидатов',found:'Отбор',connect:'Подключение',done:'Готово',rejected:'Отклонено',idle:'Без изменений'
 };
 const STATUS_RU={
  running:['В работе','is-run'],done:['Готово','is-ok'],waiting_human:['Ждёт проверки','is-warn'],
  approved:['Утверждено','is-run'],rejected:['Отклонено ОТК','is-err'],error:['Ошибка','is-err'],
  interrupted:['Прервано','is-warn'],cancelled:['Отменено','is-muted']
 };
 const GRAPH_STAGES={
  'porf-edition':['gather','ideas','plan','write','extras','cover','publish','done'],
  'porf-scout':['audit','search','probe','connect','done'],
  'porf-newsroom':['ingest','field_report','verify_vault','beat_sheet','draft','qa_loop','polish','publish','done']
 };
 const GRAPH_RU={'porf-edition':'Выпуск','porf-scout':'Разведка','porf-newsroom':'Статья'};
 const fmtDur=s=>{s=Math.max(0,Math.floor(s));if(s<60)return s+' с';if(s<3600)return Math.floor(s/60)+' м '+(s%60)+' с';return Math.floor(s/3600)+' ч '+Math.floor((s%3600)/60)+' м'};
 const fmtAgo=ts=>{if(!ts)return 'ещё не запускалась';const d=Math.max(0,Math.floor(Date.now()/1000-ts));if(d<60)return 'только что';if(d<3600)return Math.floor(d/60)+' мин назад';if(d<86400)return Math.floor(d/3600)+' ч назад';return Math.floor(d/86400)+' дн назад'};
 const cleanErr=raw=>{
  if(!raw)return '';
  const m=raw.match(/"message"\s*:\s*"([^"]+)"/);
  const s=m?m[1]:raw;
  return s.length>140?s.slice(0,137)+'…':s;
 };
 const mk=(tag,cls,txt)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e};
 const toast=msg=>{const el=$('#signal')||$('#run-act-out');if(!el)return;el.textContent=msg;el.classList.add('show');clearTimeout(el._t);el._t=setTimeout(()=>el.classList.remove('show'),6000)};

 // Tabs inside /desk
 const cabTabs=[...document.querySelectorAll('.cab-tab')];
 const cabPanes=[...document.querySelectorAll('.cab-pane')];
 function showPane(name){
  cabTabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.cab===name)));
  cabPanes.forEach(p=>p.hidden=p.dataset.pane!==name);
  history.replaceState(null,'','#'+name);
 }
 cabTabs.forEach(b=>b.onclick=()=>showPane(b.dataset.cab));
 const hashPane=location.hash.slice(1);
 if(cabPanes.some(p=>p.dataset.pane===hashPane))showPane(hashPane);

 // Investigation drawer toggle
 const drawer=$('#mc-inv-drawer');
 $('#mc-open-inv')?.addEventListener('click',()=>{
  if(!drawer)return;
  drawer.hidden=!drawer.hidden;
  if(!drawer.hidden)drawer.querySelector('input[name=topic]')?.focus();
 });
 $('#mc-close-inv')?.addEventListener('click',()=>{if(drawer)drawer.hidden=true});

 // One-click Issue Build button
 $('#mc-build-btn')?.addEventListener('click',async e=>{
  const b=e.currentTarget;b.disabled=true;
  try{
   const r=await fetch('/build',{method:'POST'});
   toast(await r.text());
   if(typeof updateDesk==='function')updateDesk();
  }catch{toast('Сервер недоступен')}
  finally{b.disabled=false}
 });

 // Generic AJAX submit for forms in cabinet (except special ones handled explicitly)
 for(const form of document.querySelectorAll('.cabinet form')){
  if(form.id==='desk-add-src'||form.id==='desk-opml')continue;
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
     if(typeof updateDesk==='function')setTimeout(updateDesk,400);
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

 // Delegated Run actions (approve / cancel / retry) — works on BOTH /desk and /runs/{id}!
 $('.cabinet').addEventListener('click',async e=>{
  const btn=e.target.closest('[data-run-act]');
  if(btn){
   btn.disabled=true;
   try{
    const r=await fetch('/runs/'+encodeURIComponent(btn.dataset.runId)+'/'+btn.dataset.runAct,{method:'POST'});
    toast(await r.text());
    if($('.run-inspector'))setTimeout(()=>refreshInspector(),700);
    else if(typeof updateDesk==='function')setTimeout(updateDesk,700);
   }catch(err){toast(err.message);btn.disabled=false}
   return;
  }
  const rep=e.target.closest('[data-run-replay]');
  if(rep){
   if(!confirm('Перезапустить прогон с этапа «'+rep.dataset.runReplay+'»? Артефакты предыдущих этапов сохранятся.'))return;
   rep.disabled=true;
   try{
    const r=await fetch('/runs/'+encodeURIComponent(rep.dataset.runId)+'/replay/'+encodeURIComponent(rep.dataset.runReplay),{method:'POST'});
    toast(await r.text());
    if($('.run-inspector'))setTimeout(()=>refreshInspector(),700);
   }catch(err){toast(err.message);rep.disabled=false}
   return;
  }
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

 // Sources & Models panel delegation inside /desk#sources
 const obsPanel=$('#mc-obs-panel');
 async function refreshObsPanel(){
  if(!obsPanel)return;
  const r=await fetch('/desk/obs-panel');
  if(r.ok)obsPanel.innerHTML=await r.text();
 }
 if(obsPanel){
  obsPanel.addEventListener('click',async e=>{
   const sf=e.target.closest('[data-src-filter]');
   if(sf){
    const mode=sf.dataset.srcFilter;
    sf.parentElement.querySelectorAll('[data-src-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===sf)));
    obsPanel.querySelectorAll('tr[data-src-state]').forEach(tr=>{tr.hidden=mode!=='all'&&tr.dataset.srcState!==mode});
    return;
   }
   const ch=e.target.closest('[data-ch]');
   if(!ch)return;
   ch.disabled=true;
   if(ch.dataset.ch==='test'){
    const r=await fetch('/channels/test',{method:'POST',body:new URLSearchParams({url:ch.dataset.url,action:'test'})});
    const msg=await r.text();
    ch.title=msg;toast(ch.dataset.url+': '+msg);ch.disabled=false;
   }else{
    await fetch('/channels',{method:'POST',body:new URLSearchParams({url:ch.dataset.url,action:ch.dataset.ch})});
    await refreshObsPanel();
   }
  });
  obsPanel.addEventListener('submit',async e=>{
   if(e.target.id==='desk-add-src'){
    e.preventDefault();
    const url=e.target.url.value;
    const r=await fetch('/channels',{method:'POST',body:new URLSearchParams({url,action:'active'})});
    const out=$('#desk-src-out');
    if(out)out.textContent=r.ok?'Подключён':await r.text();
    if(r.ok){e.target.reset();await refreshObsPanel()}
   }else if(e.target.id==='desk-opml'){
    e.preventDefault();
    const out=e.target.querySelector('output');
    if(out)out.textContent='Импортирую…';
    const r=await fetch('/opml/import',{method:'POST',body:new URLSearchParams(new FormData(e.target))});
    if(out)out.textContent=await r.text();
    if(r.ok){e.target.reset();await refreshObsPanel()}
   }
  });
 }

 // Mission Control (/desk) live dashboard state & rendering
 let lastHealth=null, runFilter='all', streamFilter='all';
 const liveRunMsg=new Map();
 const eventList=[];

 function renderRunCard(fr,nowTs){
  const [stTxt,stCls]=STATUS_RU[fr.status]||[fr.status,'is-muted'];
  const card=mk('div','run-card '+stCls);
  card.dataset.runId=fr.run_id;

  const top=mk('div','rc-top');
  const titleWrap=mk('div','rc-title');
  titleWrap.append(mk('span','rc-kind',GRAPH_RU[fr.graph_id]||fr.graph_id));
  const link=mk('a','rc-name',fr.title);
  link.href='/runs/'+encodeURIComponent(fr.run_id);
  titleWrap.append(link);
  const badge=mk('span','mc-badge '+stCls);
  badge.append(mk('span','mc-dot'),document.createTextNode(stTxt));
  top.append(titleWrap,badge);
  card.append(top);

  // Segmented pipeline stage progress bar
  const stages=GRAPH_STAGES[fr.graph_id]||GRAPH_STAGES['porf-newsroom'];
  const doneSet=new Set(fr.completed||[]);
  const segs=mk('div','rc-segs');
  const curNorm=['lint_check','factcheck','qa_gate','qa_route','surgical_fix'].includes(fr.state)?'qa_loop':fr.state;
  const curIdx=stages.indexOf(curNorm);
  stages.forEach((st,i)=>{
   const seg=mk('span','rc-seg');
   seg.title=(i+1)+'. '+(STAGE_RU[st]||st);
   if(fr.status==='done'||doneSet.has(st)||(curIdx>i&&curIdx>=0))seg.classList.add('s-done');
   else if(st===curNorm){
    if(fr.status==='running')seg.classList.add('s-active');
    else if(fr.status==='waiting_human')seg.classList.add('s-warn');
    else seg.classList.add('s-err');
   }
   segs.append(seg);
  });
  card.append(segs);

  const meta=mk('div','rc-meta');
  const stageName=STAGE_RU[fr.state]||fr.state;
  const dur=fmtDur((fr.status==='running'?nowTs:fr.updated_at)-fr.started_at);
  const rawMsg=liveRunMsg.get(fr.run_id)||fr.note||'';
  const msg=cleanErr(rawMsg);
  const stageLine=(msg&&msg!==stageName&&!(fr.status==='done'&&msg==='Готово'))
   ?('Этап: '+stageName+' · '+msg)
   :(fr.status==='done'?'Завершено '+fmtAgo(fr.updated_at):'Этап: '+stageName);
  meta.append(mk('span','rc-stage',stageLine));
  meta.append(mk('span','mono-sm',dur+' · '+fr.requests+' запр.'+(fr.tokens>0?' · '+fr.tokens+' ток.':'')));
  card.append(meta);

  const acts=mk('div','rc-actions');
  if(fr.status==='waiting_human'){
   const b=mk('button','btn-sm btn-primary','Утвердить и опубликовать');
   b.type='button';b.dataset.runAct='approve';b.dataset.runId=fr.run_id;acts.append(b);
  }
  if(fr.status==='running'){
   const b=mk('button','btn-sm btn-ghost','Остановить');
   b.type='button';b.dataset.runAct='cancel';b.dataset.runId=fr.run_id;acts.append(b);
  }
  if(['error','interrupted','cancelled','rejected'].includes(fr.status)){
   const b=mk('button','btn-sm btn-primary','Продолжить');
   b.type='button';b.dataset.runAct='retry';b.dataset.runId=fr.run_id;acts.append(b);
  }
  if(fr.status==='done'&&fr.published_id){
   const a=mk('a','btn-sm btn-primary btn-link','Читать статью ↗');
   a.href='/read/'+encodeURIComponent(fr.published_id);acts.append(a);
  }
  const insp=mk('a','btn-sm btn-link','Инспектор →');
  insp.href='/runs/'+encodeURIComponent(fr.run_id);acts.append(insp);
  card.append(acts);
  return card;
 }

 function renderPipelines(){
  const box=$('#mc-pipelines');if(!box||!lastHealth)return;
  const runs=(lastHealth.factory_runs||[]).filter(fr=>{
   if(runFilter==='active')return fr.status==='running';
   if(runFilter==='attention')return ['waiting_human','error','interrupted'].includes(fr.status);
   if(runFilter==='done')return fr.status==='done';
   return true;
  });
  box.replaceChildren();
  if(!runs.length){
   box.append(mk('p','muted-sm',runFilter==='all'?'Запусков фабрики пока нет. Нажмите «+ Новое расследование» или «Собрать выпуск».':'Нет процессов в этой категории.'));
   return;
  }
  const nowTs=lastHealth.now||Math.floor(Date.now()/1000);
  runs.forEach(fr=>box.append(renderRunCard(fr,nowTs)));
 }

 function renderAttention(d){
  const box=$('#mc-attention');if(!box)return;
  const items=[];
  for(const fr of d.factory_runs||[]){
   if(fr.status==='waiting_human'){
    items.push({cls:'is-warn',label:'Ждёт утверждения',title:fr.title,detail:cleanErr(fr.note)||'Материал готов к публикации',act:{text:'Утвердить',runAct:'approve',runId:fr.run_id},href:'/runs/'+encodeURIComponent(fr.run_id)});
   }else if(fr.status==='error'||fr.status==='interrupted'){
    items.push({cls:'is-err',label:fr.status==='error'?'Сбой конвейера':'Прервано',title:fr.title,detail:'Этап: '+(STAGE_RU[fr.state]||fr.state)+(fr.note?' · '+cleanErr(fr.note):''),act:{text:'Продолжить',runAct:'retry',runId:fr.run_id},href:'/runs/'+encodeURIComponent(fr.run_id)});
   }
  }
  for(const j of d.jobs||[]){
   if(j.state==='error'){
    items.push({cls:'is-err',label:'Сбой службы',title:j.job+' ('+j.slot+')',detail:cleanErr(j.note)||'Ошибка выполнения',job:j.job});
   }
  }
  if((d.failing_sources||0)>0){
   items.push({cls:'is-warn',label:'Проблемы источников',title:'Не отвечают источники: '+d.failing_sources,detail:'Проверьте доступность или заглушите мёртвые ленты',jumpTab:'sources'});
  }
  if((d.candidate_channels||0)>0){
   items.push({cls:'is-info',label:'Новые кандидаты',title:'Разведчик нашёл новые ленты: '+d.candidate_channels,detail:'Откройте реестр, чтобы подключить или убрать',jumpTab:'sources'});
  }
  box.hidden=items.length===0;
  box.replaceChildren();
  if(!items.length)return;
  box.append(mk('div','mc-att-head','Требует внимания ('+items.length+')'));
  const grid=mk('div','mc-att-grid');
  for(const it of items){
   const c=mk('div','mc-att-card '+it.cls);
   const copy=mk('div','mc-att-copy');
   copy.append(mk('label','',it.label),mk('b','',it.title),mk('small','',it.detail));
   const acts=mk('div','mc-att-acts');
   if(it.act){
    const b=mk('button','btn-sm btn-primary',it.act.text);
    b.type='button';b.dataset.runAct=it.act.runAct;b.dataset.runId=it.act.runId;acts.append(b);
   }
   if(it.job){
    const b=mk('button','btn-sm btn-primary','Повторить');
    b.type='button';b.dataset.runJob=it.job;acts.append(b);
   }
   if(it.href){
    const a=mk('a','btn-sm btn-link','Открыть →');a.href=it.href;acts.append(a);
   }
   if(it.jumpTab){
    const b=mk('button','btn-sm','Источники →');b.type='button';b.dataset.jumpTab=it.jumpTab;acts.append(b);
   }
   c.append(copy,acts);grid.append(c);
  }
  box.append(grid);
 }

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
  const filtered=eventList.filter(ev=>streamFilter==='all'||ev.level==='error'||ev.kind==='error'||ev.kind==='rejected');
  const cnt=$('#mc-stream-count');
  if(cnt)cnt.textContent=eventList.length?'('+eventList.length+')':'';
  box.replaceChildren();
  if(!filtered.length){
   box.append(mk('p','muted-sm','Событий пока нет — поток подключён по SSE.'));
   return;
  }
  for(const ev of filtered.slice(0,40)){
   const row=mk('div','mc-ev '+(ev.level==='error'||ev.kind==='error'?'is-err':ev.kind==='waiting_human'?'is-warn':''));
   row.append(mk('time','',ev.time),mk('span','mc-ev-scope',ev.scope),mk('span','mc-ev-msg',ev.text));
   box.append(row);
  }
 }

 $('#mc-run-filters')?.addEventListener('click',e=>{
  const b=e.target.closest('[data-rf]');if(!b)return;
  runFilter=b.dataset.rf;
  $('#mc-run-filters').querySelectorAll('[data-rf]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  renderPipelines();
 });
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
   lastHealth=d;

   // Top overall badge
   const activeRuns=(d.factory_runs||[]).filter(x=>x.status==='running');
   const activeTotal=(d.active||[]).length+activeRuns.length;
   const attentionTotal=(d.factory_runs||[]).filter(x=>['waiting_human','error','interrupted'].includes(x.status)).length+(d.jobs||[]).filter(j=>j.state==='error').length;
   const badge=$('#mc-status-badge'), btxt=$('#mc-status-txt');
   if(badge&&btxt){
    badge.className='mc-badge '+(attentionTotal>0?'is-warn':activeTotal>0?'is-run':d.paused?'is-warn':'is-ok');
    btxt.textContent=attentionTotal>0?'Требует внимания ('+attentionTotal+')':activeTotal>0?'В работе ('+activeTotal+')':d.paused?'На паузе':($('.mc-root').dataset.scheduled==='true'?'Всё в норме · Автопилот':'Всё в норме · Ручной');
   }

   // Gauge 1: Active now
   const av=$('#g-active-val'), asub=$('#g-active-sub');
   if(av&&asub){
    if(activeTotal>0){
     av.textContent=activeTotal+' в работе';
     const first=activeRuns[0]?(activeRuns[0].title+' · '+(STAGE_RU[activeRuns[0].state]||activeRuns[0].state)):(d.active[0]?.what||'Выполняется задача');
     asub.textContent=first;
    }else{
     av.textContent='Простой';
     asub.textContent=d.paused?'Расписание на паузе':'Очередь свободна';
    }
   }

   // Gauge 2: Quota & cost
   const qv=$('#g-quota-val'), qb=$('#g-quota-bar'), qsub=$('#g-quota-sub');
   if(qv&&qb&&qsub){
    const pct=d.limit>0?Math.min(100,Math.round(d.used*100/d.limit)):0;
    const rem=Math.max(0,(d.limit||0)-(d.used||0));
    qv.textContent=d.used+' / '+d.limit;
    qb.style.width=pct+'%';
    qb.className=pct>=90?'is-err':pct>=70?'is-warn':'';
    const cost=Number(d.cost_24h||0);
    qsub.textContent='Осталось '+rem+' на сегодня'+(cost>0?' · $'+cost.toFixed(4):'');
   }

   // Gauge 3: Pulse & sources
   const pv=$('#g-pulse-val'), psub=$('#g-pulse-sub');
   if(pv&&psub){
    const ps=d.pulse_scan;
    if(ps){
     pv.textContent=ps.ok+' / '+ps.total+' источников';
     psub.textContent='проверено '+fmtAgo(ps.stamp)+((d.open_signals||0)>0?' · сигналов: '+d.open_signals:'');
    }else{
     psub.textContent='Пульс ещё не запускался';
    }
   }

   // Gauge 4: Quality & next issue
   const evv=$('#g-quality-val'), evsub=$('#g-quality-sub');
   if(evv&&evsub){
    const ev=d.eval||{};
    if(ev.newsroom_done>0){
     evv.textContent=Math.round(ev.first_pass_done*100/ev.newsroom_done)+'% ОТК с 1-го раза';
    }else if((d.issues_count||0)>0){
     evv.textContent='Выпусков: '+d.issues_count+(d.latest?' ('+d.latest+')':'');
    }else{
     evv.textContent='Выпусков пока нет';
    }
    evsub.textContent='Следующий выпуск: '+d.next+((d.pending_likes||0)>0?' · ♥ '+d.pending_likes:'');
   }

   // Tab badge for sources needing attention
   const sb=$('#tab-src-badge');
   const srcAlerts=(d.failing_sources||0)+(d.candidate_channels||0);
   if(sb){sb.hidden=srcAlerts===0;sb.textContent=String(srcAlerts)}

   renderAttention(d);
   renderPipelines();
   renderServices(d);
  }catch(e){toast(e.message)}
 }

 // Live Run Inspector (/runs/{id}) refresh via fragment
 let inspTimer=null;
 async function refreshInspector(){
  const root=$('.run-inspector');if(!root)return;
  const id=root.dataset.inspectRun;
  const r=await fetch('/runs/'+encodeURIComponent(id)+'/fragment');
  if(r.ok)root.innerHTML=await r.text();
 }

 // Unified SSE connection for /desk and /runs/{id}
 if($('.mc-root')||$('.run-inspector')){
  if($('.mc-root')){
   updateDesk();
   setInterval(()=>{if(!document.hidden)updateDesk()},15000);
   fetch('/events?since=0').then(r=>r.ok?r.json():[]).then(list=>{
    for(const ev of list.slice(-30).reverse()){
     liveRunMsg.set(ev.run_id,ev.message);
     eventList.push({time:new Date(ev.stamp*1000).toLocaleTimeString(),scope:STAGE_RU[ev.state]||ev.state,text:ev.run_id+': '+ev.message,kind:ev.kind,level:ev.kind==='error'?'error':'info'});
    }
    renderEventFeed();
   }).catch(()=>{});
  }
  const es=new EventSource('/stream/events');
  es.addEventListener('factory',e=>{
   try{
    const ev=JSON.parse(e.data);
    liveRunMsg.set(ev.run_id,ev.message);
    if($('.mc-root')){
     eventList.unshift({time:new Date(ev.stamp*1000).toLocaleTimeString(),scope:STAGE_RU[ev.state]||ev.state,text:ev.message,kind:ev.kind,level:ev.kind==='error'?'error':'info'});
     if(eventList.length>60)eventList.pop();
     renderEventFeed();
     updateDesk();
    }
    const insp=$('.run-inspector');
    if(insp&&insp.dataset.inspectRun===ev.run_id){
     const lm=$('#run-live-msg');if(lm)lm.textContent=(STAGE_RU[ev.state]||ev.state)+': '+ev.message;
     clearTimeout(inspTimer);inspTimer=setTimeout(refreshInspector,800);
    }
   }catch{}
  });
  es.addEventListener('journal',e=>{
   if(!$('.mc-root'))return;
   try{
    const ev=JSON.parse(e.data);
    if(ev.level==='error'||ev.scope==='job'||ev.scope==='alert'){
     eventList.unshift({time:new Date(ev.at).toLocaleTimeString(),scope:ev.scope,text:ev.msg,kind:ev.level,level:ev.level});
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
 let limit=24, pending=0;
 const buttons=id=>document.querySelectorAll('[data-heart="'+id+'"]');
 function update(){
  let count=0;
  const cutoff=Date.now()/1000-Number(period.value)*86400;
  for(const item of items){
   const d=item.dataset;
   const match=+d.stamp>=cutoff&&(!topic.value||d.tags.split(' ').includes(topic.value))&&(!kind.value||d.type===kind.value)&&item.textContent.toLowerCase().includes(search.value.trim().toLowerCase());
   item.hidden=!match||++count>limit;
  }
  document.querySelectorAll('[data-trend]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.trend===topic.value)));
  $('#total').textContent=count?'Событий · '+count:'Ничего не найдено.';
  $('#wire-more').hidden=count<=limit;
 }
 filters.forEach(f=>f.oninput=()=>{limit=24;update()});
 $('#wire-more').onclick=()=>{limit+=24;update()};
 document.querySelectorAll('[data-trend]').forEach(b=>b.onclick=()=>{
  topic.value=b.dataset.trend===topic.value?'':b.dataset.trend;
  period.value='14';kind.value='';search.value='';limit=24;update();$('#wire').scrollIntoView();
 });
 document.querySelectorAll('[data-spike-topic]').forEach(a=>a.onclick=e=>{
  e.preventDefault();
  topic.value=a.dataset.spikeTopic;period.value='3';kind.value='';search.value='';limit=24;update();$('#wire').scrollIntoView();
 });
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
 document.addEventListener('click',async e=>{
  const b=e.target.closest('[data-heart]');if(!b)return;
  const id=b.dataset.heart, on=b.getAttribute('aria-pressed')!=='true';
  buttons(id).forEach(btn=>btn.disabled=true);pending++;
  try{
   const r=await fetch('/pulse/like/'+id,{method:'POST',body:new URLSearchParams({value:+on})});
   if(!r.ok)throw Error('Не удалось изменить заявку');
   buttons(id).forEach(btn=>{btn.textContent=on?'♥':'♡';btn.setAttribute('aria-pressed',String(on))});
   $('#like-count').textContent=document.querySelectorAll('#queue .request').length;
  }catch(err){message.textContent=err.message}
  finally{buttons(id).forEach(btn=>btn.disabled=false);pending--}
 });
 $('#refresh-wire')?.addEventListener('click',async e=>{
  e.target.disabled=true;message.textContent='Проверяю источники…';
  try{const r=await fetch('/pulse/refresh',{method:'POST'});if(!r.ok)throw Error(await r.text());location.reload()}
  catch(err){message.textContent=err.message;e.target.disabled=false}
 });
}

// 8. Журнал редакции (/journal) — живой лог, панели и ручной запуск задач
if($('#jn-rows')){
 const rows=$('#jn-rows'),form=$('#jn-filter'),panels=$('#jn-panels');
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
 const refreshPanels=async()=>{
  if(!panels||document.hidden)return;
  const scrolls=[...panels.querySelectorAll('.jn-scroll')].map(el=>el.scrollTop);
  panels.innerHTML=await html('/journal/panels');
  panels.querySelectorAll('.jn-scroll').forEach((el,i)=>{if(scrolls[i])el.scrollTop=scrolls[i]});
 };
 const channel=(url,action)=>fetch('/channels',{method:'POST',body:new URLSearchParams({url,action})});
 if(panels){
  panels.onclick=async e=>{
   const b=e.target.closest('[data-run],[data-ch]');if(!b)return;
   b.disabled=true;
   if(b.dataset.run){await fetch('/control/run/'+encodeURIComponent(b.dataset.run),{method:'POST'});refreshPanels()}
   else if(b.dataset.ch==='test'){
    const r=await fetch('/channels/test',{method:'POST',body:new URLSearchParams({url:b.dataset.url,action:'test'})});
    const msg=await r.text();
    b.title=msg;
    const out=$('#jn-add output');if(out)out.textContent=b.dataset.url+': '+msg;
    b.disabled=false;
   }
   else {await channel(b.dataset.url,b.dataset.ch);refreshPanels()}
  };
 }
 const add=$('#jn-add');
 if(add){
  add.onsubmit=async e=>{
   e.preventDefault();
   const r=await channel(add.url.value,'active');
   add.querySelector('output').textContent=r.ok?'Подключён':await r.text();
   if(r.ok)add.reset();
   refreshPanels();
  };
 }
 const opml=$('#jn-opml');
 if(opml){
  opml.onsubmit=async e=>{
   e.preventDefault();
   const out=opml.querySelector('output');
   out.textContent='Импортирую…';
   const r=await fetch('/opml/import',{method:'POST',body:new URLSearchParams(new FormData(opml))});
   out.textContent=await r.text();
   if(r.ok){opml.reset();refreshPanels()}
  };
 }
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
 setInterval(refreshPanels,10000);
}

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
