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
   }catch{db.disabled=false;db.textContent='→'}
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

// 6. PorfCMS Editorial Command Center (/desk)
if($('.cabinet')){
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

 if($('.mc-root')){
  updateDesk();
  setInterval(()=>{if(!document.hidden)updateDesk()},15000);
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
  $('#wire-more')&&($('#wire-more').hidden=count<=limit);
 }
 filters.filter(Boolean).forEach(f=>f.oninput=()=>{limit=24;update()});
 if($('#wire-more'))$('#wire-more').onclick=()=>{limit+=24;update()};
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
  if(btn)btn.disabled=true;
  if(out)out.textContent='Отправляем вопрос агенту…';
  try{
   const r=await fetch(askForm.action,{method:'POST',body:new URLSearchParams(new FormData(askForm))});
   if(out)out.textContent=await r.text();
   if(r.ok)askForm.reset();
  }catch{if(out)out.textContent='Сервер недоступен'}
  finally{if(btn)btn.disabled=false}
 };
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
