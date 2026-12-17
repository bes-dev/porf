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

// 6. Newsroom Cabinet (/desk) — Tabs, ACP Agents Config, Ping, Live Logs, Forms
if($('.cabinet')){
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

 // Generic AJAX submit for forms in the cabinet
 for(const form of document.querySelectorAll('.cabinet form')){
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
    if(r.ok&&form.id==='build')location.href='/';
   }catch{if(out)out.textContent='Сервер недоступен'}
   finally{if(btn)btn.disabled=false}
  };
 }

 // Per-role Test Ping for ACP / OpenAI / CLI agents
 document.querySelectorAll('[data-ping]').forEach(btn=>btn.onclick=async()=>{
  const role=btn.dataset.ping;
  const card=btn.closest('.agent-card');
  const out=$('#ping-'+role);
  btn.disabled=true;
  if(out)out.textContent='Пингую агента…';
  try{
   const body=new URLSearchParams({
    driver:card.querySelector('[name='+role+'_driver]').value,
    model:card.querySelector('[name='+role+'_model]').value,
    effort:card.querySelector('[name='+role+'_effort]').value,
    command:card.querySelector('[name='+role+'_command]').value,
    args:card.querySelector('[name='+role+'_args]').value,
    base_url:card.querySelector('[name='+role+'_base_url]').value,
   });
   const r=await fetch('/desk/ping',{method:'POST',body});
   const txt=await r.text();
   if(out){out.textContent=txt;out.style.color=r.ok?'var(--ok)':'var(--live)'}
  }catch(err){if(out)out.textContent=err.message}
  finally{btn.disabled=false}
 });

 // Quick 1-click Presets: apply to ALL 6 roles AND immediately save var/roles.json!
 const ROLES=['reporter','writer','factchecker','editor','fast','fallback'];
 const setRole=(role,cfg)=>{
  const f=$('#agents-form');if(!f)return;
  for(const [k,v] of Object.entries(cfg)){
   const el=f.querySelector('[name='+role+'_'+k+']');
   if(el)el.value=v;
  }
 };
 const PRESETS={
  'agy-acp':()=>{
   for(const r of ROLES){
    setRole(r,{driver:'acp',model:'default',effort:(r==='fast'||r==='fallback')?'low':'medium',command:'agy',args:'acp --dangerously-skip-permissions',base_url:''});
   }
  },
  'agy-cli':()=>{
   for(const r of ROLES){
    setRole(r,{driver:'agy',model:'default',effort:(r==='fast'||r==='fallback')?'low':'medium',command:'agy',args:'',base_url:''});
   }
  },
  'claude':()=>{
   setRole('reporter',{driver:'claude',model:'sonnet',effort:'medium',command:'claude',args:'',base_url:''});
   setRole('writer',{driver:'claude',model:'opus',effort:'high',command:'claude',args:'',base_url:''});
   setRole('factchecker',{driver:'claude',model:'opus',effort:'medium',command:'claude',args:'',base_url:''});
   setRole('editor',{driver:'claude',model:'sonnet',effort:'low',command:'claude',args:'',base_url:''});
   setRole('fast',{driver:'claude',model:'haiku',effort:'low',command:'claude',args:'',base_url:''});
   setRole('fallback',{driver:'claude',model:'sonnet',effort:'low',command:'claude',args:'',base_url:''});
  },
  'codex':()=>{
   for(const r of ROLES){
    setRole(r,{driver:'codex_cli',model:'default',effort:(r==='fast'||r==='fallback')?'low':'medium',command:'codex',args:'',base_url:''});
   }
  },
  'elmee':()=>{
   setRole('reporter',{driver:'acp',model:'codex/gpt-6.2-sol',effort:'medium',command:'elmee',args:'--acp --no-session',base_url:''});
   setRole('writer',{driver:'acp',model:'codex/gpt-6.2-sol',effort:'medium',command:'elmee',args:'--acp --no-session',base_url:''});
   setRole('factchecker',{driver:'acp',model:'codex/gpt-6.3-astra',effort:'medium',command:'elmee',args:'--acp --no-session',base_url:''});
   setRole('editor',{driver:'acp',model:'codex/gpt-6.2-sol',effort:'low',command:'elmee',args:'--acp --no-session',base_url:''});
   setRole('fast',{driver:'acp',model:'codex/gpt-6.1-terra',effort:'low',command:'elmee',args:'--acp --no-session',base_url:''});
   setRole('fallback',{driver:'acp',model:'codex/gpt-6.3-astra',effort:'low',command:'elmee',args:'--acp --no-session',base_url:''});
  },
  'local':()=>{
   for(const r of ROLES){
    setRole(r,{driver:'openai',model:'lmstudio/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M',effort:'low',command:'',args:'',base_url:'http://127.0.0.1:1234/v1'});
   }
  }
 };
 document.querySelectorAll('[data-preset]').forEach(btn=>btn.onclick=async()=>{
  const key=btn.dataset.preset;
  if(!PRESETS[key])return;
  PRESETS[key]();
  document.querySelectorAll('[data-preset]').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  const out=$('#preset-out');
  const form=$('#agents-form');
  if(!form)return;
  if(out)out.textContent='Применяю ко всем 6 ролям и сохраняю…';
  try{
   const r=await fetch(form.action,{method:'POST',body:new URLSearchParams(new FormData(form))});
   const txt=await r.text();
   if(out){out.textContent=(r.ok?'✓ ':'')+txt;out.style.color=r.ok?'var(--ok)':'var(--live)'}
   if($('#agents-out'))$('#agents-out').textContent=txt;
  }catch(err){if(out)out.textContent=err.message}
 });

 // Delete reader feedback item
 document.querySelectorAll('[data-del-fb]').forEach(btn=>btn.onclick=async()=>{
  const id=btn.dataset.delFb;
  const r=await fetch('/desk/feedback/delete/'+id,{method:'POST'});
  if(r.ok)btn.closest('.fb-row')?.remove();
 });

 // Controls (pause/resume/backup/clear-cooldowns)
 document.querySelectorAll('[data-control]').forEach(b=>b.onclick=async()=>{
  b.disabled=true;
  try{
   const r=await fetch('/control/'+b.dataset.control,{method:'POST'});
   if(!r.ok)throw Error(await r.text());
   if(b.dataset.control==='backup')$('#signal').textContent='Копия SQLite сохранена и проверена';
   else if(b.dataset.control==='clear-cooldowns'){$('#signal').textContent='Cooldown провайдеров сброшен';updateDesk()}
   else location.reload();
  }catch(e){$('#signal').textContent=e.message}
  finally{b.disabled=false}
 });

 // Health & Factory Runs polling
 const phase={ideas:'Отбор тем',pitch:'Разбор заявок',brief:'Сводка Пульса',science:'Наука',finds:'Находки',repos:'Релизы',news:'Хроника',column:'Колонка',plan:'План номера',peer:'Обсуждение',research:'Исследование',write:'Черновик',review:'Редактура',cover:'Обложка',headlines:'Эссеисты',translate:'Перевод'};
 async function updateDesk(){
  try{
   const r=await fetch('/health');
   if(!r.ok)throw Error('Состояние недоступно');
   const d=await r.json();
   if($('#calls'))$('#calls').textContent='Квота дня: '+d.used+' / '+d.limit+' · следующий выпуск: '+d.next;
   if($('#runs')){
    $('#runs').replaceChildren();
    for(const j of d.jobs||[]){
     const row=document.createElement('div');row.className=j.state;
     const l=document.createElement('b');l.textContent=j.job;
     const v=document.createElement('span');v.textContent=j.slot+' · '+({running:'в работе',done:'готово',error:'ошибка'}[j.state]||j.state)+(j.note?' · '+j.note:'');
     row.append(l,v);$('#runs').append(row);
    }
    if(Array.isArray(d.cooldowns)&&d.cooldowns.length){
     const row=document.createElement('div');row.className='error';
     row.textContent='Cooldown провайдеров: '+d.cooldowns.map(([k,s])=>k+' ('+s+'с)').join(', ');
     $('#runs').append(row);
    }
   }
   if($('#factory-runs')&&Array.isArray(d.factory_runs)){
    $('#factory-runs').replaceChildren();
    for(const fr of d.factory_runs){
     const row=document.createElement('div');row.className=fr.status;
     const l=document.createElement('b');l.textContent=fr.title+' ['+fr.state+']';
     const v=document.createElement('span');v.textContent=fr.status+' · req '+fr.requests+' · tok '+fr.tokens+(fr.note?' · '+fr.note:'');
     row.append(l,v);$('#factory-runs').append(row);
    }
   }
   if($('#phase'))$('#phase').textContent=d.stage?'Последний этап: '+(phase[d.stage]||d.stage):'';
  }catch(e){if($('#calls'))$('#calls').textContent=e.message}
 }
 updateDesk();
 setInterval(()=>{if(!document.hidden)updateDesk()},15000);

 // Live EventHub log stream
 if($('#live-log')){
  let seq=0;
  async function pollEvents(){
   try{
    const r=await fetch('/events?since='+seq);
    if(r.ok){
     const list=await r.json();
     for(const ev of list){
      seq=Math.max(seq,ev.seq);
      const line='['+new Date(ev.stamp*1000).toLocaleTimeString('ru-RU')+'] '+ev.run_id+' · '+ev.state+' ('+ev.kind+'): '+ev.message+'\n';
      $('#live-log').textContent=($('#live-log').textContent+line).slice(-6000);
      $('#live-log').scrollTop=$('#live-log').scrollHeight;
     }
    }
   }catch{}
   setTimeout(pollEvents,1500);
  }
  pollEvents();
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

// 7. Журнал редакции (/journal) — живой лог, панели и ручной запуск задач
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
 const tick=async()=>{
  if(document.hidden)return;
  panels.innerHTML=await html('/journal/panels');
  if(!form.live.checked)return;
  const top=rows.querySelector('tr[data-id]');
  const fresh=await html(query(top?top.dataset.id:0));
  if(fresh.trim())rows.insertAdjacentHTML('afterbegin',fresh);
 };
 panels.onclick=async e=>{
  const b=e.target.closest('[data-run],[data-ch]');if(!b)return;
  b.disabled=true;
  if(b.dataset.run)await fetch('/control/run/'+encodeURIComponent(b.dataset.run),{method:'POST'});
  else await channel(b.dataset.url,b.dataset.ch);
  tick();
 };
 const channel=(url,action)=>fetch('/channels',{method:'POST',body:new URLSearchParams({url,action})});
 const add=$('#jn-add');
 add.onsubmit=async e=>{
  e.preventDefault();
  const r=await channel(add.url.value,'active');
  add.querySelector('output').textContent=r.ok?'Подключён':await r.text();
  if(r.ok)add.reset();
  tick();
 };
 setInterval(tick,3000);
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
