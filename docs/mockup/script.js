const $=s=>document.querySelector(s), D=$('dialog'), main=$('main'), foot=$('footer')
const read=(k,d)=>JSON.parse(localStorage.getItem('opt.'+k)||'null')??d
const save=(k,v)=>localStorage.setItem('opt.'+k,JSON.stringify(v))
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const btn=(t,a,c='',title='')=>`<button class="${c}" onclick="${a}" title="${title}">${t}</button>`
const gap='<span class="grow"></span>'
const icon=(t,a,h)=>btn(t,a,'icon',h)
const field=(t,id,v,type='number')=>`<label>${t}<input id="${id}" type="${type}" value="${esc(v)}" step="any"></label>`
const val=k=>$('#'+k).value
const title=(t,p='')=>'<h1>'+t+'</h1><p>'+p+'</p>'
const row=(s,c='')=>'<div class="row '+c+'">'+s+'</div>'
const add=(t,a)=>btn('<span class="plus">+</span>'+t,a,'add')
const tabs=(arr,i,fn)=>arr.map((t,j)=>btn(t,fn+'('+j+')',i===j?'active':'')).join('')
const dialog=(t,body)=>{D.className='';D.innerHTML=row('<h2>'+t+'</h2>'+gap+icon('×','D.close()','Закрыть'))+body;if(!D.open)D.showModal()}
const actions=(t,fn)=>row(gap+btn('Отмена','D.close()')+btn(t,fn,'primary'),'section')
let toastTimer
function notify(t){$('#toast').textContent=t;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('#toast').textContent='',3500)}
const funcs=['Розенброка','Химмельблау','Сфера','Квадратичная']
const formulas=['(1 − x)² + 100(y − x²)²','(x² + y − 11)² + (x + y² − 7)²','Σ xᵢ²','½ xᵀAx − bᵀx']
// Идентификаторы первых четырёх функций сохраняются для истории и избранного.
const examples=[
 ['Бута','(x + 2y − 7)² + (2x + y − 5)²',(x,y)=>(x+2*y-7)**2+(2*x+y-5)**2],
 ['Матьяса','0,26(x² + y²) − 0,48xy',(x,y)=>.26*(x*x+y*y)-.48*x*y],
 ['Квадратичная с перекрёстным членом','1,5x² + 2y² + xy',(x,y)=>1.5*x*x+2*y*y+x*y],
 ['Трёхгорбый верблюд','2x² − 1,05x⁴ + x⁶/6 + xy + y²',(x,y)=>2*x*x-1.05*x**4+x**6/6+x*y+y*y],
 ['Растригина','10n + Σ (xᵢ² − 10 cos(2πxᵢ))',(x,y)=>20+x*x+y*y-10*(Math.cos(2*Math.PI*x)+Math.cos(2*Math.PI*y)),true],
 ['Взвешенная сфера','Σ i xᵢ²',(x,y)=>x*x+2*y*y,true],
 ['Сумма четвёртых степеней','Σ xᵢ⁴',(x,y)=>x**4+y**4,true],
 ['Двойная яма','Σ (xᵢ² − 1)²',(x,y)=>(x*x-1)**2+(y*y-1)**2,true],
 ['Сумма модулей','Σ |xᵢ|',(x,y)=>Math.abs(x)+Math.abs(y),true],
 ['Эллипсоид','Σ 10^(6(i−1)/(n−1)) xᵢ²',(x,y)=>x*x+1e6*y*y,true]
]
for(const [label,formula] of examples){funcs.push(label);formulas.push(formula)}
const variable=id=>id===2||examples[id-4]?.[3]
const libraryIds=funcs.map((_,i)=>i).filter(i=>i!==3)
const gridFunctions=[(x,y)=>(1-x)**2+100*(y-x*x)**2,(x,y)=>(x*x+y-11)**2+(x+y*y-7)**2,(x,y)=>x*x+y*y,null,...examples.map(v=>v[2])]
const methods=['Коллинеарные градиенты','Флетчер — Ривс','Adam','SGD','AdamW','LBFGS','Adadelta','Adagrad','Adamax','ASGD','NAdam','RAdam','RMSprop','Rprop','SparseAdam']
const dataNames=['Координаты точек','Значение функции','Норма градиента','Вектор градиента','Направление движения','Длина шага','Расстояние до решения','Счётчики вычислений по итерациям']
const limits=['Число итераций','Полное время, с','Норма градиента','Расстояние до решения','Изменение функции','Длина шага','Вычисления функции','Вычисления градиента']
const init=()=>({groups:[{id:2,dims:[2,5,10,100],rule:[1,2],points:{2:[[-1.2,1]]},qty:1},{id:1,dims:[2],rule:[],points:{2:[[0,0],[1,2]]},qty:1}],m:[{id:0,c1:1e-8,c2:4,delta0:1e-5,h0:1e-8,l_max_cap:1000},{id:2,v:.01}],l:[1000,60,.000001,0,0,0,0,0],d:dataNames.map((_,i)=>i<3)})
let c=init(),fav=read('fav',[]),hist=read('history',[]),recent=[],mode=0,page=0,state=0,jobs=[],results=[],timer,graphs=[],dirty=false
const name=(k,o)=>k==='f'?funcs[o.id]:k==='m'?methods[o.id]:'('+o.join('; ')+')'
const key=(k,o)=>k+JSON.stringify(o)
function star(k,o,fn){return btn(fav.some(v=>v.key===key(k,o))?'★':'☆',fn,'icon '+(fav.some(v=>v.key===key(k,o))?'star':''),'Избранное')}
function mark(k,o){let id=key(k,o);fav=fav.some(v=>v.key===id)?fav.filter(v=>v.key!==id):[...fav,{key:id,k,o}];save('fav',fav);render()}
function cards(k,t,addText){
 return row('<h2>'+t+'</h2><span class="count">'+c[k].length+'</span>','section')+'<div class="grid">'+c[k].map((o,i)=>{
 let ref='c.'+k+'['+i+']',a="'"+k+"',"+i
 let invalid=k==='p'&&c.f.length&&!c.f.every(f=>f.n===o.length)
 return (invalid?'<article class="invalid"><small>Координат у точки: '+o.length+'. Размерности функций: '+[...new Set(c.f.map(f=>f.n))].join(', ')+'</small>':'<article>')+row('<h3>'+(k==='p'?'Точка '+(i+1):name(k,o))+'</h3>'+gap+star(k,o,"mark('"+k+"',"+ref+")")+(k==='p'?'':icon('ⓘ','info('+a+')','Сведения')))+
 methodSummary(o)+
 row('<small>'+(k==='m'?(o.id<2?'Собственная реализация':'PyTorch'):'Размерность '+(o.n||o.length)+(o.k?' · κ = '+o.k:''))+'</small>'+gap+(k==='f'?'':btn('Изменить','edit('+a+')','link'))+icon('×','c.'+k+'.splice('+i+',1);render()','Удалить'))+'</article>'
 }).join('')+add(addText,"pick('"+k+"')")+'</div>'
}
function info(k,i){
 let o=c[k][i]
 dialog(name(k,o),'<div class="panel">'+(k==='f'?'<div class="formula">'+formulas[o.id]+'</div>Размерность '+o.n:o.id===0?'Метод коллинеарных градиентов В. К. Толстых.':o.id===1?'Нелинейный метод сопряжённых градиентов Флетчера — Ривса.':'Оптимизатор из библиотеки PyTorch.')+'</div>')
}
// Группа хранит правило и только ручные исключения. null заменён пустым массивом.
function migrate(config){
 if(config.groups)return config
 config.groups=config.f.map(f=>({id:f.id,dims:[f.n],rule:[],points:{[f.n]:config.p.filter(p=>p.length===f.n)},k:f.k||10,seed:f.seed??42,qty:1}))
 delete config.f;delete config.p
 return config
}
function vector(n,[a,b]){
 return Array.from({length:n},(_,i)=>i===0?a:i===n-1?b:a+(b-a)*i/(n-1))
}
function vectors(g,n){return g.points[n]??(g.rule.length?[vector(n,g.rule)]:[])}
function expand(g){
 const list=[]
 for(const n of g.dims){
  const ps=vectors(g,n)
  for(let j=0;j<(g.id===3?g.qty:1);j++){
   const f=g.id===3?{id:3,n,k:g.k,seed:g.seed+j}:{id:g.id,n}
   for(const p of ps)list.push({f,p})
  }
 }
 return list
}
function tasks(){return c.groups.flatMap(expand)}
const shortPoint=p=>'('+ (p.length>6?[...p.slice(0,3),'…',p.at(-1)]:p).map(x=>typeof x==='number'?+x.toPrecision(6):x).join('; ')+')'
function groupPage(){
 return row('<div><h1>Задачи</h1><p>Для каждой группы выберите функцию, размерности и начальные точки.</p></div>','wrap')+
 '<div class="groupList">'+c.groups.map((g,i)=>{
 const items=expand(g)
 return '<section class="taskGroup" onclick="if (!event.target.closest(&quot;button&quot;)) groupEditor('+i+')"><div class="gname"><h3>'+funcs[g.id]+'</h3><small>'+formulas[g.id]+'</small></div><div class="dimensions">'+g.dims.map(n=>'<span class="tag">n = '+n+'</span>').join('')+'</div><div class="gsize">Задач <b>'+items.length+'</b></div>'+
 row(btn('Настроить','groupEditor('+i+')','link')+icon('⧉','groupEditor('+i+',true)','Дублировать группу')+icon('×','c.groups.splice('+i+',1);render()','Удалить группу'))+
 '</section>'
 }).join('')+btn('Добавить группу','pickGroup()','addGroup')+'</div>'

}
function pickGroup(t=1){
 const ids=t===0?[...new Set(fav.filter(x=>x.k==='f').map(x=>x.o.id))]:t===3?[3]:libraryIds
 const list=ids.map(id=>'<div class="item"><div><b>'+funcs[id]+'</b> <small>'+(variable(id)||id===3?'n ≥ 2':'n = 2')+'</small><p>'+formulas[id]+'</p></div>'+gap+
 btn(fav.some(v=>v.k==='f'&&v.o.id===id)?'★':'☆','toggleFunction('+id+','+t+')','icon','Избранное')+btn('Выбрать','groupEditor(-1,false,'+id+')')+'</div>').join('')
 dialog('Новая группа · Выбор функции','<div class="tabs">'+tabs(['Избранное','Библиотека','Своя функция','Генератор'],t,'pickGroup')+'</div>'+(t===2?'<div class="note">Раздел в разработке</div>':'<div class="library">'+(list||'Пока нет избранных функций')+'</div>'))
}
function toggleFunction(id,t){
 const test=x=>x.k==='f'&&x.o.id===id
 if(fav.some(test))fav=fav.filter(x=>!test(x))
 else fav.push({k:'f',o:{id},key:key('f',{id})})
 save('fav',fav);pickGroup(t)
}
let draft,editing,rawRows
function groupEditor(i,copy=false,id=2){
 rawRows={};editing=copy?-1:i
 draft=i<0?{id,dims:[2],rule:[1,2],points:{},k:10,seed:42,qty:1}:structuredClone(c.groups[i])
 const g=draft, flexible=variable(g.id)||g.id===3
 dialog((copy?'Копия группы':i<0?'Новая группа':'Настройка группы')+' · '+funcs[g.id],
 '<p class="formula">'+formulas[g.id]+'</p>'+
 '<div class="fields">'+field('Размерности через запятую','dims',g.dims.join(', '),'text')+'</div><div id="chips" class="dimensions"></div>'+
 (flexible?'':'<small>Размерность этой функции фиксирована.</small>')+
 (g.id===3?'<div class="fields">'+field('Обусловленность','kap',g.k)+field('Начальный seed','seed',g.seed)+field('Матриц на размерность','qty',g.qty)+'</div>':'')+
 '<div class="fields">'+select('Общее правило','policy',['Равномерно по диапазону','Вручную'])+field('От','lo',g.rule[0]??1)+field('До','hi',g.rule[1]??2)+'</div>'+
 '<div class="row wrap"><h3>Начальные точки</h3>'+gap+btn('Вставить векторы','togglePaste()','link')+'</div>'+
 '<div id="paste" hidden><p>Один вектор на строку, координаты через точку с запятой. Размерность определяется по числу координат.</p><textarea id="batch" placeholder="−1,2; 1&#10;1; 0; 2"></textarea>'+
 row(btn('Заменить для этих размерностей','batchPoints(false)')+btn('Добавить','batchPoints(true)'),'wrap')+'</div>'+
 '<div id="bank"></div><div id="groupRows"></div><div id="gerr" role="alert"></div>'+
 row((i<0?btn('Назад','pickGroup()','link'):'')+gap+btn('Отмена','D.close()')+'<button class="primary" id="commitGroup" onclick="commitGroup()"></button>','groupActions'))
 D.className='wide editor';D.scrollTop=0
 $('#dims').disabled=!flexible;$('#policy').value=g.rule.length?0:1
 for(const el of D.querySelectorAll('.fields input,.fields select'))el.oninput=refreshGroup
 refreshGroup()
}
function togglePaste(){$('#paste').hidden=!$('#paste').hidden;if(!$('#paste').hidden)$('#batch').focus()}
const rawPoint=p=>p.join('; ')
function parsePoints(text){
 if(!text.trim())return []
 return text.trim().split(/\r?\n/).filter(s=>s.trim()).map(line=>{
 const parts=line.trim().replace(/^\(|\)$/g,'').replaceAll('−','-').replaceAll(',','.').split(/[;\s]+/)
 if(parts.some(s=>!s||!Number.isFinite(+s)))throw Error('Проверьте координаты. Разделяйте их точкой с запятой.')
 return parts.map(Number)
 })
}
function batchPoints(append){
 try{
 const ps=parsePoints(val('batch')), byDim={}
 if(!ps.length)throw Error('Вставьте хотя бы один вектор.')
 for(const p of ps){
 const n=p.length
 if(!draft.dims.includes(n))throw Error('Добавьте размерность '+n+' в список или исправьте вектор.')
 if(!byDim[n])byDim[n]=append?parsePoints($('#v'+n)?val('v'+n):draft.rule.length?rawPoint(vector(n,draft.rule)):''):[]
 if(byDim[n].some(q=>rawPoint(q)===rawPoint(p)))throw Error('Повторяющийся вектор для n = '+n)
 byDim[n].push(p)
 }
 for(const [n,arr] of Object.entries(byDim)){draft.points[n]=arr;delete rawRows[n]}
 $('#paste').hidden=true;$('#batch').value='';refreshGroup()
 }catch(e){groupError(e.message)}
}
function manual(n,add){
 delete rawRows[n];draft.points[n]=vectors(draft,n)
 refreshGroup()
 const input=$('#v'+n)
 if(add&&input.value)input.value+='\n'
 input.focus();input.setSelectionRange(input.value.length,input.value.length)
}
function restoreRule(n){delete draft.points[n];delete rawRows[n];refreshGroup()}
function groupError(message){
 $('#gerr').textContent=message
 $('#commitGroup').disabled=!!message
}
function refreshGroup(){
 draft.invalid=true
 const g=draft
 const ds=val('dims').trim().split(/[,;\s]+/).filter(Boolean).map(Number)
 if(!ds.length||ds.some(n=>!Number.isInteger(n)||n<2||n>10000)||new Set(ds).size!==ds.length||ds.length>100||ds.reduce((a,b)=>a+b,0)>100000)return groupError('Укажите разные размерности от 2 до 10 000. В макете до 100 размерностей и 100 000 координат.')
 g.dims=ds
 $('#chips').innerHTML=ds.map(n=>'<span class="tag">n = '+n+'</span>').join('')
 let auto=val('policy')==='0'
 for(const id of ['lo','hi'])$('#'+id).parentElement.hidden=!auto
 g.rule=auto?[+val('lo'),+val('hi')]:[]
 if(g.id===3)Object.assign(g,{k:+val('kap'),seed:+val('seed'),qty:+val('qty')})
 $('#groupRows').innerHTML=ds.map(n=>{
 const override=Object.hasOwn(g.points,n)||!!rawRows[n]
 const edit=override||!auto
 return '<div class="dimRow"><b>n = '+n+'</b><div>'+(edit?'<textarea id="v'+n+'" data-dim="'+n+'" oninput="rawRows[this.dataset.dim]=this.value;validateRows()" placeholder="Один вектор на строку">'+esc(rawRows[n]??(g.points[n]||[]).map(rawPoint).join('\n'))+'</textarea><small>Координаты через «;» · один вектор на строку</small>':'<span class="vector">'+shortPoint(vector(n,g.rule))+'</span>')+'</div><div>'+(edit?(auto?btn('Вернуть правило','restoreRule('+n+')','link'):'')+btn('☆ В избранное','savePoint('+n+')','link'):btn('Заменить','manual('+n+',false)','link')+btn('＋ Точка','manual('+n+',true)','link'))+'</div></div>'
 }).join('')
 draft.invalid=false;showBank();validateRows()
}
function savePoint(n){
 try{const pts=parsePoints(val('v'+n));if(!pts.length||pts.some(p=>p.length!==n))throw Error('Проверьте размерность вектора.')
 for(const o of pts)if(!fav.some(t=>t.key===key('p',o)))fav.push({key:key('p',o),k:'p',o})
 save('fav',fav);showBank();$('#bank details').open=true
 }catch(e){groupError(e.message)}
}
function showBank(){
 const bank=[...recent,...fav.filter(x=>x.k==='p').map(x=>x.o)]
 $('#bank').innerHTML=bank.length?'<details><summary>Недавние и избранные точки</summary>'+bank.map((p,i)=>'<div class="item">'+shortPoint(p)+gap+btn('Добавить','useBank('+i+')')+'</div>').join('')+'</details>':''
}
function useBank(i){
 const p=[...recent,...fav.filter(x=>x.k==='p').map(x=>x.o)][i]
 $('#batch').value=rawPoint(p);batchPoints(true)
}
function validateRows(){
 if(draft.invalid)return
 let g=draft,total=0
 try{
 if(g.rule.length&&(!val('lo')||!val('hi')))throw Error('Введите обе границы диапазона.')
 if(g.id===3&&(!Number.isInteger(g.qty)||g.qty<1||g.qty>100||g.k<1||!Number.isInteger(g.seed)))throw Error('Проверьте параметры генерации матриц.')
 for(const n of g.dims){
 const input=$('#v'+n)
 let ps=input?parsePoints(input.value):vectors(g,n)
 if(input && (ps.length || g.rule.length || Object.hasOwn(g.points,n)))g.points[n]=ps
 if(!ps.length)throw Error('Для n = '+n+' пока нет точек.')
 if(ps.some(p=>p.length!==n||!p.every(Number.isFinite)))throw Error('В каждой строке для n = '+n+' нужно ровно '+n+' координат.')
 if(new Set(ps.map(rawPoint)).size!==ps.length)throw Error('Повторяющаяся точка для n = '+n+'.')
 total+=ps.length*g.qty
 }
 $('#commitGroup').textContent=(editing<0?'Создать':'Сохранить')+' · задач '+total
 groupError(total>1000?'В группе допускается до 1000 задач.':'')
 }catch(e){$('#commitGroup').textContent='Сохранить';groupError(e.message)}
}
function commitGroup(){
 validateRows();if($('#commitGroup').disabled)return
 const g=structuredClone(draft);delete g.invalid
 for(const n of Object.keys(g.points))if(!g.dims.includes(+n))delete g.points[n]
 const fingerprint=({f,p})=>JSON.stringify([f.id,f.n,f.k,f.seed,p])
 const existing=new Set(c.groups.flatMap((item,i)=>i===editing?[]:expand(item)).map(fingerprint))
 if(expand(g).some(task=>existing.has(fingerprint(task))))return groupError('Такая функция с этой начальной точкой уже есть в другой группе.')
 c.groups[editing<0?c.groups.length:editing]=g;D.close();render()
}
const adamParams={beta1:.9,beta2:.999,eps:1e-8}
const methodDefaults=[
 {c1:1e-8,c2:4,delta0:1e-5,h0:1e-8,l_max_cap:1000},
 {v:1,c1:1e-4,c2:.1,max_line_search:25},
 {v:.001,...adamParams,weight_decay:0,amsgrad:false},
 {v:.01,momentum:0,dampening:0,weight_decay:0,nesterov:false},
 {v:.001,...adamParams,weight_decay:.01,amsgrad:false},
 {v:1,max_iter:20,history_size:100,tolerance_grad:1e-7,tolerance_change:1e-9,strong_wolfe:false},
 {v:1,rho:.9,eps:1e-6,weight_decay:0},
 {v:.01,lr_decay:0,weight_decay:0,eps:1e-10},
 {v:.002,...adamParams,weight_decay:0},
 {v:.01,lambd:1e-4,alpha:.75,t0:1e6,weight_decay:0},
 {v:.002,...adamParams,weight_decay:0,momentum_decay:.004},
 {v:.001,...adamParams,weight_decay:0},
 {v:.01,alpha:.99,eps:1e-8,weight_decay:0,momentum:0,centered:false},
 {v:.01,etaMinus:.5,etaPlus:1.2,minStep:1e-6,maxStep:50},
 {v:.001,...adamParams}
]
const mainCollinear=['c1','c2','delta0']
const paramLabels={delta0:'delta',v:'Шаг (lr)',beta1:'β₁',beta2:'β₂',eps:'ε',weight_decay:'Регуляризация',max_iter:'Внутренние итерации',max_line_search:'Шаги линейного поиска',momentum:'Импульс',history_size:'Размер истории',strong_wolfe:'Поиск по Вольфе',nesterov:'Импульс Нестерова',amsgrad:'AMSGrad',centered:'Центрирование',minStep:'Минимальный шаг',maxStep:'Максимальный шаг'}
function methodSummary(o){
 const defs=methodDefaults[o.id]
 return '<div class="params">'+Object.keys(defs).filter(k=>o.id===0?mainCollinear.includes(k):k==='v'||(o[k]??defs[k])!==defs[k]).map(k=>'<span>'+ (paramLabels[k]||k)+' = '+esc(typeof o[k]==='boolean'?(o[k]?'да':'нет'):o[k]??defs[k])+'</span>').join('')+'</div>'
}
let choices=[]
function pick(k,t=1){
 const labels=['Избранное','Собственные','PyTorch','Ещё']
 let body='<div class="tabs">'+labels.map((v,j)=>btn(v,"pick('m',"+j+")",j===t?'active':'')).join('')+'</div>'
 choices=t===0?fav.filter(v=>v.k==='m').map(v=>v.o):methods.map((_,id)=>({id,...methodDefaults[id]})).filter(o=>t===1?o.id<2:o.id>=2)
 if(t===3)body+='<div class="note">Стохастика и Top-k. Раздел в разработке</div>'
 else body+=choices.map((o,i)=>'<div class="item"><div>'+name('m',o)+(t===0?methodSummary(o):'')+'</div>'+gap+star('m',o,"mark('m',choices["+i+"]);pick('m',"+t+")")+btn('Выбрать','methodForm(choices['+i+'],-1,'+t+')')+'</div>').join('')||'<p>Пока нет записей</p>'
 dialog('Добавить метод',body)
 D.scrollTop=0
}
function edit(k,i){methodForm(c.m[i],i)}
function methodForm(o,index,tab){
 const defs=methodDefaults[o.id]
 const fields=keys=>keys.map(k=>{
  const v=defs[k]
  const label=paramLabels[k]||k
  return typeof v==='boolean'?'<label class="flag"><input type="checkbox" id="param_'+k+'" '+(o[k]?'checked':'')+'>'+label+'</label>':field(label,'param_'+k,o[k]??v)
 }).join('')
 const keys=Object.keys(defs)
 const primary=o.id===0?mainCollinear:keys
 const advanced=o.id===0?'<details><summary>Дополнительные настройки</summary><div class="methodFields">'+fields(keys.filter(k=>!primary.includes(k)))+'</div></details>':''
 dialog(name('m',o),'<form id="methodForm"><div class="methodFields">'+fields(primary)+'</div>'+advanced+'<p role="alert" id="methodError"></p></form>'+
 row((index<0?btn('Назад',"pick('m',"+tab+")",'link'):'')+gap+btn('Отмена','D.close()')+btn(index<0?'Добавить метод':'Сохранить',"$('#methodForm').requestSubmit()",'primary'),'section'))
 D.scrollTop=0
 $('#methodForm').onsubmit=e=>{
  e.preventDefault()
  const m={id:o.id}
  const error=(k,msg)=>{$('#methodError').textContent=msg;const input=$('#param_'+k);const section=input.closest('details');if(section)section.open=true;input.focus()}
  for(const [k,v] of Object.entries(defs)){
   const input=$('#param_'+k)
   if(typeof v==='boolean'){m[k]=input.checked;continue}
   const x=input.valueAsNumber
   if(!Number.isFinite(x)||x<0)return error(k,'Введите неотрицательное число.')
   if(['v','h0','delta0','eps','minStep','etaMinus','c1','c2'].includes(k)&&!x)return error(k,'Значение должно быть положительным.')
   if(['max_iter','history_size','max_line_search','l_max_cap'].includes(k)&&(!Number.isInteger(x)||!x))return error(k,'Введите целое число больше нуля.')
   if(['beta1','beta2','etaMinus'].includes(k)&&x>=1)return error(k,'Значение должно быть меньше единицы.')
   m[k]=x
  }
  if(m.id===1&&!(m.c1<m.c2&&m.c2<1))return error('c2','Требуется 0 < c1 < c2 < 1.')
  if(m.nesterov&&(!m.momentum||m.dampening))return error('momentum','Для Нестерова задайте положительный импульс и нулевой dampening.')
  if(m.id===13&&(m.etaPlus<=1||m.maxStep<m.minStep))return error('etaPlus','Проверьте границы шага и задайте etaPlus больше 1.')
  if(m.rho>1)return error('rho','Введите значение от 0 до 1.')
  if(index<0)c.m.push(m);else c.m[index]=m
  D.close();render()
 }
}
function checks(data){
 return title(data?'Сохраняемые данные':'Критерии остановки',data?'Выберите показатели для каждой итерации. Итоги сохраняются всегда.':'Первый достигнутый критерий завершает текущий запуск метода.')+'<div class="panel">'+(data?dataNames:limits).map((t,i)=>'<div class="item"><label><input type="checkbox" '+((data?c.d:c.l)[i]?'checked':'')+' onchange="'+(data?'c.d['+i+']=this.checked':'c.l['+i+']=this.checked?[1000,60,.000001,.01,.001,.001,10000,10000]['+i+']:0')+';render()">'+t+'</label>'+gap+(!data?'<input type="number" step="any" min="0" '+(!c.l[i]?'disabled':'')+' value="'+(c.l[i]||'')+'" onchange="c.l['+i+']=Math.max(0,+this.value);render()">':'')+'</div>').join('')+'</div>'
}
function historyPage(){return title('История запусков','Здесь хранятся только настройки. Повторение не запускает расчёт.')+btn('Открыть файл результатов',"$('#file').click()")+'<input hidden type="file" id="file" accept=".json" onchange="openFile(this)">'+(hist.map((h,i)=>'<div class="panel">'+row('<div><h3>'+esc(h.date)+'</h3><small>'+h.n+' запусков методов</small></div>'+gap+btn('Восстановить','c=hist['+i+'].c; c=migrate(structuredClone(c));go(0)'))+'</div>').join('')||'<p class="note">Запустите первый эксперимент, чтобы сохранить настройки.</p>')}


function switchMode(i){mode=i;go(0)}
function go(i){page=i;render()}
function render(){
 $('#modes').innerHTML=tabs(['Optimization','Анализ геометрии'],mode,'switchMode')
 $('nav').innerHTML=state?'<button class="active">Результаты эксперимента</button>':tabs(mode?['Равномерная сетка']:['Задачи','Методы оптимизации','Критерии остановки','Сохраняемые данные','История запусков'],page,'go')
 document.querySelectorAll('#modes button').forEach(b=>b.disabled=!!state)
 if(state)return showResults()
 if(mode)return geometry()
 main.innerHTML=[groupPage,()=>title('Методы оптимизации','Каждый метод получит одинаковые исходные данные.')+cards('m','Выбранные методы','Добавить метод'),()=>checks(false),()=>checks(true),historyPage][page]()
 let n=tasks().length
 foot.innerHTML='<span>Задач <strong>'+n+'</strong></span><i class="sep"></i><span>Запусков <strong>'+n*c.m.length+'</strong></span>'+gap+'<small>Демонстрационный режим</small>'+btn('▶　Запуск','start()','primary')
}
function start(){
 let ts=tasks()
 if(!ts.length||!c.m.length||!c.l.some(Boolean))return alert('Добавьте функцию, совместимую точку, метод и критерий остановки.')
 if((!c.d[0]||!c.d[1])&&!confirm('Без координат и значений функции путь построить не получится. Продолжить?'))return
 jobs=ts.flatMap((t,i)=>c.m.map(m=>({...t,m,task:i+1})))
 if(jobs.length>1000)return alert('Демо рассчитано на 1000 запусков.')
 hist.unshift({date:new Date().toLocaleString('ru'),n:jobs.length,c:structuredClone(c)});try{save('history',hist)}catch{notify('Недостаточно места для истории. Настройки доступны до закрытия страницы.')}
 state=1;results=[];graphs=[];render();timer=setInterval(tick,700)
}
function tick(){
 let j=jobs[results.length],n=results.length,limit=c.l[0]&&c.l[0]<32,steps=limit?Math.ceil(c.l[0]):32+n*3
 let r={...j,steps,limit:!!limit,evals:steps+4,grad:steps+1}
 results.push(r);dirty=true
 if(results.length===jobs.length)stopRun()
 else update()
}
function stopRun(){clearInterval(timer);state=2;update()}
function showResults(){
 main.innerHTML=title('Результаты эксперимента','Демонстрация интерфейса. Числа и траектории условные.')+'<div class="panel" id="progress"></div><div class="workspace"><aside><h2>Задачи</h2><div id="rows"></div></aside><section><h2>Графики</h2><div id="plots"></div></section></div>'
 update()
}
function update(){
 $('#progress').innerHTML=row('<b>'+(state===1?'Вычисление':results.length===jobs.length?'Серия завершена':'Серия остановлена')+'</b>'+gap+results.length+' из '+jobs.length+' запусков')+'<progress max="'+jobs.length+'" value="'+results.length+'"></progress>'
 let el=$('#rows')
 for(let i=+el.dataset.done||0;i<results.length;i++){
 let r=results[i]
 let group=el.querySelector('#task'+r.task)
 if(!group){
   group=document.createElement('details')
   group.id='task'+r.task
   group.innerHTML='<summary>Задача '+r.task+' · '+name('f',r.f)+' · n = '+r.f.n+'</summary><small>Старт '+shortPoint(r.p)+'</small>'
   el.append(group)
 }
 group.insertAdjacentHTML('beforeend','<div class="methodResult"><b>'+name('m',r.m)+'</b>'+methodSummary(r.m)+'<small>'+(r.limit?'Лимит итераций':'Завершено')+' · Итераций '+r.steps+'</small><br><small>Функция '+r.evals+' · Градиент '+r.grad+'</small><br>'+btn('Подробнее','detail('+i+')','link')+'</div>')
 el.dataset.done=i+1
 }
 foot.innerHTML='<span>Ошибок 0</span>'+gap+(results.length?btn('Сохранить результаты','download()'):'')+(state===1?btn('Остановить','stopRun()','primary danger'):btn('Сбросить','reset()','primary'))
 plotAll()
}
function pointAt(r,i){return r.p.map((x,j)=>+(x+(1-x)*i/r.steps).toFixed(5))}
function detail(i){
 let r=results[i]
 dialog('Задача '+r.task+' · '+name('m',r.m),'<p>'+name('f',r.f)+' · '+r.steps+' итераций · Пример</p>'+(c.d[0]?'<div class="fields">'+field('Номер итерации','iter',r.steps)+'</div><p id="coords" style="overflow-wrap:anywhere"></p>'+btn('Скопировать точку','copyPoint('+i+')'):'Координаты не записаны'))
 if(c.d[0]){let a=$('#iter');a.min=0;a.max=r.steps;a.oninput=()=>$('#coords').textContent=name('p',pointAt(r,Math.min(r.steps,Math.max(0,+a.value))));a.oninput()}
}
function copyPoint(i){let r=results[i];recent.unshift(pointAt(r,Math.min(r.steps,Math.max(0,+val('iter')))));D.close();notify('Точка добавлена в «Недавние»')}
function download(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({demo:1,c,results,graphs})],{type:'application/json'}));a.download='Optimization-demo.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);dirty=false}
function reset(){if(dirty)return dialog('Сохранить результаты?', '<div class="item">'+btn('Отмена','D.close()')+btn('Без сохранения','dirty=false;reset()')+btn('Скачать и сбросить','download();reset()','primary')+'</div>');D.close();state=0;go(0)}
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}}
async function openFile(input){
 try{let x=JSON.parse(await input.files[0].text());if(x.demo!==1||!Array.isArray(x.results))throw 0
 let verify=v=>{if(typeof v==='object'&&v!==null)Object.values(v).forEach(verify);else if(!['number','boolean'].includes(typeof v)||typeof v==='number'&&!Number.isFinite(v))throw 0};verify(x)
 if(!(x.c.groups||x.c.f).length||!x.results.length||!Array.isArray(x.graphs))throw 0
 c=migrate(x.c);results=x.results;jobs=results;graphs=x.graphs;state=2;render()
 }catch{state=0;alert('Выберите корректный файл демонстрации')}}
const select=(t,id,arr)=>'<label>'+t+'<select id="'+id+'">'+arr.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('')+'</select></label>'
const metrics=['Итерации','Вычисления функции','Вычисления градиента','Поверхность и путь']
function graphDialog(){
 dialog('Добавить график','<div class="fields">'+select('Показатель','metric',metrics)+'</div><div id="options"></div>'+actions('Построить','newGraph()'))
 $('#metric').onchange=()=>{
 $('#options').innerHTML='<div class="fields">'+(val('metric')==='3'?select('Запуск','run',results.map((r,i)=>i+1+' · '+name('f',r.f)+' / '+name('m',r.m)))+'<div id="axes"></div>':select('Горизонтальная ось','axis',['Размерность','Обусловленность']))+'</div>'
 if($('#run')){$('#run').onchange=()=>{let a=results[+val('run')].p.map((_,i)=>'x'+(i+1));$('#axes').innerHTML=select('X','xx',a)+select('Y','yy',a);$('#yy').value=1};$('#run').onchange()}
 };$('#metric').onchange()
}
function newGraph(){
 let m=+val('metric')
 if(m===3&&(!c.d[0]||!c.d[1]||val('xx')===val('yy')))return alert('Нужны две разные оси, сохранённые координаты и значения функции.')
 graphs.push(m===3?[3,+val('run'),+val('xx'),+val('yy')]:[m,+val('axis')]);D.close();plotAll();dirty=true
}
function plotAll(){
 $('#plots').innerHTML=graphs.map((g,i)=>'<div class="panel">'+row('<h3>'+metrics[g[0]]+'</h3>'+gap+icon('×','graphs.splice('+i+',1);plotAll()','Убрать'))+chart(...g)+'</div>').join('')+(results.length?row(add('Добавить график','graphDialog()'),'section'):'')
}
function chart(m,a,x,y){
 let svg='<svg class="chart" viewBox="0 0 640 300">',legend=''
 if(m===3){
 let r=results[a]
 const proj=(u,v,h)=>[320+155*(u-v),184+49*(u+v)-h]
 for(let j=0;j<=20;j++)for(let swap of [0,1]){
 let line=[]
 for(let i=0;i<=20;i++){let u=i/10-1,v=j/10-1;line.push(proj(swap?v:u,swap?u:v,50*(u*u+v*v)))}
 svg+='<polyline fill="none" stroke="#7999bb" points="'+line.join(' ')+'"/>'
 }
 let pts=Array.from({length:Math.min(5000,r.steps)+1},(_,i)=>{let t=1-i/Math.min(5000,r.steps),u=-.9*t,v=.7*t*t;return proj(u,v,50*(u*u+v*v))})
 svg+='<polyline fill="none" stroke="#c33839" points="'+pts.join(' ')+'"/>'+pts.map(([u,v])=>'<circle cx="'+u+'" cy="'+v+'" r="3" fill="#c33839"/>').join('')
 legend='Условная поверхность · оси x'+(x+1)+', x'+(y+1)+', F · '+name('f',r.f)+' / '+name('m',r.m)
 }else{
 let rs=results.filter(r=>!a||r.f.k),key=['steps','evals','grad'][m],attr=a?'k':'n'
 if(!rs.length)return '<p>Обусловленность неизвестна. Добавьте задачу через генератор.</p>'
 let max=Math.max(...rs.map(r=>r[key])),xs=[...new Set(rs.map(r=>r.f[attr]))].sort((a,b)=>a-b)
 const pos=i=>55+540*(i+1)/(xs.length+1)
 for(let i=0;i<=4;i++)svg+='<path d="M55 '+(248-i*54)+'h540" stroke="#ddd"/><text x="8" y="'+(253-i*54)+'">'+Math.round(max*i/4)+'</text>'
 xs.forEach((v,i)=>svg+='<text x="'+pos(i)+'" y="273">'+v+'</text>')
 let colors=['#5146c8','#00796b','#b84223','#315e98']
 rs.forEach(r=>{let i=c.m.findIndex(o=>key('m',o)===key('m',r.m)),z=colors[i%4],p=pos(xs.indexOf(r.f[attr])),q=248-r[key]*216/max
 svg+='<g transform="translate('+p+' '+q+')" stroke="'+z+'" stroke-width="2" fill="'+(r.limit?'white':z)+'"><title>'+name('m',r.m)+' · '+r[key]+'</title>'+(i%2?'<rect x="-5" y="-5" width="10" height="10"/>':'<circle r="5"/>')+'</g>'})
 legend=(a?'Обусловленность':'Размерность')+' · '+c.m.map((o,i)=>'<span style="color:'+colors[i%4]+'">'+(i%2?'■ ':'● ')+name('m',o)+'</span>').join('　')
 }
 return svg+'</svg><p>'+legend+'</p>'
}
function geometry(){
 main.innerHTML=title('Анализ геометрии','Равномерная сетка с включёнными границами. Пробный расчёт доступен для двумерных версий функций библиотеки.')+'<div class="panel">'+select('Функция','gf',libraryIds.map(i=>funcs[i]))+'<div class="fields">'+field('Нижняя граница','min',-5)+field('Верхняя граница','max',5)+field('Узлов на ось','nodes',101)+'</div><details><summary>Настроить каждую переменную</summary><div id="per"></div></details><div id="estimate" class="note"></div></div><div id="answer"></div>'
 foot.innerHTML='<small>Значения функции вычисляются в браузере</small>'+gap+btn('Рассчитать','calculate()','primary')
 function sync(){$('#per').innerHTML=[0,1].map(i=>'<div class="fields">'+field('x'+(i+1)+' · от','a'+i,val('min'))+field('до','b'+i,val('max'))+field('Узлов','n'+i,val('nodes'))+'</div>').join('');$('#per').oninput=estimate;estimate()}
 for(let k of ['min','max','nodes'])$('#'+k).oninput=sync
 $('#gf').value='2';$('#gf').onchange=estimate;sync()
}
function estimate(){
 let axes=[0,1].map(i=>['a','b','n'].map(k=>+val(k+i))),n=axes[0][2]*axes[1][2]
 $('#answer').innerHTML=''
 let ok=axes.every(([a,b,n])=>a<b&&n>=3&&Number.isInteger(n))
 $('#estimate').textContent=ok?n.toLocaleString('ru')+' узлов · '+(n*8/1e6).toFixed(3)+' МБ для массива значений'+(n>1e6?' · В прототипе доступно до 1 млн узлов':''):'Проверьте границы и количество узлов (от 3).'
 foot.querySelector('button').disabled=!ok||n>1e6
 return axes
}
function calculate(){
 let [[a,b,n],[d,e,m]]=estimate(),f=gridFunctions[libraryIds[+val('gf')]]
 let z=new Float64Array(n*m),best=Infinity,at=[],count=0,local=[],bad=0
 const pt=(i,j)=>[a+i*(b-a)/(n-1),d+j*(e-d)/(m-1)],fmt=p=>'('+p.map(x=>+x.toFixed(5)).join('; ')+')'
 for(let i=0;i<n;i++)for(let j=0;j<m;j++){let v=z[i*m+j]=f(...pt(i,j));if(v<best){best=v;at=pt(i,j);count=1}else if(v===best)count++}
 for(let i=1;i<n-1;i++)for(let j=1;j<m-1;j++){
 let k=i*m+j,min=true
 for(let h of [1,m,m-1,m+1]){if(z[k]>Math.min(z[k-h],z[k+h]))min=false;if(z[k]>(z[k-h]+z[k+h])/2+1e-9)bad++}
 if(min)local.push(fmt(pt(i,j)))
 }
 $('#answer').innerHTML='<div class="panel"><h2>Минимум на сетке · '+Number(best.toPrecision(6))+'</h2><p>Один из лучших узлов '+fmt(at)+' · Всего '+count+'</p><div class="item">Внутренние кандидаты по 8 соседям · '+local.length+'　'+local.slice(0,5).join(' ')+'</div><p>'+(bad?'Нарушений условия выпуклости на соседних тройках · '+bad:'На проверенных точках нарушений выпуклости не обнаружено')+'</p></div>'
}
render()

