function makeLab(){
 const data=model.worlds,db=data.records,mode=$('labMode'),seeds=$('labSeed'),people=$('labClip'),ab=$('labArm');
 const rows=$('labRow'),doses=$('labDose'),body=$('pairLab'),screen=$('labChart'),paint=screen.getContext('2d');
 const titles={main:'当前曲线',fine:'质量加密 · 21 档',edge:'重笔 80% · 含重复',pulse:'接管时机 · 受力',sham:'接管时机 · 未受力',strict:'重置复核 · A B C M',bg:'物理背景 · 多项随机',torsion:'扭转摩擦 · 训练配方'};
 const fill=(el,entries,prefer=null)=>{el.replaceChildren(...entries.map(([v,t])=>option(v,t)));if(entries.some(([v])=>String(v)===String(prefer)))el.value=prefer};
 fill(mode,['main',...Object.keys(data.extra)].map(key=>[key,titles[key]]));
 fill(people,model.order.map(c=>[c,'动作 '+String(c).padStart(3,'0')]));
 const memory=new Map;
 let ref=[],col=0,line=0,count=0,pick=0,idx='',direct=false,solo=false,switching=false,strict=false,background=false,ct=0;
 let box=null;
 function result(job,g,n){
  const id=job+'|'+g;
  if(!memory.has(id))memory.set(id,atob(db[job].values[g]));
  const a=memory.get(id),j=3*n;
  const tick=a.charCodeAt(j)+256*a.charCodeAt(j+1),b=a.charCodeAt(j+2);
  return {job,g,tick,frame:tick-49,b,ok:(b&1)===1}
 }
 function readCol(d,x){
  const w=pick*count+x;
  return [result(d.job,d.arm,w),...(solo?[]:[result(d.other,d.b,w)])]
 }
 function describe(v){
  if(v.ok)return '完整通过';
  return [(v.b&2)&&'位置越界',(v.b&4)&&'倾角越界',(v.b&8)&&'掉笔标志',(v.b&128)&&'数值异常'].filter(Boolean).join('、')||'超时';
 }
 function colors(){
  const dark=matchMedia('(prefers-color-scheme: dark)').matches;
  return dark?['#314956','#f6ac60','#55cbbb','#8bb3f5']:['#e0e7eb','#be621a','#008376','#567daa']
 }
 function rebuild(reset=true){
  direct=mode.value==='main';
  switching=['pulse','sham'].includes(mode.value);
  strict=mode.value==='strict';
  background=['bg','torsion'].includes(mode.value);
  solo=!direct&&!switching&&!strict&&!background;
  const store=direct?data.lookup[study+'_'+k]:data.extra[mode.value];
  const both=direct?Object.keys(store[0]):[String(db[store[0].job].seed)];
  fill(seeds,both.map(x=>[x,x]),seeds.value);seeds.disabled=both.length===1;
  $('labArmBox').hidden=!(direct||strict);
  if(direct||strict){
    const choices=['CB','BA','CA',...(strict?['CM','MB','MA']:[])];
    fill(ab,choices.map(z=>[z,z[0]+' 和 '+z[1]]),ab.value);
  }
  idx=study+'_'+k;
  const names=ab.value.split('');
  if(direct){
   ref=levels.map((level,i)=>({x:level.x,label:fmt(level.x),id:xLabel(level.x),job:store[i][seeds.value],arm:names[0],other:store[i][seeds.value],b:names[1]}));
   mode.options[0].textContent='当前曲线 · '+meta[k].title;
  }else if(strict){
   ref=store.map(d=>({...d,b:names[1],arm:names[0],other:d.job,label:fmt(d.x),id:fmt(d.x)+' g'}));
  }else{
   ref=store.map(d=>({...d,b:switching?'S':background?'C':null,label:fmt(d.x)+(d.rep?' 复':''),id:fmt(d.x)+(switching?' ms':' g')+(d.rep?' 复测':'')}));
  }
  const old=count;
  count=db[ref[0].job].n;
  pick=model.order.indexOf(+people.value);
  if(reset)line=direct?selected:(switching?0:Math.max(0,ref.findIndex(d=>d.x===(mode.value==='edge'?185:35))));
  line=Math.min(Math.max(line,0),ref.length-1);col=Math.min(col,count-1);
  for(const d of ref){
    d.colors=[];d.success=0;d.won=0;d.lost=0;
    for(let j=0;j<count;j++){
      const [l,r]=readCol(d,j);
      d.colors.push(2*Number(l.ok)+Number(!!r&&r.ok));
      d.success+=Number(l.ok);d.won+=Number(l.ok&&!r?.ok);d.lost+=Number(!l.ok&&r?.ok===true)
    }
  }
  if(old!==count)fill(rows,Array.from({length:count},(_,i)=>[i,String(i)]));
  fill(doses,ref.map((d,i)=>[i,d.id]));
  const d=ref[line],l=background?'改后 C':switching?'接管':d.arm,r=background?'原 C':switching?'S':d.b;
  const tag=solo?['失败','','C 成功','']:['都失败','仅 '+r+' 成功','仅 '+l+' 成功','都成功'];
  const pal=colors();$('labKey').replaceChildren();
  for(const i of solo?[2,0]:[2,1,3,0]){
   const span=elem('span',tag[i]),mark=elem('i','');mark.style.background=pal[i];span.prepend(mark);$('labKey').append(span);
  }
  const lead=strict?'35 g 和 150 g 的 A、B、C、M 起始数组均逐字节相同。M 回放标准成功指令的逐帧均值。该批次独立于主曲线':background?(mode.value==='bg'?'同一质量下，尺寸、质心、两种滑动摩擦共同在公开范围内变化':'同一质量下，只将扭转摩擦改为训练配方的混合抽样')+'。横向选一组世界，纵向比较质量（g）':direct?model.study[study]+'，'+meta[k].axis:mode.value==='fine'?'C 的独立质量加密（g）':mode.value==='edge'?'C 的重端定位（g）。185 复为同设置第二次执行，单列检查数值分叉':'同一世界无外力指令一直回放到接管前。S 全程回放，接管时间单位为 ms';
  $('labIntro').textContent=lead+'。每列复用同一个世界序号和传感随机过程。每行一个实测档位，右侧为'+l+'的完成率。';
  $('labDirection').textContent='列为动作内行号 0–'+(count-1);
  $('labTip').textContent=(switching?'显示全部世界。共同在险标签只供核查，不删去早期失败。':'保持段帧号为负，0 是动作首帧。相同世界也可能因接触求解发生分叉。')+' 点击色格或使用方向键选取。CSV 含本动作、当前种子的所有行和档位。';
  ct++;paintAll()
 }
 function graph(){
   if(!body.open||!ref.length)return;
   const w=screen.getBoundingClientRect().width;
   if(w<=0)return;
   const small=w<500,pad=small?46:64,right=small?46:60,hrow=strict?31:small?21:22,top=25;
   const h=hrow*ref.length+top+6,dpr=Math.max(1,Math.min(3,devicePixelRatio||1));
   screen.width=Math.round(w*dpr);screen.height=Math.round(h*dpr);screen.style.height=h+'px';paint.setTransform(dpr,0,0,dpr,0,0);
   const pw=w-pad-right,ww=pw/count;
   box={left:pad,top,ww,hrow};
   const style=getComputedStyle(screen),ink=style.getPropertyValue('--ink'),soft=style.getPropertyValue('--soft'),pal=colors();
   const text=(s,x,y,align='left',bold=false)=>{paint.textAlign=align;paint.textBaseline='middle';paint.font=(bold?'650 ':'')+(small?'11px':'12px')+' Arial, "Microsoft YaHei", sans-serif';paint.fillStyle=bold?ink:soft;paint.fillText(s,x,y)};
   const nt=small?3:Math.min(7,Math.ceil(pw/80));
   text('行号',pad-8,12,'right');text('完成率',w-2,12,'right');
   for(let i=0;i<nt;i++){
    const at=Math.round((count-1)*i/(nt-1));text(String(at),pad+(at+.5)*ww,12,'center')
   }
   for(let i=0;i<ref.length;i++){
    const a=ref[i],t=top+i*hrow,y=t+hrow/2;
    text(a.label,pad-8,y,'right',i===line);
    text(perc(a.success/count),w-2,y,'right',i===line);
    const gutter=ww>7?1:0;
    for(let j=0;j<count;j++){
     paint.fillStyle=pal[a.colors[j]];
     const x=Math.round((pad+j*ww)*dpr)/dpr;
     const xr=Math.round((pad+(j+1)*ww)*dpr)/dpr;
     paint.fillRect(x,t+1,Math.max(.2,xr-x-gutter),hrow-2);
    }
   }
   const px=pad+(col+.5)*ww,py=top+line*hrow+hrow/2;
   paint.strokeStyle=ink;paint.lineWidth=1;
   paint.strokeRect(px-Math.max(ww/2,1),top,Math.max(2,ww),hrow*ref.length);
   paint.beginPath();paint.arc(px,py,Math.min(7.2,Math.max(4,ww*.37)),0,Math.PI*2);
   paint.strokeStyle='#fff';paint.lineWidth=4;paint.stroke();
   paint.strokeStyle='#132e43';paint.lineWidth=1.7;paint.stroke();
 }
 function paintAll(){
  if(!ref.length)return;
  const d=ref[line],world=pick*count+col;
  rows.value=String(col);doses.value=String(line);
  let info=readCol(d,col);
  if(direct||strict)info=Array.from(strict?'ABCM':'ABC').map(g=>result(d.job,g,world));
  const words=background?'仅改后成功 '+d.won+'　仅原条件成功 '+d.lost:(direct||strict)?'仅 '+d.arm+' 成功 '+d.won+'　仅 '+d.b+' 成功 '+d.lost:switching?(d.eligible[world]==='1'?'共同在险':'只计入全组'):'C 完成 '+d.success+' / '+count;
  $('labStatus').textContent='世界 '+world+'　·　'+words;
  $('labCallout').replaceChildren(...info.map((q,i)=>{
    const label=background?(i===0?'改后 C':'原 C'):q.g;
    const node=elem('section',''),status=elem('strong',label+'　'+describe(q));
    status.style.color=q.ok?'var(--c)':'var(--ink)';
    node.append(status,elem('span',(q.b&16?'保持期':'动作期')+'　帧 '+q.frame+'　·　控制步 '+q.tick),elem('small',q.job));
    return node
  }));
  screen.setAttribute('aria-label','动作 '+people.value+'，第 '+col+' 行，'+d.id+'，'+info.map((q,i)=>(background?(i===0?'改后 C':'原 C'):q.g)+' '+describe(q)).join('，'));
  graph()
 }
 function locate(e){
  if(!box||!ref.length)return;
  const rect=screen.getBoundingClientRect();
  let x=Math.floor((e.clientX-rect.left-box.left)/box.ww),y=Math.floor((e.clientY-rect.top-box.top)/box.hrow);
  if(y<0||y>=ref.length)return;
  if(x>=0&&x<count)col=x;
  line=y;
  paintAll()
 }
 screen.onpointerdown=locate;
 screen.onpointermove=e=>{if(e.buttons===1)locate(e)};
 screen.onkeydown=e=>{
  const move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(!move)return;e.preventDefault();
  col=Math.max(0,Math.min(count-1,col+move[0]));line=Math.max(0,Math.min(ref.length-1,line+move[1]));paintAll()
 };
 doses.onchange=()=>{line=+doses.value;paintAll()};
 rows.onchange=()=>{col=+rows.value;paintAll()};
 mode.onchange=()=>rebuild();
 seeds.onchange=people.onchange=ab.onchange=()=>rebuild(false);
 function sync(){
  if(!body.open)return;
  if(mode.value==='main'&&clip!=='all')people.value=clip;
  if(mode.value==='main'||!ref.length)rebuild();
 }
 body.addEventListener('toggle',sync);
 $('openPairs').onclick=()=>{
  mode.value='main';body.open=true;sync();body.scrollIntoView({block:'start',behavior:'instant'})
 };
 $('labDownload').onclick=()=>{
  const rows=[['group','factor','level','seed','clip','row','world','job','arm','last_tick','end_frame',...data.names,'eligible'].join(',')];
  for(const d of ref)for(let i=0;i<count;i++){
    const w=pick*count+i;
    const items=(direct||strict)?Array.from(strict?'ABCM':'ABC').map(g=>result(d.job,g,w)):readCol(d,i);
    for(const q of items)rows.push([direct?study:mode.value,direct?(k==='delay'?'delay_ms':k):(switching?'enable_ms':'mass'),d.x,seeds.value,people.value,i,w,q.job,q.g,q.tick,q.frame,...data.names.map((n,j)=>(q.b>>j)&1),d.eligible?.[w]||''].join(','))
  }
  const u=URL.createObjectURL(new Blob(['\ufeff'+rows.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8;'}));
  const a=elem('a','');a.download=['Dex5s-worlds',direct?k:mode.value,seeds.value,people.value].join('-')+'.csv';a.href=u;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),3000)
 };
 new ResizeObserver(()=>graph()).observe(screen);
 matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{if(body.open)rebuild(false)});
 return {sync}
}

