// Interactive diagnostics. Values come from unquantized traces at 50 Hz.
// Displayed angles use rad or degrees as marked. No playback after first failure.
let plotInfo=null;
const gc={A:"#bac6db",B:"#ffbd65",C:"#68e4c5"}, chart=$("traceChart"),metric=$("metric");
const fingerNames={thumb:"拇指",index_finger:"食指",middle_finger:"中指",ring_finger:"无名指",little_finger:"小指"};
for(const [i,q] of D.joints.entries()){
 const finger=Object.keys(fingerNames).find(k=>q.startsWith("right_"+k+"_"));
 const axis=q.replace("right_"+finger+"_","").replace("_joint","");
 metric.add(new Option((i+1).toString().padStart(2,"0")+"　"+fingerNames[finger]+" "+axis,String(i)));
}
function updateStats(){
 const all=$("scope").value==="all",j=all?1:0,p=active.pairs[j],pc=x=>(100*x).toFixed(1);
 $("aggTitle").textContent=all?"全部十段":"动作 "+active.c;
 $("aggSeeds").textContent="配对样本为每组 "+p.n+" 次";
 $("aggRows").innerHTML=groups.map(g=>{
   const d=active.arms[g].population[j];
   return '<tr><td style="color:'+gc[g]+'"><b>'+number(g)+'</b> <span class="agName">'+names[g]+'</span></td><td>'+d.success+' / '+d.n+'</td><td><b>'+pc(d.success/d.n)+'%</b></td><td>'+pc(d.survival)+'%</td></tr>';
 }).join("");
 $("aggDelta").textContent="第 3 组 − 第 2 组　"+(p.diff>0?"+":"")+pc(p.diff)+" 个百分点";
 $("aggCi").textContent=p.degenerate?"配对重采样区间退化为单点，不能据此消除总体不确定性。":"配对 95% 区间为 "+pc(p.lo)+" 至 "+pc(p.hi)+" 个百分点";
 $("aggCounts").textContent="在第 2 和第 3 组的配对试验中，仅第 3 组成功 "+p.better+" 次，仅第 2 组成功 "+p.worse+" 次，两组结果相同 "+p.equal+" 次。";
}
$("scope").onchange=updateStats;
function plotVals(g,t,m){
 const a=active.arms[g];
 if(t>a.stop)return NaN;
 if(m==="pos")return a.pos[t]/1000;
 if(m==="gap")return a.gap[t]/100;
 if(m==="contacts"||m==="age")return a[m][t];
 if(m==="tilt")return a.tilt[t]/100;
 if(m==="rms"||m==="delta"){
    let sum=0;
    if(m==="delta"&&t>active.arms.B.stop)return NaN;
    for(let i=t*22;i<(t+1)*22;i++){
       const v=a.eff[i]-(m==="delta"?active.arms.B.eff[i]:0);
       sum+=v*v;
    }
    return Math.sqrt(sum/22)/10000;
 }
 return a.eff[t*22+Number(m)]/10000;
}
function drawTrace(){
 if(!active)return;
 const m=metric.value,delta=m==="delta";
 const w=Math.max(245,Math.round(chart.getBoundingClientRect().width)),h=187,L=45,R=w-13,T=14,H=150;
 const lab=(x,y,s,c="#adbdcb",anchor="start")=>'<text text-anchor="'+anchor+'" x="'+x+'" y="'+y+'" fill="'+c+'" font-size="12.6">'+s+'</text>';
 const seg=(x,y,x1,y1,c="#344554",dash="none")=>'<line x1="'+x+'" y1="'+y+'" x2="'+x1+'" y2="'+y1+'" stroke="'+c+'" stroke-width="1.2" stroke-dasharray="'+dash+'"/>';
 const limit=m==="pos"?5.5:m==="tilt"?65:null, u=m==="pos"?" cm":m==="tilt"?"°":m==="gap"?" mm":m==="contacts"?" 个":m==="age"?" ms":" rad";
 const gs=delta?["C"]:groups;
 const last=active.frames-1, xs=t=>L+(R-L)*t/last;
 const data=gs.map(g=>Array.from({length:Math.min(active.arms[g].stop,delta?active.arms.B.stop:last)+1},(_,i)=>plotVals(g,i,m)));
 const peak=Math.max(.005,...data.flat()),v0=Number.isInteger(Number(m))?-.6:m==="gap"?Math.min(-5,Math.floor(Math.min(...data.flat())/5)*5):0;
 const vmax=m==="gap"?10*Math.ceil(peak/10):m==="pos"?Math.ceil(Math.max(6,peak)):m==="tilt"?10*Math.ceil(Math.max(70,peak)/10):v0<0?.6:Math.max(.01,Math.ceil(peak*20)/20);
 const ys=v=>H-(H-T)*(v-v0)/(vmax-v0);
 const tickfmt=v=>Math.abs(v)<1e-6?"0":String(+v.toFixed(limit?1:3));
 let content="";
 if(active.fork!=null){
    const x=xs(active.fork);
    content+=seg(x,T,x,H,"#ffca6b","3 3")+lab(x,H+23,"分岔","#ffca6b","middle");
 }
 if(active.onset!=null){
    const x=xs(active.onset),end=xs(active.onset+15);
    content+='<rect x="'+x+'" y="'+T+'" width="'+(end-x)+'" height="'+(H-T)+'" fill="#ffca6b" opacity=".18"/>'+seg(x,T,x,H,"#ffca6b","3 3")+lab(x+(w>480?9:4),T+12,"施力","#ffd680","start");
 }
 for(let j=0;j<=2;j++){
   const v=v0+j/2*(vmax-v0),y=ys(v);
   content+=seg(L,y,R,y)+lab(L-7,y+4,tickfmt(v),"#adbdcb","end");
 }
 if(m==="gap")content+=seg(L,ys(0),R,ys(0),"#e89188","5 5");
 if(limit!==null)content+=seg(L,ys(limit),R,ys(limit),"#d88f8f","5 5");
 const step=w<465?5:w<850?3:2;
 for(let v=0;v<(last-49)/50-0.3;v+=step){
   const x=xs(49+v*50);
   if(w>520&&R-x<72)continue;
   if(active.fork!=null&&Math.abs(x-xs(active.fork))<40)continue;
   content+=seg(x,T,x,H,v===0?"#748290":"#293846","4 5")+lab(x,H+23,v+" s","#b9c3cf","middle");
 }
 if(w>520)content+=lab(R,H+23,fmt(last),"#b9c3cf","end");
 for(const [j,g] of gs.entries()){
   const vals=data[j],xy=vals.map((v,i)=>xs(i).toFixed(2)+","+ys(v).toFixed(2)).join(" ");
   content+='<polyline stroke="'+gc[g]+'" stroke-width="2.15" fill="none" stroke-linejoin="round" stroke-linecap="round" points="'+xy+'"/>';
   content+='<circle cx="'+xs(vals.length-1)+'" cy="'+ys(vals[vals.length-1])+'" r="3.4" fill="'+gc[g]+'"/>';
 }
 content+='<line id="plotNow" y1="'+(T-4)+'" y2="'+(H+1)+'" stroke="#fff" stroke-width="1.5"/>';
 chart.setAttribute("viewBox","0 0 "+w+" "+h);chart.innerHTML=content;
 const readout=$("traceRead");
 readout.innerHTML=gs.map(g=>'<span style="color:'+gc[g]+'">'+(delta?"3 − 2":number(g))+'　<b id="val'+g+'"></b></span>').join("");
 const help=m==="gap"?"按圆柱中心和轴向计算到桌面的最低距离。零线代表几何平面。官方连续三帧判据可在距地面 10 mm 内触发。":m==="contacts"?"每个控制步结束时检测到几何接触的手部连杆数，不能据此判断接触力。":m==="age"?"本步策略输入读取到的笔观测年龄。":limit!==null?"红色虚线为终止阈值 "+limit+u+"。":m==="delta"?"同一帧上第 3 和第 2 组的 22 维滤波残差相减，再计算均方根。两组均有效时才显示。":m==="rms"?"每组 22 个关节滤波后残差的均方根。":"所选关节的滤波后残差，未加参考关节角。";
 $("traceHelp").textContent=help+"  点击或拖动曲线区域同步定位，负时间为保持期，终止后不再绘制。";
 plotInfo={m,u,xs,gs,L,R,w,limit};
 moveTrace();
}
function moveTrace(){
 if(!plotInfo||!active)return;
 const {m,u,xs,gs,limit}=plotInfo,x=xs(frame);
 const l=$("plotNow");l.setAttribute("x1",x);l.setAttribute("x2",x);
 for(const g of gs){
   const v=plotVals(g,frame,m);
   $("val"+g).textContent=Number.isFinite(v)?v.toFixed(m==="gap"?2:m==="contacts"||m==="age"?0:limit===65?1:limit?2:4)+u:"已终止";
 }
 $("caseNow").textContent=fmt(frame);
}
function seekGraph(e){
 if(!plotInfo||!active)return;
 const b=chart.getBoundingClientRect(),v=(e.clientX-b.x)/b.width*plotInfo.w;
 pause();show((v-plotInfo.L)/(plotInfo.R-plotInfo.L)*(active.frames-1));
}
chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);seekGraph(e)};
chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))seekGraph(e)};
metric.onchange=drawTrace;
new ResizeObserver(()=>drawTrace()).observe(chart);

