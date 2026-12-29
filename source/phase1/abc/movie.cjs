// Render each measured pose of the longest reference motion at native resolution.
// Example: node abc/movie.cjs replay.html frames full
const {localPage}=require("./browser.cjs");
const fs = require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const input = process.argv[2], dest = process.argv[3], full = process.argv[4]==="full";
fs.mkdirSync(dest,{recursive:true});
function install() {
  const c = document.createElement("canvas");
  c.width=1920;c.height=1080;
  const ctx=c.getContext("2d",{alpha:false});
  const screen=document.getElementById("scene");
  const title=["参考轨迹","固定残差回放","实时策略"];
  const palette=["#b8c6d6","#ffc268","#68e4c5"], pale="#a9b9c9", white="#f5f7fb",
        red="#ff9588",bg="#101820",pcol="#98caff",acol="#f9c269";
  const text=(str,x,y,size,color=white,weight=400,align="left",numerals=false)=>{
    ctx.textAlign=align;ctx.textBaseline="middle";ctx.fillStyle=color;
    ctx.font=weight+" "+size+'px '+(numerals?'"Consolas","Menlo",':'')+'"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif';
    ctx.fillText(str,x,y);
  };
  function line(x1,y1,x2,y2,color,lw=1,dash=[]) {
    ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=lw;
    ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();ctx.setLineDash([]);
  }
  function box(x,y,w,h,r,color){
    ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fillStyle=color;ctx.fill();
  }
  function dot(x,y,r,col) {
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();
  }
  function plot(x,y,w,h,a,i,t) {
    const u = k=>x+w*k/(active.frames-1), v=z=>y+h*(1-Math.min(z,1.23)/1.23);
    line(x,v(1),x+w,v(1),"#617285",1.6,[7,6]);
    line(x,v(0),x+w,v(0),"#405367",1.5);
    line(u(49),y,u(49),v(0),"#37485a",1.5);
    line(u(t),y+1,u(t),v(0),pale,1.6);
    const curve = (ar,f,col)=>{
      ctx.beginPath();
      for(let j=0;j<=i;j++){
        if(j===0)ctx.moveTo(u(j),v(ar[j]/f));else ctx.lineTo(u(j),v(ar[j]/f));
      }
      ctx.lineWidth=2.9;ctx.lineJoin="round";ctx.strokeStyle=col;ctx.stroke();
      dot(u(i),v(ar[i]/f),4.8,col);
    };
    curve(a.pos,5500,pcol);curve(a.tilt,6500,acol);
  }
  window.renderTrial=(t,strip=false)=>{
    show(t);
    const s=active, plane=screen.getBoundingClientRect(), sx=screen.width/plane.width, sy=screen.height/plane.height;
    const time=k=>((k-49)/50).toFixed(2)+" s";
    ctx.fillStyle=bg;ctx.fillRect(0,0,1920,1080);
    text("DEX5S    /    SIMULATION    /    CLIP  "+s.c,60,46,22,palette[2],650);
    text("同一初态下的三组转笔试验",57,105,45,white,650);
    text("无额外扰动     ·     物理参数随机化     ·     保留观测噪声",1860,50,25,white,550,"right");
    text(s.mass.toFixed(1)+" g     /     直径 "+s.diameter.toFixed(2)+" mm     /     长度 "+s.length.toFixed(1)+" mm     /     种子 "+s.seed+"     /     环境 "+s.id,
         1860,103,23,pale,400,"right");
    for(const [j,g] of groups.entries()){
      const x=60+606*j,w=588,a=s.arms[g],i=Math.min(t,a.stop),done=t>=a.stop;
      const tag=done?a.reason:(t<49?"首帧保持":"转笔中"),rect=panes[g].zone.getBoundingClientRect();
      const grad=ctx.createLinearGradient(0,164,0,927);
      grad.addColorStop(0,"#223040");grad.addColorStop(1,"#18232f");
      box(x,163,w,765,20,grad);
      text(g,x+26,211,36,palette[j],700);
      text(title[j],x+69,211,32,white,650);
      text(tag,x+w-25,212,24,done?(a.success?palette[2]:red):palette[j],600,"right");
      const px=(rect.x-plane.x)*sx,py=(rect.y-plane.y)*sy,pw=rect.width*sx,ph=rect.height*sy;
      const sc=Math.min(554/pw,494/ph);
      ctx.drawImage(screen,px,py,pw,ph,x+(w-pw*sc)/2,487-ph*sc/2,pw*sc,ph*sc);
      if(done && !a.success){
        box(x+18,677,189,43,8,"#101820e6");
        text("定格于 "+time(i),x+31,699,21,"#efc5bd",500);
      }
      line(x+25,744,x+w-25,744,"#3a4d5f",1.7);
      text("位置误差",x+25,782,22,pcol,500);
      text((a.pos[i]/1000).toFixed(2)+" cm",x+132,782,29,pcol,600,"left",true);
      text("倾角误差",x+w-240,782,22,acol,500);
      text((a.tilt[i]/100).toFixed(1)+"°",x+w-26,782,29,acol,600,"right",true);
      plot(x+26,811,w-52,89,a,i,t);
    }
    line(61,972,101,972,"#ffbc5b",10);text("仿真笔",117,972,22,white,500);
    line(230,972,277,972,"#55ebcc",5,[12,5]);text("参考轴线",293,972,22,white,500);
    text("误差图的水平虚线分别对应位置 5.5 cm、倾角 65°",473,972,22,pale,400);
    text(time(t)+" / "+time(s.frames-1),1860,973,31,white,600,"right",true);
    text("Unitree  Dex5s    /    仿真位姿回放    /    50 Hz    /    动作开始前保持首帧，首次终止后画面定格",60,1033,21,pale);
    text("单个配对案例，整体成功率见报告",1860,1033,21,pale,400,"right");
    if(!strip)return c.toDataURL("image/png").split(",")[1];
    const q=document.createElement("canvas");q.width=1836;q.height=670;
    q.getContext('2d').drawImage(c,42,145,q.width,q.height,0,0,q.width,q.height);
    return q.toDataURL("image/png").split(",")[1];
  };
}
localPage(input,{width:1920,height:1240},async page=>{
  await page.waitForFunction(()=> !document.getElementById("play").disabled);
  await page.addStyleTag({content:"main{max-width:1920px!important;padding:20px 54px!important}.viewport{height:500px!important}.views{gap:18px!important}"});
  await page.locator("#clip").selectOption("002");
  await page.waitForFunction(()=>active.c==="002" && !document.getElementById("play").disabled);
  const info = await page.evaluate(()=>({seed:active.seed,d:active.d,clip:active.c,id:active.id,n:active.frames,
          software,arms:groups.map(g=>[g,active.arms[g].reason,active.arms[g].stop])}));
  console.log(info); assert.equal(info.d,0);assert.equal(info.seed,42);assert.equal(info.id,256);
  await page.evaluate(install);
  const write=async(t,name,strip=false)=>{
    const result=await page.evaluate(([t,strip])=>window.renderTrial(t,strip),[t,strip]);
    fs.writeFileSync(path.join(dest,name+".png"),Buffer.from(result,"base64"));
  };
  await write(info.arms[1][2],"case-strip",true);
  const times=full?Array.from({length:info.n},(_,i)=>i):[0,100,177,275,486,758,info.n-1];
  for(const t of times){
    await write(t,String(t).padStart(4,"0"));
    if(t%100===0)console.log("frame",t);
  }
  fs.writeFileSync(path.join(dest,"case.json"),JSON.stringify(info,null,2));
}).catch(e=>{console.error(e);process.exitCode=1});

