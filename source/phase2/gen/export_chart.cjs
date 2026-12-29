// Optional local-only export of the report's paired mass plot for slides and notes.
const {localPage}=require('../abc/browser.cjs');
const fs=require('node:fs'),path=require('node:path');
const [source,dest]=process.argv.slice(2);
if(!source||!dest)throw Error("Pass study.html and the target PNG filename");
localPage(source,{width:1536,height:1200},async page=>{
  await page.evaluate(()=>{
    const chart=document.querySelector('#p1 figure svg');
    if(!chart||chart.viewBox.baseVal.width!==684)throw Error("Missing mass plot");
    const frame=document.createElement("article");
    frame.setAttribute("style","box-sizing:content-box;background:white;border:0;width:684px;margin:0;padding:21px 30px 19px;zoom:2");
    frame.innerHTML='<div style="border-top:3px solid #123048;display:flex;justify-content:space-between;align-items:baseline;padding:15px 0 19px;"><b style="color:#152c40;font-size:20px">Dex5s 转笔　·　质量变化下的整段完成率</b><span style="color:#4b6275;font-size:13px">10 段已知动作　/　每档每组 1,280 次</span></div>';
    chart.style.display="block";
    frame.append(chart);
    const foot=document.createElement("div");
    foot.setAttribute("style","border-top:1px solid #ccdae2;margin:9px 0 0;padding:11px 0 0;font-size:13.1px;color:#4b6275;line-height:1.65");
    foot.innerHTML='标称笔为 35 g、直径 16 mm、长 230 mm。只改变质量与对应圆柱惯量。浅色带为公开训练范围 20–75 g。<br>上图为官方判据下的仿真完成率与 Wilson 95% 区间。下图为同世界配对差与分层重采样 95% 区间。';
    frame.append(foot);
    document.body.replaceChildren(frame);
    document.body.style.cssText="margin:0;background:white;padding:0;";
  });
  await page.evaluate(()=>document.fonts.ready);
  const bounds=await page.locator('article').boundingBox();
  if(bounds.width!==1488 || bounds.height>1200)throw Error(JSON.stringify(bounds));
  fs.mkdirSync(path.dirname(dest),{recursive:true});
  await page.locator("article").screenshot({path:dest});
  console.log("Exported mass plot",bounds);
}).catch(err=>{console.error(err);process.exitCode=1});

