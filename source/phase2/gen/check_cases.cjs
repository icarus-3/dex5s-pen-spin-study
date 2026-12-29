const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict")
const {localPage}=require("../abc/browser.cjs")
const file=process.argv[2],out=process.argv[3]||path.dirname(file);
const snapshot=process.argv[4]==="images"
fs.mkdirSync(out,{recursive:true})
localPage(file,{width:1420,height:1160},async page=>{
 let ready=async ()=>{await page.waitForFunction(()=>Boolean(document.getElementById('alert').textContent)||(!document.getElementById('play').disabled&&document.querySelector('svg polyline')),null,{timeout:10000})
 const error=await page.locator('#alert').textContent()
 if(error)throw Error(error)}
 await ready();
 const count=await page.locator("#clip option").count()
 assert.equal(count,22)
 const tests=[]
 for(let i=0;i<count;i++){
  await page.selectOption('#clip',String(i));await ready();
  await page.waitForFunction(i=>active===D.cases[i],i)
  const u=await page.evaluate(()=>{
   const p=active;
   const stats=groups.map(g=>[p.arms[g].title,p.arms[g].reason,p.arms[g].stop])
   const err=[]
   if($('clip').selectedOptions[0].textContent.endsWith(p.c+' · '+p.c))err.push('repeated clip')
   const scope=$('scope').value==='all'?1:0
   if(p.pairs[scope].degenerate!==$('aggCi').textContent.includes('退化'))err.push('degenerate interval')
   if(p.fork!=null){
    if(!p.arms.A.guide.every((q,i)=>i>=(p.fork+1)*7||q===p.arms.C.guide[i]))err.push("prefix-geometry")
    if(p.arms.C.own_ref&&!p.arms.A.guide.some((q,i)=>Math.abs(q-p.arms.C.guide[i])>.0002))err.push("variant-reference")
   }
   for(const m of ["pos","tilt","gap","contacts","age","rms","delta","0","21"]){
    metric.value=m;drawTrace()
    if(chart.innerHTML.includes("NaN"))err.push(m)
   }
   metric.value=p.preferred;drawTrace()
   for (const g of groups) {
    const a=p.arms[g]
    show(a.stop)
    if(a.reason!==panes[g].status.textContent)err.push('bad label '+g)
   }
   show(p.focus)
   return {name:p.title,clip:p.c,frames:p.frames,stats,err}
  })
  assert.equal(u.err.length,0)
  tests.push(u)
  if(snapshot&&(i<4||u.name==='转向和停留'||u.name==='沿轴移动 · 005'||u.name==='轻笔的反例')){
    await page.waitForTimeout(180)
    await page.screenshot({path:path.join(out,'case'+i+'.png'),fullPage:true})
    await page.locator('#views').screenshot({path:path.join(out,'views'+i+'.png')})
  }
  await page.selectOption('#scope','all')
  await page.locator('#approach').click()
  await page.locator('#play').click()
  await page.waitForTimeout(220)
  await page.evaluate(()=>pause())
  assert.ok(await page.evaluate(()=>frame>Math.max(0,active.focus-50)))
  await page.selectOption('#scope','current')
 }
 for(const width of [1180,890,660,390,320]){
   await page.setViewportSize({width,height:990})
   await page.selectOption('#clip','0');await ready();await page.waitForTimeout(190)
   if(width===390&&snapshot)await page.screenshot({path:path.join(out,'case-sm.png'),fullPage:true})
   let w=await page.evaluate(()=>document.documentElement.scrollWidth)
   if(w>width+1)throw Error('Layout '+width+' '+w)
   if(width<=390){
      for(const g of ['A','B','C']){
        const b=page.locator('[data-pick="'+g+'"]')
        if(await b.isVisible())await b.click()
      }
   }
 }
 fs.writeFileSync(path.join(out,'case_checks.json'),JSON.stringify(tests,null,2))
 console.log('ALL',count,'cases checked')
}).catch(e=>{console.error(e);process.exitCode=1})

