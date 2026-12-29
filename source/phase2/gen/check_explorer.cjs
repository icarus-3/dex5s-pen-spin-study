// Exercise the published, standalone document in a network-blocked browser.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {localPage}=require('../abc/browser.cjs')
const source=process.argv[2],out=process.argv[3]||path.dirname(source)
fs.mkdirSync(out,{recursive:true})
localPage(source,{width:1320,height:1100},async page=>{
 await page.waitForFunction(()=>document.querySelector('#plot svg'),null,{timeout:4000})
 for(const [w,h,theme] of [[1320,1100,'light'],[940,1060,'light'],[820,1240,'dark'],[390,870,'light'],[320,750,'dark']]){
  await page.setViewportSize({width:w,height:h})
  await page.emulateMedia({colorScheme:theme})
  await page.waitForTimeout(150)
  await page.locator('nav button[data-key=mass]').click()
  await page.locator('#resetClip:enabled').count().then(async m=>{if(m)await page.locator('#resetClip').click()})
  await page.locator('#matrixOption').selectOption('C')
  await page.evaluate(()=>scrollTo(0,0))
  if([1320,390,320].includes(w))await page.screenshot({path:path.join(out,'explorer-'+w+'.png'),fullPage:true})
  const audit=await page.evaluate(async()=>{
   const issues=[]
   const outer=(key)=>{
    const elements=[...document.querySelectorAll('main > *, #plot, #heatmap, .chart, #rates, aside, nav, .tools, #readout, .cell, #compare')];
    for(const n of elements){
     const r=n.getBoundingClientRect()
     if(r.left<-.1||r.right>innerWidth+1||n.scrollWidth>n.clientWidth+2&&n.clientWidth>0)issues.push([key,n.id||n.className,n.scrollWidth,n.clientWidth]);
    }
    const box=$('plot').getBoundingClientRect();
    const labels=[...document.querySelectorAll('svg text')];
    for(const [i,n] of labels.entries()){
     const r=n.getBoundingClientRect()
     if(r.left<box.left-1||r.right>box.right+1||r.top<box.top-2||r.bottom>box.bottom+3)issues.push([key,'label',n.textContent,Math.round(r.x),Math.round(r.right)])
     for(const q of labels.slice(i+1)){
      const b=q.getBoundingClientRect();
      if(Math.min(b.right,r.right)>Math.max(b.left,r.left)+1&&Math.min(b.bottom,r.bottom)>Math.max(b.top,r.top)+2)issues.push([key,'overlap',q.textContent,n.textContent])
     }
    }
   }
   let count=0;
   for (const key of Object.keys(meta)){
    for (const batch of Object.keys(meta[key].levels)){
     choose(key,batch);
     for(const at of new Set([0,selected,levels.length-1])){
      stepTo(at);outer(key+' '+at);count++
      if(!$('rates').innerText.includes(perc(datum(levels[at]).C.rate)))issues.push(['count',key,at])
     }
     document.querySelector('#heatmap .cell').click()
     if(clip!=='1'||selected!==0)issues.push(['select',key])
     $('resetClip').click()
     if(clip!=='all')issues.push(['reset',key])
    }
   }
   return {width:innerWidth,controls:count,issues:issues.slice(0,9),total:issues.length}
  })
  console.log(JSON.stringify(audit))
  if(audit.total&&process.argv[4]!=='draft')throw Error('layout audit failed')
 }
 await page.locator('nav button[data-key=mass]').click()
 await page.locator('#clip').selectOption('9')
 await page.locator('#matrixOption').selectOption('C-B')
 await page.locator('#step').press('ArrowRight')
 await page.locator('#diagnose').selectOption('B')
 await page.locator('#log').uncheck()
 await page.locator('#prev').click()
 const download=page.waitForEvent('download',{timeout:5000})
 await page.locator('#export').click()
 const file=await download
 assert.ok(file.suggestedFilename().startsWith('Dex5s-mass-'))
 const data=fs.readFileSync(await file.path(),'utf8')
 assert.ok(data.includes(',9,')&&data.includes('ground_certified'))
 console.log('CSV',file.suggestedFilename(),data.trim().split('\n').length,'rows')
 await page.locator('#openPairs').click()
 await page.waitForFunction(()=>document.getElementById('labChart').height>80)
 const seen=await page.locator('#labMode option').evaluateAll(els=>els.map(e=>e.value))
 if(process.argv[4]!=='draft')assert.deepEqual(seen,['main','fine','edge','pulse','sham','bg','torsion','strict'])
 assert.equal(await page.locator('#labClip').inputValue(),'9')
 await page.locator('#labClip').selectOption('1')
 for(const w of [1320,810,390,320]){
  const light=w>400
  await page.setViewportSize({width:w,height:1000})
  await page.emulateMedia({colorScheme:light?'light':'dark'})
  for(const key of seen){
   await page.locator('#labMode').selectOption(key)
   if(key==='strict')await page.locator('#labArm').selectOption('MB')
   await page.locator('#labRow').selectOption('0')
   await page.locator('#labChart').press('ArrowRight')
   assert.equal(await page.locator('#labRow').inputValue(),'1')
   await page.locator('#labChart').press('ArrowDown')
   const r=await page.evaluate(()=>{
    let area=$('labChart').getBoundingClientRect()
    return [area.width,area.height,$('pairLab').clientWidth,$('pairLab').scrollWidth,document.body.scrollWidth,document.documentElement.clientWidth,$('labCallout').children.length]
   })
   assert.ok(r[0]>200&&r[1]>(process.argv[4]==='draft'&&key==='strict'?60:80)&&r[2]+1>=r[3]&&r[4]<=r[5]+1,key+' '+r)
   assert.equal(r[6],key==='main'?3:key==='strict'?4:['pulse','sham','bg','torsion'].includes(key)?2:1)
   if([1320,390].includes(w)&&['main','edge','pulse','strict','torsion'].includes(key)){
    await page.locator('#pairLab').screenshot({path:path.join(out,'world-'+key+'-'+w+'.png')})
   }
  }
 }
 if(seen.includes('strict')){
   await page.locator('#labMode').selectOption('strict')
   await page.locator('#labClip').selectOption('4')
   for(const key of ['CM','MB','MA','CB','BA','CA']){
     await page.locator('#labArm').selectOption(key)
     const text=await page.locator('#labStatus').textContent()
     assert.ok(text.includes('仅 '+key[0]+' 成功')&&text.includes('仅 '+key[1]+' 成功'))
   }
   const dump=page.waitForEvent('download',{timeout:5000})
   await page.locator('#labDownload').click()
   const f=await dump
   const rows=fs.readFileSync(await f.path(),'utf8').trim().split('\n').slice(1)
   const levels=await page.locator('#labDose option').count()
   assert.equal(rows.length,levels*64*4)
   for(const g of 'ABCM')assert.equal(rows.filter(x=>x.split(',')[8]===g).length,levels*64)
   console.log('Strict replay controls and export OK',rows.length)
 }
 if(seen.includes('torsion')){
    await page.locator('#labMode').selectOption('torsion')
    await page.locator('#labClip').selectOption('4')
    await page.locator('#labDose').selectOption('4')
    const text=await page.locator('#labStatus').textContent()
    assert.ok(text.includes('仅改后成功 0')&&text.includes('仅原条件成功 50'),text)
    await page.locator('#labMode').selectOption('main')
    assert.equal(await page.locator('#labArm option').count(),3)
 }
 await page.evaluate(()=>choose('mass','confirm',150))
 await page.locator('#labMode').selectOption('main')
 await page.locator('#labSeed').selectOption('10131')
 await page.locator('#labClip').selectOption('1')
 await page.locator('#labRow').selectOption('0')
 const saved=page.waitForEvent('download',{timeout:5000})
 await page.locator('#labDownload').click()
 const record=await saved
 const body=fs.readFileSync(await record.path(),'utf8')
 const n=body.trim().split('\n').length-1
 assert.equal(n,18*64*3)
 assert.ok(body.includes(',10131,1,0,0,s10131_mass150,C,519,470,1,'))
 console.log('Worlds',seen,n,'CSV rows')
 await page.locator('#scoreLab summary').click()
 for(const w of [320,390,820,1320]){
   await page.setViewportSize({width:w,height:1020})
   await page.emulateMedia({colorScheme:w===320?'dark':'light'})
   for(const [name,expected] of [['tolOfficial','1,125'],['tolFine','69–70'],['tolLong','270–273'],['tolModerate','988']]){
     await page.locator('#'+name).click()
     assert.ok((await page.locator('[data-mass="150"] .tolCount .C').textContent()).includes(expected))
     const issues=await page.evaluate(()=>[...document.querySelectorAll('#scoreLab,#scoreLab .tolBand,#scoreLab .tolCount,#scoreLab .controls')].filter(x=>x.scrollWidth>x.clientWidth+1).map(x=>[x.className,x.clientWidth,x.scrollWidth]))
     assert.deepEqual(issues,[])
   }
   await page.locator('#tolFine').click()
   if([1320,390].includes(w))await page.locator('#scoreLab').screenshot({path:path.join(out,'score-'+w+'.png')})
 }
 await page.evaluate(()=>{
   let d=$('tolD'),a=$('tolA')
   for(let k of d.options)for(let j of a.options){
     d.value=k.value;a.value=j.value;d.onchange()
     if($('tolChart').children.length!==5)throw Error('missing tolerance grades')
   }
 })
 const sc=page.waitForEvent('download',{timeout:5000})
 await page.locator('#tolDownload').click()
 const scores=await sc
 const lines=fs.readFileSync(await scores.path(),'utf8').trim().split('\n')
 assert.equal(lines.length,1591)
 console.log('All precision cells OK',lines.length-1,'records')
}).catch(e=>{console.error(e);process.exitCode=1})

