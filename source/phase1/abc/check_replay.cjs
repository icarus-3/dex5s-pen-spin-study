const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),{chromium}=require(fs.existsSync(path.resolve(__dirname,'../playwright-core/package.json'))?'../playwright-core':'playwright-core');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",headless:true,chromiumSandbox:true,args:["--disable-background-networking","--use-angle=swiftshader","--disable-gpu-compositing"]});
 try{
 const p=await browser.newPage({viewport:{width:1410,height:1050},locale:'zh-CN'});
 let errors=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{console.log(m.type(),m.text().slice(0,130));if(m.type()==='error')errors.push(m.text())});
 await p.route("**/*",route=>route.abort());
 const src=fs.readFileSync(path.resolve(process.argv[2]||'replay.html'),'utf8');
 await p.setContent(process.argv[3]==="cpu"?src.replace("if(!gl||location.hash","if(true||!gl||location.hash"):src,{waitUntil:'load'});
 await p.waitForFunction(()=>window.document.querySelector('#alert').textContent||!document.querySelector('#play').disabled);
 console.log('alert',await p.locator('#alert').innerText(),errors);
 assert.equal(await p.locator('#alert').innerText(),'');
 const root=path.join(process.argv[4]||'checks',process.argv[3]==='cpu'?'cpu':'screens');
 fs.mkdirSync(root,{recursive:true});
 const shot=async name=>p.screenshot({path:path.join(root,name+'.png'),fullPage:true});
 console.log('software?',await p.evaluate(()=>software));await shot('open');
 const valid=await p.evaluate(()=>D.stats && D.cases.length===20 && D.joints.length===22);
 assert.equal(valid,true);
 await p.locator('#scope').selectOption('all'); 
 assert.ok((await p.locator('#aggTitle').innerText()).includes('全部十个动作'));
 for(const m of ['tilt','rms','delta','0','5','11','21']){
   await p.locator('#metric').selectOption(m);
   assert.ok(await p.evaluate(()=>!document.getElementById('traceChart').innerHTML.includes('NaN')));
 }
 await p.locator('#metric').selectOption('rms');
 await p.locator('#traceChart').click({position:{x:200,y:79}});
 assert.ok(Number(await p.locator('#time').inputValue())>49);
 await shot('rms');
 await p.evaluate(()=>show(49));
 await p.locator('#scope').selectOption('current');
 await p.locator('#metric').selectOption('pos');
 await p.locator('#next').click();
 assert.equal(Number(await p.locator('#time').inputValue()),50);
 await p.locator('#play').click();
 await p.waitForTimeout(260);
 await p.locator('#play').click();
 assert.ok(Number(await p.locator('#time').inputValue())>50);
 await p.locator('#stops button').nth(1).click();
 console.log('labels',await p.locator('.tag').allTextContents());
 await shot('stop');
 await p.locator('#poseSelect').selectOption('top'); await p.locator('#target').uncheck();
 await shot('top');
 await p.locator('#reset').click();
 for(const item of await p.evaluate(()=>D.cases.map(x=>({d:x.d,c:x.c})))){
   await p.locator('#dist').selectOption(String(item.d));
   await p.locator('#clip').selectOption(item.c);
   await p.waitForFunction(x=>active&&active.c===x.c&&active.d===x.d&&!document.querySelector('#play').disabled,item);
   const report=await p.evaluate(()=>{show(active.frames-1);return [active.c,active.d,groups.map(g=>panes[g].status.textContent),software?0:gl.getError()]});
   assert.ok((await p.locator('#aggTitle').innerText()).includes(item.c));
   assert.equal(await p.locator('#aggRows tr').count(),3); assert.equal(report[3],0);console.log(report[0],report[1],report[2].join(" / "));
 }
 await p.setViewportSize({width:390,height:957});
 await p.locator('#armSwitch button').nth(2).click();
 await p.locator('#metric').selectOption('delta');
 await shot('phone');
 for(const width of [320,380,735,736,768,980,1024,1280,1540]){
    await p.setViewportSize({width,height:970});
    const overflow=await p.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);assert.ok(overflow<=1,width+' overflow '+overflow);
 }
 assert.deepEqual(errors,[]);
 console.log('PASS');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
