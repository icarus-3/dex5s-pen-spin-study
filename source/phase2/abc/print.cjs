// Print the editable self-contained HTML with system Chinese fonts.
const {localPage}=require("./browser.cjs");
const path=require("node:path"),fs=require("node:fs");
const source=process.argv[2],dest=process.argv[3];
localPage(source,{width:1040,height:1190},async page=>{
    await page.emulateMedia({media:'print'});
    await page.evaluate(()=>document.fonts.ready);
    const audit=await page.evaluate(()=>Array.from(document.querySelectorAll("section.sheet")).map(s=>{
        const rect=x=>x.getBoundingClientRect(), b=rect(s), t=s.querySelector(".paper"), f=s.querySelector("footer");
        const outer=Array.from(s.querySelectorAll("table, th, td, img, figure, svg, svg text, p, pre, code, a")).filter(e=>{
            const r=rect(e);
            return r.right > b.right-45 || r.left<b.left+45;
        }).map(e=>[e.tagName,e.textContent.trim().slice(0,25)]);
        const imgs=Array.from(s.querySelectorAll("img")).filter(e=>!e.complete||!e.naturalWidth);
        const bad = Array.from(s.querySelectorAll('svg')).flatMap(v=> {
          const area=rect(v);
          const list=Array.from(v.querySelectorAll('text')).filter(x=>{
            const a=rect(x);
            return a.top<area.top-2||a.bottom>area.bottom+2||a.right>area.right+2||a.left<area.left-2;
          });
          return list.map(x=>x.textContent);
        });
        return {page:s.id,gap:Math.round(b.bottom-34.02-rect(f).height-rect(t).bottom),outer,images:imgs.length,bad};
    }));
    console.log(JSON.stringify(audit));
    const ok=audit.every(a=>a.gap>=3&&!a.outer.length&&!a.images&&!a.bad.length);
    if(!ok && process.argv[4]!=="draft") throw Error("Page overflow or missing content");
    await page.pdf({path:dest,format:'A4',printBackground:true,displayHeaderFooter:false,
       tagged:true,outline:true,preferCSSPageSize:true,margin:{top:'0',bottom:'0',left:'0',right:'0'}});
    console.log("Printed",audit.length,"pages,",fs.statSync(dest).size,"bytes");
}).catch(e=>{console.error(e);process.exitCode=1});

