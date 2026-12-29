function showScoreLab(){
 const {grid,duration}=model.tolerance;
 const mm=$('tolD'),deg=$('tolA'),st=$('tolN');
 for(let i=0;i<10;i++){
  mm.append(option(55-5*i,(55-5*i)+' mm'));
  deg.append(option(65-5*i,(65-5*i)+'°'))
 }
 for(let n of [1,2,3,5,10,15,25])st.append(option(n,n+' 步'));
 const group=[5,35,150,225,350];
 const list={tolOfficial:[55,65,1],tolModerate:[40,45,1],tolFine:[25,30,1],tolLong:[25,30,5]};
 const format=(v)=>v[1]===v[2]?v[1].toLocaleString('en-US'):v[1]+'–'+v[2];
 function load(){
  const x=+mm.value,y=+deg.value,allowed=x===25&&y===30;
  if(!allowed)st.value=1;
  st.disabled=!allowed;
  const n=+st.value;
  const item=(m,a)=>n===1?grid[[x,y,m,a].join('_')]:duration[[n,m,a].join('_')];
  for(const [k,a] of Object.entries(list))$(k).setAttribute('aria-pressed',String(a[0]===x&&a[1]===y&&a[2]===n));
  $('tolChart').replaceChildren();
  for(const m of group){
    const line=elem('div','');line.className='tolBand';
    const bar=elem('div','');bar.className='tolTrack';
    const tags=elem('div','');tags.className='tolCount';
    for(const g of ['C','B']){
      const v=item(m,g);
      const b=elem('div','');b.className=g;
      const p=elem('i',''),q=elem('em','');p.style.width=v[0]/12.8+'%';q.style.width=v[1]/12.8+'%';
      b.append(p,q);
      const count=elem('span',g+'　'+format(v));count.className=g;
      const legend=g+' 按原规则通过 '+v[0]+' 次，按本页选择通过 '+format(v)+' 次，至少 '+perc(v[1]/1280);
      b.title=legend;count.title=legend;count.setAttribute('aria-label',legend);
      tags.append(count);bar.append(b)
    }
    line.append(elem('strong',m+' g'),bar,tags);line.dataset.mass=String(m);$('tolChart').append(line)
  }
  let a=item(35,'C'),z=item(150,'C');
  const pc=v=>perc(v[1]/1280)+(v[1]===v[2]?'':' 至 '+perc(v[2]/1280));
  $('tolSummary').textContent='按当前门槛，C 在 35 g 完成 '+pc(a)+'，在 150 g 完成 '+pc(z)+'。'
 }
 function apply(id){let [d,a,n]=list[id];mm.value=d;deg.value=a;st.value=n;load()}
 Object.keys(list).forEach(id=>$(id).onclick=()=>apply(id));
 mm.onchange=deg.onchange=st.onchange=()=>load();
 $('tolDownload').onclick=()=>{
   let csv=['center_limit_mm,angle_limit_deg,consecutive_ticks,mass_g,arm,total,official,min_pass,max_pass'];
   for(const [id,data] of [[0,grid],[1,duration]])for(const [key,v] of Object.entries(data)){
     const a=key.split('_');
     let p=id?[25,30,a[0],a[1],a[2]]:[a[0],a[1],1,a[2],a[3]];
     if(id&&a[0]==='1')continue;
     csv.push([...p,1280,...v].join(','))
   }
   const u=URL.createObjectURL(new Blob(['\ufeff'+csv.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8;'}));
   const a=elem('a','');a.download='Dex5s-precision.csv';a.href=u;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),3000)
 };
 apply('tolFine')
}
