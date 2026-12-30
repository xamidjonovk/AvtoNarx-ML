'use client';
import {useEffect, useRef, useState} from 'react';
import {ChartSpline, Download, Info} from 'lucide-react';
export const number=n=>Math.round(n).toLocaleString('en-US').replaceAll(',',' ');
export const money=n=>'$'+number(n);
const blue='#2563eb', dark='#172743', green='#059669';
const axis={automargin:true,showline:false,zeroline:false,fixedrange:true,gridcolor:'#e8edf5',griddash:'dot',tickfont:{size:12,color:'#62728b'},ticklabelstandoff:6};
function Plot({ready, traces, layout={},interactive=false}){
  const el=useRef();
  useEffect(()=>{
    if(!ready)return;
    const node=el.current, P=window.Plotly;
    P.react(node,traces,{
      autosize:true,showlegend:false,margin:{l:57,r:22,b:38,t:14},paper_bgcolor:'transparent',plot_bgcolor:'transparent',
      font:{family:'inherit',color:dark,size:13},hoverlabel:{bgcolor:'#102341',bordercolor:'#102341',font:{color:'white',size:13}},
      ...layout,xaxis:{...axis,showgrid:false,fixedrange:!interactive,...layout.xaxis},yaxis:{...axis,tickprefix:'$',tickformat:',.0f',nticks:5,fixedrange:!interactive,...layout.yaxis}
    },{displaylogo:false,displayModeBar:interactive?'hover':false,scrollZoom:false,responsive:true});
    const observer=new ResizeObserver(()=>{if(node.offsetWidth)P.Plots.resize(node)});
    observer.observe(node);
    return ()=>{observer.disconnect();P.purge(node)};
  },[ready,traces,layout,interactive]);
  return <div className="plot" ref={el}>{!ready&&'Grafik yuklanmoqda…'}</div>
}

export function Market({vehicle,data,ready}){
  const [byYear,setYear]=useState(true);
  const rows=(byYear?data.years:data.mileage).filter(r=>r.n>=5);
  const chosen=byYear?vehicle.year:Math.floor(vehicle.mileage_km/25000)*25000;
  const xs=rows.map(r=>r.x), ys=rows.map(r=>r.y);
  const selected=rows.find(r=>r.x===chosen);
  const format=x=>byYear?String(x):x===0?'0':x/1000+'k';
  const ticks=xs.filter((_,i)=>i%Math.ceil(xs.length/7)===0);
  const line={type:'scatter',x:xs,y:ys,mode:'lines+markers',
      line:{color:blue,width:3,shape:'spline',smoothing:.58},marker:{size:7,color:'white',line:{width:2,color:blue}},
      fill:'tozeroy',fillgradient:{type:'vertical',colorscale:[[0,'rgba(37,99,235,0.01)'],[1,'rgba(37,99,235,0.22)']]},
      text:rows.map(r=>(byYear?r.x+'-yil':number(r.x)+'–'+number(r.x+24999)+' km')+' · '+r.n+' ta e’lon'),
      hovertemplate:'%{text}<br>Median narx <b>$%{y:,.0f}</b><extra></extra>'};
  const span=Math.max(Math.max(...ys)-Math.min(...ys),Math.max(...ys)*.25);
  const low=Math.max(0,Math.min(...ys)-span*.16);
  const high=Math.max(...ys)+span*.25;
  const traces=[line];
  if(selected)traces.push({type:'scatter',mode:'markers',x:[chosen],y:[selected.y],marker:{size:13,color:blue,line:{width:2.5,color:'white'}},hoverinfo:'skip'});
  return <section className="panel market">
    <div className="row"><h2><ChartSpline/>Bozor narxlari</h2>
    <div className="switch">{['Yil bo‘yicha','Masofa bo‘yicha'].map((s,i)=><button aria-pressed={byYear===(i===0)} key={s} onClick={()=>setYear(!i)}>{s}</button>)}</div></div>
    {data.market&&<p><strong>{data.market.count} ta o‘xshash e’lonning vaznli medianasi · {money(data.market.median)}</strong>{data.market.year_window?' · yil farqi ko‘pi bilan 1 yil':''}</p>}
    <p>{vehicle.brand} {vehicle.model} · {number(data.n)} ta e’lon · {data.market ? 'Toshkent, OLX · '+data.market.as_of : 'Asosiy trening to‘plami'}</p>
    {rows.length?<Plot ready={ready} traces={traces} layout={{
      hovermode:'closest',hoverdistance:40,
      xaxis:{tickvals:ticks,ticktext:ticks.map(format),range:[Math.min(...xs)-(byYear?.3:7000),Math.max(...xs)+(byYear?.3:7000)]},
      yaxis:{range:[low,high]},shapes:selected?[{type:'line',x0:chosen,x1:chosen,y0:low,y1:selected.y,line:{width:1.5,color:'#88adff',dash:'dot'},layer:'below'}]:[],
    }}/>:<div className="empty">Grafik uchun bir guruhda kamida 5 ta e’lon kerak.</div>}
    <div className="legend"><i/>Median narx {selected&&<><b/>{byYear?chosen+'-yil':number(chosen)+'–'+number(chosen+24999)+' km'} · {money(selected.y)}</>}</div>
  </section>
}

export function Analysis({ready}){
  const [m,setMetrics]=useState(null), [problem,setProblem]=useState(false);
  useEffect(()=>{fetch('/api/metrics').then(r=>{if(!r.ok)throw Error();return r.json()}).then(setMetrics).catch(()=>setProblem(true))},[]);
  if(!m)return <div role="status">{problem?'Natijalar yuklanmadi. Sahifani yangilang.':'Natijalar yuklanmoqda…'}</div>;
  const t=m.test;
  return <div className="analytics">
    {m.fleet&&<section className="panel">
      <h2>Yangi modellar · Toshkent · {m.fleet.as_of}</h2>
      <p>OLX’dan yana {m.fleet.new} ta e’lon qo‘shildi. {m.fleet.updated.n} ta test e’lonida o‘rtacha mutlaq xato {money(m.fleet.baseline.mae)} dan {money(m.fleet.updated.mae)} ga, foiz xatosi {m.fleet.baseline.mape.toFixed(1)}% dan {m.fleet.updated.mape.toFixed(1)}% ga o‘zgardi.</p>
      <p>{m.fleet.matched_updated.n} ta e’longa tuzatish qo‘llandi. Qolgan holatlarda asosiy baho saqlandi.</p>
      <div className="scroll"><table><thead><tr><th>Marka va model</th><th>Test</th><th>Tuzatilgan</th><th>Avvalgi MAE</th><th>Yangi MAE</th></tr></thead>
      <tbody>{Object.entries(m.fleet.holdout).map(([key,row])=><tr key={key}><td>{key.replace('|',' ')}</td><td>{row.updated.n}</td><td>{row.active}</td><td>{money(row.baseline.mae)}</td><td>{money(row.updated.mae)}</td></tr>)}</tbody></table></div>
    </section>}
    {m.market&&<section className="panel">
      <h2>Chevrolet · dastlabki sinov · {m.market.as_of}</h2>
      <p>{m.market.total} ta e’lon bilan yangilandi. {m.market.updated.n} ta alohida test e’lonida o‘rtacha mutlaq xato {money(m.market.baseline.mae)} dan {money(m.market.updated.mae)} ga, o‘rtacha foiz xatosi {m.market.baseline.mape.toFixed(1)}% dan {m.market.updated.mape.toFixed(1)}% ga o‘zgardi.</p>
      <p>Mahalliy baho {m.market.matched_updated.n} ta test e’lonida qo‘llandi. Qolganlarida asosiy model saqlandi. Quyidagi grafiklar asosiy modelga tegishli.</p>
    </section>}
    <div className="cards">{[['O‘rtacha mutlaq xato',money(t.mae),'MAE'],['Median mutlaq xato',money(t.median),'MedAE'],['O‘rtacha kvadratik xato ildizi',money(t.rmse),'RMSE'],['Determinatsiya koeffitsiyenti',t.r2.toFixed(3),'R²']].map(([name,v,unit])=><div className="panel" key={name}><span>{unit} · Test</span><strong>{v}</strong><p>{name}</p></div>)}</div>
    <section className="panel"><div className="row"><h2>Model natijalari</h2><a href="/api/results" className="outline" download><Download size={16}/>Test CSV</a></div>
      <div className="scroll"><table><thead><tr>{['To‘plam','E’lonlar','MAE','RMSE','R²','MAPE','±20% ichida'].map(c=><th key={c}>{c}</th>)}</tr></thead>
      <tbody>{[['Trening · 70%',m.train],['Validatsiya · 10%',m.validation],['Test · 20%',t],['Avvalgi model · test',m.previous.test],['Median usuli · test',m.baseline]].map(([k,v])=><tr key={k}><td>{k}</td><td>{number(v.n)}</td><td>{money(v.mae)}</td><td>{money(v.rmse)}</td><td>{v.r2.toFixed(3)}</td><td>{v.mape.toFixed(1)}%</td><td>{v.within20.toFixed(1)}%</td></tr>)}</tbody></table></div>
      <p>XGBoost testdagi o‘rtacha mutlaq xatoni marka, model va yil bo‘yicha median narxga nisbatan {(100-100*t.mae/m.baseline.mae).toFixed(1)}% kamaytirdi. Narx oralig‘i test e’lonlarining {m.coverage.toFixed(1)} foizini qamrab oldi.</p>
    </section>
    <section className="panel">
      <h2>0,90 maqsadi va test natijasi</h2>
      <p>To‘liq testda R² {m.previous.test.r2.toFixed(3)} dan {t.r2.toFixed(3)} ga ko‘tarildi. Trening va test R² farqi {(m.previous.train.r2-m.previous.test.r2).toFixed(3)} dan {(m.train.r2-t.r2).toFixed(3)} ga tushdi. RMSE {money(m.previous.test.rmse-t.rmse)} ga kamaydi, MAE esa {money(t.mae-m.previous.test.mae)} ga oshdi.</p>
      <div className="scroll"><table><thead><tr><th>Testdagi guruh</th><th>E’lonlar</th><th>R²</th><th>MAE</th><th>RMSE</th></tr></thead>
      <tbody>{[['Marka va model yozilgan',m.named],['Marka yoki model “Other”',m.unnamed],['Barcha e’lonlar',t]].map(([label,v])=><tr key={label}><td>{label}</td><td>{number(v.n)}</td><td>{v.r2.toFixed(3)}</td><td>{money(v.mae)}</td><td>{money(v.rmse)}</td></tr>)}</tbody></table></div>
      <p>“Other” guruhiga jami kvadrat xatoning {m.unnamed_sse_pct.toFixed(1)} foizi to‘g‘ri keladi. Ikkala guruh ham umumiy testga kiritilgan.</p>
    </section>
    <div className="charts">
      <section className="panel"><h2>E’lon narxi va prognoz</h2><p>Har bir nuqta bitta test e’loni. Chiziq aniq moslikni bildiradi.</p>
        <Plot interactive ready={ready} traces={[{type:'scattergl',x:m.actual,y:m.predicted,mode:'markers',marker:{size:4,color:blue,opacity:.34},hovertemplate:'E’lon $%{x:,.0f}<br>Prognoz $%{y:,.0f}<extra></extra>'},
          {type:'scatter',x:[300,500000],y:[300,500000],mode:'lines',line:{color:'#ef8a32',dash:'dash'},hoverinfo:'skip'}]}
          layout={{xaxis:{type:'log',title:{text:'E’lon narxi · USD'},dtick:1},yaxis:{type:'log',title:{text:'Prognoz · USD'},dtick:1}}}/>
      </section>
      <section className="panel"><h2>Narx guruhlari bo‘yicha xato</h2><p>O‘rtacha mutlaq xato, AQSH dollarida. 1k = 1 000.</p>
        <Plot ready={ready} traces={[{type:'bar',x:Object.keys(m.segments),y:Object.values(m.segments).map(v=>v.mae),marker:{color:blue},customdata:Object.values(m.segments).map(v=>v.n),hovertemplate:'%{customdata} ta e’lon<br>MAE $%{y:,.0f}<extra></extra>'}]} layout={{xaxis:{type:'category'}}}/>
      </section>
      <section className="panel"><h2>O‘qitish jarayoni</h2><p>To‘qqizta XGBoost modelida daraxtlar ulushi oshganda RMSE qanday o‘zgaradi? Qiymatlar AQSH dollarida.</p>
        <Plot ready={ready} traces={Object.entries(m.curve).map(([k,y],i)=>({x:y.map((_,j)=>(j+1)*5),y,name:i?'Validatsiya':'Trening',mode:'lines',line:{color:i?green:blue},hovertemplate:'%{x} % · $%{y:,.0f}'}))}
          layout={{showlegend:true,legend:{orientation:'h',y:-.35},yaxis:{tickprefix:'$',tickformat:',.0f'},xaxis:{ticksuffix:'%',title:{text:'Daraxtlarning ishlatilgan ulushi'}}}}/>
      </section>
      <section className="panel"><h2>Nisbiy xatolar</h2><p>Musbat qiymat yuqori bahoni bildiradi. ±100% dan tashqarida {m.histogram.excluded} ta e’lon bor.</p>
        <Plot ready={ready} traces={[{type:'bar',x:m.histogram.x.map(x=>x+2.5),y:m.histogram.counts,marker:{color:blue},text:m.histogram.x.map(x=>x+'% … '+(x+5)+'%'),hovertemplate:'%{text} · %{y} ta e’lon<extra></extra>'}]} layout={{xaxis:{ticksuffix:'%'},yaxis:{tickprefix:''}}}/>
      </section>
    </div>
    <section className="panel"><h2><Info/>Baholash usuli</h2>
      <p>{number(m.audit.input)} ta e’londan {number(m.audit.profiles)} ta noyob xususiyatlar guruhi tuzildi. Bir xil tavsifdagi mashinalar bitta to‘plamga tushdi. Elektromobildan boshqa {m.audit.engine_unknown} ta e’londa dvigatel hajmi noma’lum deb belgilandi.</p>
      <p>Validatsiyaning {number(m.tune_size)} ta e’loni 5 xil vazndan eng kichik RMSE berganini tanlashga, qolgan {number(m.calibration_size)} tasi narx oralig‘ini hisoblashga ishlatildi. Test alohida saqlandi. Treningdagi xato pastroq, shu bois yangi e’lonlarda test natijalariga tayaning.</p>
    </section>
  </div>
}
