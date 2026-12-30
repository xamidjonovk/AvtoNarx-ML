'use client';
import {useState, useEffect, useRef} from 'react';
import Script from 'next/script';
import {CarFront, ChartColumn, ChartSpline, History, CircleHelp, RotateCcw, Calculator, ChevronDown, X, Trash2, Info, Sparkles, LoaderCircle, Check, Gauge} from 'lucide-react';
import {Market, Analysis, number, money} from './visuals';

const terms={
  'Gas-Petrol':'Gaz / benzin', Petrol:'Benzin', Diesel:'Dizel', Hybrid:'Gibrid', Electric:'Elektr', Other:'Boshqa',
  Automatic:'Avtomat', Manual:'Mexanika', Sedan:'Sedan', Wagon:'Universal', SUV:'Yo‘ltanlamas', Pickup:'Pikap', Coupe:'Kupe', Hatchback:'Xetchbek', Convertible:'Kabriolet', Crossover:'Krossover', Minivan:'Miniven',
  New:'Yangi',Excellent:'A’lo',Good:'Yaxshi',Average:'O‘rtacha','Needs repair':'Ta’mir talab',
  Tashkent:'Toshkent',Samarkand:'Samarqand',Andijan:'Andijon',Fergana:'Farg‘ona',Khorezm:'Xorazm',Namangan:'Namangan',Navoi:'Navoiy',Karakalpakstan:'Qoraqalpog‘iston',Bukhara:'Buxoro',Kashkadarya:'Qashqadaryo',Surkhandarya:'Surxondaryo',Jizzakh:'Jizzax',Syrdarya:'Sirdaryo',
  White:'Oq',Black:'Qora',Gray:'Kulrang',Silver:'Kumush',Blue:'Ko‘k',Beige:'Bej',Yellow:'Sariq',Red:'Qizil', Green:'Yashil', Brown:'Jigarrang', Orange:'To‘q sariq', Cherry:'Olcha',Bronze:'Bronza',Gold:'Oltin',Pink:'Pushti',Purple:'Binafsha',Olive:'Zaytun',Turquoise:'Feruza',Chameleon:'Xameleon',Asphalt:'Asfalt',Matte:'Jilosiz','Light Blue':'Havorang',Safari:'Safari',Magnolia:'Magnoliya'
};
const swatches={Asphalt:'#494e58',Cherry:'#90012c',Chameleon:'#439790',Matte:'#73747b',Safari:'#d8c49a',Magnolia:'#f2e8dd', 'Light Blue':'lightblue'};
const numKeys=['year','owners','mileage_km','engine_l'];
const labels={brand:'Marka',model:'Model',year:'Ishlab chiqarilgan yil',mileage_km:'Yurgan masofa',engine_l:'Dvigatel hajmi',fuel_type:'Yoqilg‘i turi',transmission:'Uzatmalar qutisi',body_type:'Kuzov turi',color:'Rangi',condition:'Holati',owners:'Egalar soni',region:'Hudud'};
const tabs=[['Baholash',Calculator],['Model tahlili',ChartColumn],['Tarix',History]];
const storage='avtobaho.history.v2';

function VehicleForm({car,setCar,options,busy,onSubmit,reset,dirty,error}){
  const lists={...options.categories,model:options.models[car.brand],year:Array.from({length:options.year-1959},(_,i)=>options.year-i),owners:[1,2,3,4]};
  const suggestion=options.configurations?.[car.brand+'|'+car.model]?.[car.year];
  const canSuggest=suggestion&&Object.entries(suggestion).some(([k,v])=>car[k]!==v);
  function change(key,value){
    let next={...car,[key]:numKeys.includes(key)&&value!==''?Number(value):value};
    if(key==='brand') next.model=car.allow_unseen?'':options.models[value][0];
    if(key==='fuel_type'){
      if(value==='Electric') next.engine_l=0;
      else if(car.fuel_type==='Electric') next.engine_l='';
    }
    setCar(next);
  }
  return <form className="panel editor" onSubmit={onSubmit}>
    <div className="row top"><h2><CarFront/>Avtomobil ma’lumotlari</h2>
      <button type="button" className="reset" onClick={reset} disabled={busy}><RotateCcw size={15}/>Tiklash</button></div>
    <label className="manual"><input type="checkbox" checked={!!car.allow_unseen} disabled={busy}
      onChange={e=>setCar({...car,allow_unseen:e.target.checked,
        brand:options.models[car.brand]?car.brand:'Chevrolet',
        model:e.target.checked?'':(options.models[car.brand]||options.models.Chevrolet)[0]})}/>Marka va modelni qo‘lda kiritish</label>
    {canSuggest&&<button type="button" className="outline" disabled={busy}
      onClick={()=>setCar({...car,...suggestion})}>
      {terms[suggestion.fuel_type]}{suggestion.engine_l>0?' '+suggestion.engine_l+' L':''} · {terms[suggestion.transmission]} · {terms[suggestion.body_type]} tanlash
    </button>}
    <fieldset disabled={busy}>
    {Object.entries(labels).map(([key,label])=>{
      const km=key==='mileage_km', engine=key==='engine_l';
      return <label key={key}>{label}
        <span className="control">
        {car.allow_unseen && (key==='brand'||key==='model') ? <>
          <input aria-label={label} type="text" required maxLength={key==='brand'?80:100} autoComplete="off"
            placeholder={key==='brand'?'Markani yozing':'Modelni yozing'} list={'list-'+key} value={car[key]} onChange={e=>change(key,e.target.value)}/>
          <datalist id={'list-'+key}>{(Array.isArray(lists[key])?lists[key]:[]).map(v=><option key={v} value={v}/>)}</datalist>
        </> : km||engine ? <>
          <input required type="number" min={km||car.fuel_type==='Electric'?0:0.1} step={km?1:0.1} max={km?1000000:8} disabled={engine&&car.fuel_type==='Electric'}
            value={car[key]} onChange={e=>change(key,e.target.value)} placeholder={km?'0':'1.5'} aria-label={label}/>
          <span className="suffix">{km?'km':'L'}</span>
        </> : <>
          {key==='color'&& <i className="swatch" style={{background:swatches[car.color]||car.color}}/>}
          <select aria-label={label} value={car[key]} onChange={e=>change(key,e.target.value)}>
            {lists[key].map(v=><option key={v} value={v}>{key==='owners'?v+' ta':key==='model'||key==='brand'?v:terms[v]||v}</option>)}
          </select><ChevronDown size={16}/>
        </>}
        </span>
      </label>
    })}
    </fieldset>
    {error&&<p role="alert" className="warning">{error}</p>}
    <button className="primary" disabled={busy} type="submit">{busy?<LoaderCircle className="spin"/>:<Calculator/>}{busy?'Hisoblanmoqda…':'Narxni hisoblash'}</button>
    {dirty&&<small className="changed">Yangi ma’lumotlarni qo‘llash uchun narxni hisoblang.</small>}
  </form>
}

function Valuation({data,vehicle,help}){
  return <section className="estimate" aria-live="polite">
    <div className="caption"><Sparkles size={18}/>Taxminiy narx</div>
    <div className="price">{money(data.price)}</div>
    {data.known===false?<div className="range">Dastlabki baho<br/>Model uchun misol yo‘q</div>:<><button className="hint" onClick={help}>Narx oralig‘i <Info size={14}/></button>
    <div className="range">{money(data.low)} – {money(data.high)}</div></>}
    <div className="carname">{data.brand||vehicle.brand} {data.model||vehicle.model} <span>·</span> {vehicle.year}</div>
  </section>
}

function Help({reference,coverage}){
  return <dialog ref={reference} onClick={e=>{if(e.target===reference.current)reference.current.close()}}>
    <article><div className="row"><h2>AvtoBaho qanday ishlaydi?</h2><button aria-label="Yopish" onClick={()=>reference.current.close()}><X/></button></div>
    <h3>Narxni hisoblash</h3><p>Marka, model va boshqa xususiyatlarni tanlang. Yurgan masofani kilometrda kiriting. “Narxni hisoblash” har safar tayyor XGBoost modelidan yangi prognoz oladi. Ro‘yxatda yo‘q modelni qo‘lda kiriting. Bunday baho faqat taxminiy bo‘ladi, nomdagi farqlarni model bilmaydi.</p>
    <h3>Narx oralig‘i</h3><p>Prognoz AQSH dollaridagi e’lon narxini baholaydi. Asosiy modelda validatsiya xatolaridan hisoblangan oraliq test e’lonlarining {coverage.toFixed(1)} foizini qamrab oldi. Toshkentdagi yangi e’lonlarga moslangan baho uchun oraliq alohida hisoblanadi. U besh bo‘lakli tekshiruvdagi mutlaq logarifmik xatolarning 80-foizlik chegarasiga asoslanadi. Haqiqiy savdo narxi farq qilishi mumkin.</p>
    <h3>Bozor grafigi</h3><p>Grafikda ko‘rsatilgan manba bo‘yicha guruh medianalari beriladi. Toshkentda yetarli ma’lumot bo‘lsa, marka, model, uzatma, kuzov, yoqilg‘i va motor hajmiga mos e’lonlar tanlanadi. Ayrim modellar uchun qo‘shni ishlab chiqarish yillari ham kamroq vazn bilan hisobga olinadi. Tavsiya tugmasi tanlangan yil uchun ko‘p uchraydigan xususiyatlarni qo‘llaydi. Yurgan masofasi, holati, rangi va egalar soni yaqinroq mashinalarga ko‘proq vazn beriladi. Grafikda kamida 5 ta e’lonli guruhlar berilgan. Masofa 25 000 km oralig‘ida guruhlanadi.</p>
    <h3>Saqlash</h3><p>Oxirgi 30 ta hisob-kitob faqat shu brauzerda saqlanadi. “Tarix” bo‘limida ularni ochish va o‘chirish mumkin. Muqova rasmi bezak uchun.</p>
    </article>
  </dialog>
}

export default function App({options,original,initial}){
  const [tab,setTab]=useState(0), [car,setCar]=useState(original), [vehicle,setVehicle]=useState(original);
  const [data,setData]=useState(initial), [busy,setBusy]=useState(false), [error,setError]=useState('');
  const [ready,setReady]=useState(false), [history,setHistory]=useState([]), [status,setStatus]=useState('');
  const help=useRef(), output=useRef();
  useEffect(()=>{try{const rows=JSON.parse(localStorage.getItem(storage)||'[]'); if(Array.isArray(rows))setHistory(rows)}catch{}},[]);
  function save(rows){
    setHistory(rows);
    try{localStorage.setItem(storage,JSON.stringify(rows))}catch{setStatus('Tarix faqat sahifa ochiq paytda saqlanadi.')}
  }
  function reset(){setCar(original);setVehicle(original);setData(initial);setError('');setStatus('')}
  async function compute(e){
    e.preventDefault();setBusy(true);setError('');setStatus('');
    try{
      const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(car)});
      const result=await response.json();
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Kiritilgan qiymatlarni tekshiring.');
      setData(result);setVehicle(car); setStatus('Narx hisoblandi');
      save([{time:Date.now(),car,result},...history].slice(0,30));
      if(window.innerWidth<900)output.current.scrollIntoView({behavior:'smooth',block:'start'});
    }catch(err){setError(err.message.includes(' ' )&&err.message.endsWith('.')?err.message:'Hisoblashda xatolik. Xizmatga ulanishni tekshiring.')}
    finally{setBusy(false)}
  }
  useEffect(()=>{if(status){const id=setTimeout(()=>setStatus(''),3200);return ()=>clearTimeout(id)}},[status,history]);
  return <>
    <Script src="/plotly.js" onReady={()=>setReady(true)} strategy="afterInteractive"/>
    <header><div className="navwrap">
      <button className="logo" onClick={()=>setTab(0)}><span><Gauge size={26} strokeWidth={2.35}/></span>Avto<b>Baho</b></button>
      <nav>{tabs.map(([title,Icon],i)=><button key={i} className={tab===i?'active':''} aria-current={tab===i?'page':undefined} onClick={()=>setTab(i)}><Icon size={18}/>{title}</button>)}</nav>
      <button className="help" onClick={()=>help.current.showModal()}><CircleHelp size={19}/>Yordam</button>
    </div></header>
    <main>
      <div className="intro row"><div>
       <h1>{['Avtomobil narxini baholash','Model tahlili','Baholash tarixi'][tab]}</h1>
       <p>{['Avtomobil ma’lumotlarini kiriting va taxminiy bozor narxini bilib oling.','XGBoost prognozlarini OLX e’lonlaridagi narxlar bilan solishtiring.','Shu brauzerda saqlangan oxirgi 30 ta hisob-kitob.'][tab]}</p>
      </div>{tab===0&&<span className="badge"><i/>{data.market ? data.method : 'XGBoost modeli faol'}</span>}</div>
      {tab===0?<div className="workspace">
        <VehicleForm {...{car,setCar,options,busy,onSubmit:compute,reset,error}} dirty={Object.keys(car).some(k=>car[k]!==vehicle[k])}/>
        <div className="results" ref={output}>
          <Valuation {...{data,vehicle}} help={()=>help.current.showModal()}/>
          {data.notes.length>0&&<div className="warning" role="status">{data.notes.map(n=><div key={n}>{n}</div>)}</div>}
          {data.known===false?<section className="panel"><h2><Info/>Taqqoslash uchun e’lon topilmadi</h2><p className="unknown">{vehicle.brand} {vehicle.model} uchun bozor grafigi va narx oralig‘i mavjud emas. Nomini tekshiring yoki ro‘yxatdan model tanlang.</p></section>:<Market {...{data,vehicle,ready}}/>}
        </div>
      </div>:tab===1?<Analysis ready={ready}/>:<section className="panel history">
        {history.length===0?<div className="empty"><History size={40}/><h2>Hali baholashlar yo‘q</h2><button className="primary" onClick={()=>setTab(0)}>Avtomobilni baholash</button></div>:
        history.map(({time,car:old,result},i)=><div className="record" key={time}>
          <div><strong>{old.brand} {old.model} · {old.year}</strong><p>{number(old.mileage_km)} km · {terms[old.region]} · {new Date(time).toLocaleString('en-GB')}</p></div>
          <strong>{money(result.price)}</strong>
          <button className="outline" onClick={()=>{setCar(old);setVehicle(old);setData(result);setTab(0);setError('');window.scrollTo(0,0)}}>Ochish</button>
          <button aria-label="Tarixdan o‘chirish" onClick={()=>save(history.filter((_,j)=>j!==i))}><Trash2 size={18}/></button>
        </div>)}
      </section>}
      <footer>AvtoBaho <span>·</span> OLX e’lonlari asosidagi baho yakuniy savdo narxidan farq qilishi mumkin.</footer>
    </main>
    <Help reference={help} coverage={options.coverage}/>
    {status&&<div className="toast" role="status"><Check size={16}/>{status}</div>}
  </>
}
