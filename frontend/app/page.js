import App from './ui';
export const dynamic = 'force-dynamic';
const example = {brand:'Chevrolet', model:'Malibu', year:2022, mileage_km:45000, engine_l:2, fuel_type:'Petrol', transmission:'Automatic', body_type:'Sedan', color:'White', condition:'Excellent', region:'Tashkent', owners:1};
export default async function Page(){
  const url=process.env.API_URL || 'http://127.0.0.1:8000';
  try {
    const [options, result] = await Promise.all([
      fetch(url+'/api/options',{cache:'no-store'}).then(r=>r.json()),
      fetch(url+'/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(example)}).then(r=>r.json())
    ]);
    if(!options.models || !result.price) throw Error();
    return <App options={options} original={example} initial={result}/>;
  } catch {
    return <main><h1>Baholash xizmatiga ulanib bo‘lmadi</h1><p>FastAPI xizmatini ishga tushiring va sahifani yangilang.</p><a href="/">Qayta urinish</a></main>
  }
}
