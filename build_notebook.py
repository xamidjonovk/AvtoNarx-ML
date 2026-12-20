import inspect, re
import nbformat as nb
from nbclient import NotebookClient
import backend.features as f
import train as t
book=nb.v4.new_notebook(metadata={"kernelspec":{"name":"python3","language":"python","display_name":"Python 3 (AvtoBaho)"}})
def md(s):book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):book.cells.append(nb.v4.new_code_cell(s.strip()))
def src(*functions):
    return '\n\n'.join(inspect.getsource(x) for x in functions).replace("Shuffle whole feature profiles. Fill rounding gaps with smaller groups.","Bir xil tavsiflarni ajratmaymiz. Qoldiqni kichik guruhlar bilan to‘ldiramiz.").replace("Weakly represented categories borrow strength from their parent.","Kichik guruhning medianasini kengroq guruh medianasiga yaqinlashtiramiz.")
md("""# AvtoBaho · O‘zbekistonda avtomobil narxini prognoz qilish

**2022-yilda ishlab chiqarilgan, 45 ming km yurgan Chevrolet Malibu Toshkentda qancha turishi mumkin?**

OLX e’lonlaridan foydalanib, 12 ta xususiyat asosida avtomobilning dollar hisobidagi e’lon narxini baholaymiz. Ma’lumotlarda oldi-sotdi yakunidagi summa yo‘q.

| Bosqich | Nima qilamiz? |
|---|---|
| 1. Tozalash | Bo‘sh kataklar, takrorlar, shubhali masofa va dvigatel qiymatlarini tekshiramiz. |
| 2. Ajratish | Bir xil tavsiflarni birga saqlab, 70% trening, 20% test va 10% validatsiya tuzamiz. |
| 3. Vizual tahlil | Plotly yordamida narxlar, markalar va ishlab chiqarilgan yillarni solishtiramiz. |
| 4. Model qurish | Belgilar tayyorlaymiz. XGBoost modellarini birlashtirib, besh xil vaznni solishtiramiz. |
| 5. Tekshirish | Testdagi xatolar va narx oralig‘ining qamrovini tekshiramiz. |
| 6. Amaliy misol | Yangi avtomobil uchun narx hisoblaymiz. |

**Ishga tushirish.** Faylni loyiha papkasida .venv Python yadrosi bilan oching. Kataklarni yuqoridan pastga bajaring. Hisoblash uchun olx_clean.csv yetarli. Oxirgi ixtiyoriy tekshiruv saqlangan veb modelidan ham foydalanadi.""")
code('''from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import xgboost as xgb
from IPython.display import display
from plotly.subplots import make_subplots

import sys
pio.renderers.default = "colab" if "google.colab" in sys.modules else "plotly_mimetype+notebook"
pio.templates.default = "plotly_white"
BLUE, GREEN, ORANGE = "#2563eb", "#0d9488", "#e67e22"
SEED, YEAR = 42, 2026
TARGET = "price_usd"
CAT = ["brand", "model", "fuel_type", "transmission", "body_type", "color", "condition", "region"]
NUM = ["year", "mileage_km", "engine_l", "owners"]
FEATURES = CAT + NUM

raw = pd.read_csv("olx_clean.csv", dtype={c: "string" for c in CAT})
print(f"{len(raw):,} ta e’lon, {len(raw.columns)} ta ustun")
display(raw.sample(5, random_state=SEED))''')
md("""## 1. Ma’lumotlarni tozalash

### Avval sifatni o‘lchaymiz

**brand** va **model** avtomobilni, **year** ishlab chiqarilgan yilni, **mileage_km** yurgan masofani, **engine_l** dvigatel hajmini, **owners** egalar sonini bildiradi. Qolgan belgilar yoqilg‘i, uzatma, kuzov, rang, holat va hudud haqida. **price_usd** biz bashorat qiladigan qiymat.

Model nomi raqamlardan iborat bo‘lishi mumkin. Masalan, 06 nomini son sifatida o‘qisak, boshidagi nol yo‘qoladi. Shu bois toifalarni matn sifatida o‘qiymiz.""")
code('''display(pd.DataFrame({
    "Turi": raw.dtypes.astype(str),
    "Bo‘sh kataklar": raw.isna().sum(),
    "Turli qiymatlar": raw.nunique()
}))
print("To‘liq takrorlar soni", raw.duplicated().sum())
print("Bir xil tavsifli qo‘shimcha e’lonlar", raw.duplicated(FEATURES).sum())
display(raw[NUM + [TARGET]].describe(percentiles=[.01, .25, .5, .75, .99]).T.round(2))
display(pd.crosstab(raw.fuel_type, raw.engine_l.eq(0)).rename(columns={True:"Hajm nol",False:"Hajm musbat"}))''')
md("""### Qaysi qiymatlarni o‘zgartiramiz?

- Ortiqcha bo‘shliqlar va turlicha yozilgan Unicode belgilarini me’yorlashtiramiz. Sonlarni tekshiramiz. Musbat narx, marka, model va mantiqan to‘g‘ri yil kerak.
- Elektromobil uchun 0 litr asosli. Qolgan 20 ta nol hajmni noma’lum (NaN) deb olamiz. XGBoost bo‘sh qiymatni daraxtning qaysi shoxiga yo‘naltirishni treningda o‘rganadi.
- Barcha ustunlari bir xil qatorlarning faqat bittasini qoldiramiz. Tavsifi teng, narxi turli e’lonlar mustaqil sotuvchilarga tegishli bo‘lishi mumkin.
- Narxi juda katta mashinalarni avtomatik o‘chirish qimmat segmentdagi bahoni buzishi mumkin. Barcha musbat narxlar saqlanadi. Masofasi shubhali yoki yoqilg‘i turi noodatiy e’lonlarni alohida sanaymiz.""")
code(src(f.clean)+'''
df, audit = clean(raw)
display(pd.Series({
    "Dastlabki qatorlar": audit["input"],
    "Yaroqsiz asosiy maydonlar": audit["invalid_rows"],
    "To‘liq takrorlar": audit["duplicates"],
    "Saqlangan elektromobil nollari": audit["electric_zero"],
    "Noma’lumga o‘tkazilgan hajm": audit["engine_unknown"],
    "10 yosh yoki katta, 1 000 km dan kam": audit["low_mileage"],
    "2000-yilgacha elektr yoki gibrid": audit["review_fuel"],
    "Qolgan e’lonlar": audit["retained"],
    "Noyob tavsiflar": audit["profiles"]
}, name="Soni").to_frame())
assert df[TARGET].gt(0).all() and not df.duplicated().any()
assert df.loc[df.fuel_type.eq("Electric"), "engine_l"].eq(0).all()''')
md("""**Nega 62 784 qatorning hammasi saqlandi?** To‘liq takror yoki yaroqsiz asosiy maydon topilmadi. Masalan, 15 yillik avtomobildagi 200 km aslida 200 ming km bo‘lishi mumkin. Buni tasdiqlaydigan hujjat yo‘q. Qiymatni mingga ko‘paytirmaymiz. Keyinroq bunday holatlar uchun qo‘shimcha belgi yaratamiz.

## 2. Trening, test va validatsiya

Faylda arzon mashinalar ko‘proq boshida joylashgan. Qatorlarni ketma-ket kesish bo‘limlarning narx tarkibini o‘zgartiradi. Shu sababli 12 ta xususiyatdan guruh identifikatori hosil qilib, guruhlarni tasodifiy aralashtiramiz. Narx identifikatorga kirmaydi.

Validatsiyaning yarmi model va daraxtlar sonini tanlashga, qolgan yarmi narx oralig‘ini hisoblashga xizmat qiladi. VIN raqami va e’lon sanasi yo‘q. Biroz o‘zgartirib qayta joylangan e’lonlarni to‘liq ajratish yoki keyingi davr narxlarini tekshirish imkoni cheklangan.""")
code(src(f.groups,f.split)+'''
train, test, validation = split(df)
tune, cal = split(validation, (.5, .5), seed=SEED+1)
parts = {"Trening":train, "Test":test, "Validatsiya":validation}
display(pd.DataFrame([
    {"To‘plam": name, "Qator": len(d), "Ulush (%)": round(100*len(d)/len(df), 2),
     "Noyob tavsif": len(set(groups(d)))} for name, d in parts.items()
]))
assert sum(map(len, parts.values())) == len(df)
assert sum(len(set(groups(d))) for d in parts.values()) == audit["profiles"]
assert set(groups(tune)).isdisjoint(groups(cal))
print("Model tanlash uchun", len(tune), "ta, oraliqni hisoblash uchun", len(cal), "ta e’lon.")''')
md("""## 3. Plotly bilan vizual tahlil

### Narx qanday taqsimlangan?

Endi tahlilni faqat treningda olib boramiz. Birinchi grafikda narxlar logarifmik shkalada guruhlangan. Bunday o‘qda teng masofa narxning bir xil nisbatda o‘zgarishini bildiradi. Ikkinchi grafik treningda qaysi markalar ko‘p ekanini ko‘rsatadi.""")
code('''p = train[TARGET]
freq = train.brand.value_counts().head(8).sort_values()
edges = np.geomspace(p.min(), p.max(), 48)
counts, _ = np.histogram(p, bins=edges)
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.22,
                    subplot_titles=["E’lonlar soni va narx", "Eng ko‘p uchraydigan 8 marka"])
fig.add_trace(go.Bar(x=np.log10(np.sqrt(edges[:-1]*edges[1:])), y=counts,
    customdata=np.sqrt(edges[:-1]*edges[1:]), marker_color=BLUE,
    hovertemplate="Narx ≈ %{customdata:,.0f} USD<br>%{y} ta e’lon<extra></extra>"), 1, 1)
fig.add_trace(go.Bar(x=freq.values, y=freq.index, orientation="h", marker_color=GREEN,
    hovertemplate="%{y} · %{x:,} ta e’lon<extra></extra>"), 1, 2)
fig.update_xaxes(tickvals=[3,4,5], ticktext=["1 000","10 000","100 000"], title="Narx (USD)",row=1,col=1)
fig.update_xaxes(title="E’lonlar soni", row=1, col=2)
fig.update_layout(showlegend=False, height=400, margin=dict(l=55,r=20,t=60,b=55))
fig.show()
print(f"Median narx {p.median():,.0f} USD, o‘rtacha narx {p.mean():,.0f} USD.")
print(f"Chevrolet ulushi {100 * freq['Chevrolet']/len(train):.1f}%.")''')
md("""Treningdagi o‘rtacha narx 14 062 dollar, mediana esa 8 600 dollar. Juda qimmat e’lonlar o‘rtachani yuqoriga tortgan. Narxni turli darajalarga ko‘tarib o‘qitish arzon va qimmat e’lonlarning ta’sirini muvozanatlashga yordam beradi. Xatoni keyin dollar va foizlarda ham o‘lchaymiz.

### Bir xil modelning yili narx bilan qanday bog‘liq?

Har bir nuqta bir yilning median e’lon narxini bildiradi. Tasodifiy tebranishlarni kamaytirish uchun kamida 20 ta misol bor yillarni chizamiz. Bu cheklov faqat grafik uchun.""")
code('''fig = go.Figure()
for name, color in zip(["Malibu", "Cobalt", "Lacetti / Gentra"], [BLUE, GREEN, ORANGE]):
    d = train[(train.brand=="Chevrolet") & (train.model==name)]
    s = d.groupby("year")[TARGET].agg(["size","median"]).query("size >= 20")
    fig.add_trace(go.Scatter(x=s.index, y=s["median"], customdata=s["size"], name=name,
                 mode="lines+markers", line=dict(color=color,width=3),
                 hovertemplate="%{x}-yil · %{customdata} ta<br>%{y:,.0f} USD<extra>%{fullData.name}</extra>"))
fig.update_layout(title="Chevrolet modellarining yillar bo‘yicha median narxi",
    xaxis_title="Ishlab chiqarilgan yil", yaxis_title="Median narx (USD)",
    height=410, legend_orientation="h", hovermode="x unified")
fig.show()''')
md("""Bir yilning o‘zida ham modellarning narxi farqlanadi. Yil bilan narx orasidagi bog‘lanishga komplektatsiya, masofa va avtomobil holati ham ta’sir qilishi mumkin.

## 4. Mashinaviy o‘rganish

### 4.1. Model nomini foydali belgiga aylantirish

Mingdan ortiq model nomiga oddiy tartib raqami berish ularning narx tartibini ifodalamaydi. Treningdan to‘rtta darajada logarifmik narx medianasi va e’lonlar sonini hisoblaymiz.

1. Marka
2. Marka va model
3. Marka, model va to‘rt yillik davr
4. Marka, model va aniq yil

Guruh kichik bo‘lsa, uning bahosini kengroq guruh qiymatiga yaqinlashtiramiz. Og‘irlik $n/(n+k)$ orqali beriladi. Masalan, aniq yil bo‘yicha bitta namuna va $k=4$ bo‘lsa, uning ulushi 20% bo‘ladi.

**Narxning belgilarga sizib chiqishidan himoya.** Trening guruhlarini besh bo‘lakka ajratamiz. Har bir bo‘lak uchun medianalar qolgan to‘rttasidan olinadi. Bu usul *out-of-fold encoding* deyiladi. Validatsiya, test va yangi mashinalar uchun faqat to‘liq treningdan hisoblangan jadval qo‘llanadi.""")
md("""Yana ikkita belgi yaratamiz. Har bir marka va har bir marka-model jufti uchun yaqin besh yil oldingi va keyingi ishlab chiqarish yillarini ham hisobga olamiz. Aynan bir yilga tegishli e’lon og‘irligi 1, bir yil farq qilsa 0,38, ikki yil farq qilsa 0,38² bo‘ladi. Bu yerda yil avtomobilning ishlab chiqarilgan yilidir. Faqat treningda mavjud bo‘lgan e’lonlardan foydalanamiz.""")
code(src(f.keys,f.reference_stats,f.nearby,f.fit_encoder,f.price_features,f.cross_fit))
md("""### 4.2. Qo‘shimcha belgilar

**km_per_year** taxminiy yillik masofani bildiradi. Yilning oyini bilmaganimiz uchun 2026-yilni tayanch qilib, hisobda eng kamida bir yil olamiz. **suspect_km** eski mashinada juda kichik masofa ko‘rsatilganini belgilaydi. Boshqa matnli ustunlarni XGBoost toifa sifatida qabul qiladi.""")
code(src(f.transform,f.matrix,f.matrices,f.invert,f.combine,f.component_predictions,f.predict)+'''
config = {"categories": {c: sorted(train[c].unique().tolist()) for c in CAT if c != "model"},
          "encoder": fit_encoder(train)}
sample_x = transform(tune.head(), config)
assert TARGET not in sample_x.columns
display(sample_x[["year","mileage_km","km_per_year","suspect_km","series_count","vintage_log"]].round(3))''')
md("""### 4.3. Ortiqcha moslashishni kamaytirish

Avvalgi XGBoost modelida daraxt chuqurligi 7, daraxtlar soni 504 edi. U treningda ancha yaxshi natija bergan. Bunday farq ba’zan tasodifiy shovqinni o‘rganish bilan bog‘liq. Yangi modelning chuqurligini 4–5 bilan chegaralaymiz. Har bir bosqichda qatorlarning 85 foizi va ustunlarning 90 foizi qatnashadi. L2 jarimasi juda katta tuzatishlarni cheklaydi.

**Narxni uch xil ko‘rinishda o‘rgatamiz.** Avval dollar qiymatini 10 000 ga bo‘lamiz. So‘ng uni 0,25, 0,60 yoki 0,75 darajaga ko‘taramiz. Kichik daraja qimmat avtomobillarning ta’sirini susaytiradi. Har bir variantni uch xil tasodifiy boshlang‘ich qiymatda o‘qitamiz. Natijalarni dollarga qaytarib, o‘rtachasini olamiz. Jami to‘qqizta XGBoost modeli bor.

| Variant | Chuqurlik | Daraxtlar | Yaqin yillar bo‘yicha qo‘shimcha belgilar |
|---|---:|---:|---|
| A · 0,25 | 5 | 240 | Yo‘q |
| B · 0,60 | 5 | 160 | Yo‘q |
| C · 0,75 | 4 | 150 | Ha |

Ushbu sozlamalar dastlab trening ichidagi uch bo‘lakli tajribalar va validatsiyadagi solishtirishlar asosida belgilangan. Daftar yakuniy variantlarni qayta o‘qitadi. Daraxtlar soni oldindan cheklangan.

**Prognozlarni birlashtirish.** A bahosi 12 ming dollargacha bo‘lsa A dan foydalanamiz. 12 mingdan 42 minggacha A ning ulushi asta kamayadi. 42 mingdan yuqorida faqat B va C aralashmasi qoladi. Bu chegaralar taxminiy narxga qo‘llanadi. Haqiqiy narx kerak bo‘lmaydi.

B va C ulushlarini besh xil nisbatda solishtiramiz. Bir xil validatsiyada dollardagi RMSE qancha past bo‘lsa, R² shuncha yuqori bo‘ladi.""")
code(src(t.scores))
code(src(t.train_models)+'''
model, result = train_models(train, tune, config)
trials = pd.DataFrame([{
    "C ulushi": r["weight"], "B ulushi": 1-r["weight"],
    "Trening R²": r["train"]["r2"], "Validatsiya R²": r["validation"]["r2"],
    "Validatsiya RMSE": r["validation"]["rmse"], "Validatsiya MAE": r["validation"]["mae"]
} for r in result["trials"]])
display(trials.sort_values("Validatsiya RMSE").round(4))
print("Tanlangan C ulushi", config["weight"])''')
md("""### 4.4. Model qanday o‘rganadi?

Har bir nuqtada barcha modellarning bir xil foizdagi dastlabki daraxtlarini ishlatamiz. Ikkala chiziq tushganda model umumiy qonuniyatlarni o‘rganmoqda. Faqat trening xatosi pasayishda davom etsa, ko‘proq daraxt yangi e’lonlarda yordam bermasligi mumkin.""")
code('''fig = go.Figure()
for key, label, color in [("train","Trening",BLUE),("validation","Validatsiya",GREEN)]:
    fig.add_trace(go.Scatter(x=list(range(5,101,5)), y=result["curve"][key],
                  mode="lines+markers", name=label, line=dict(color=color,width=2.5)))
fig.update_layout(title="Trening va validatsiya xatosi", height=400,
                  xaxis_title="Daraxtlarning ishlatilgan ulushi (%)", yaxis_title="RMSE (USD)",
                  legend_orientation="h", hovermode="x unified")
fig.show()''')
md("""### 4.5. Bitta baho atrofida narx oralig‘i

Validatsiyaning model tanlashga ishlatilmagan 3 139 ta yozuvi bilan ishlaymiz. Dastlab prognozlarni narx bo‘yicha olti guruhga ajratamiz. Har bir guruhda e’lon narxining bahoga nisbatini olib, uning logarifmi modulini hisoblaymiz. Tartiblangan xatolarning taxminan 80-foizlik chegarasini olamiz. Keyin bu qiymatni yana dollar shkalasiga o‘tkazamiz.

Bu usul o‘xshash ma’lumotlarda taxminan 80% qamrovni ko‘zlaydi. Har bir avtomobil yoki har bir marka uchun alohida 80% kafolat yo‘q.""")
code(src(t.calibrate,f.interval)+'''
config["calibration"] = calibrate(cal[TARGET].to_numpy(), predict(model,config,cal))
print("Model va narx oralig‘i sozlamalari belgilandi.")''')
md("""## 5. Testdagi yakuniy baho

Endi chetga saqlangan 20% test to‘plamini ochamiz. Oddiy taqqoslash usuli sifatida treningdagi bir xil marka, model va yilning median narxini olamiz. Aniq yil topilmasa marka va model medianasiga, ular ham topilmasa umumiy medianaga qaytamiz.

| Mezon | Mazmuni |
|---|---|
| MAE | Prognoz o‘rtacha necha dollarga adashadi? |
| MedAE | E’lonlarning yarmida mutlaq xato qancha dollardan oshmaydi? |
| RMSE | Xatolar kvadratining o‘rtachasidan olingan ildiz. Katta xatolar kuchli ta’sir qiladi. |
| R² | Narx tarqalishining qancha qismini model tushuntiradi? Buni to‘g‘ri javoblar foizi sifatida talqin qilib bo‘lmaydi. |
| MAPE | E’lon narxiga nisbatan o‘rtacha mutlaq xato foizi. Arzon mashinalardagi xatolarga sezgir. |""")
code('''y = test[TARGET].to_numpy()
pred = predict(model, config, test)
lo, hi = interval(pred, config["calibration"])
by_year = train.groupby(["brand","model","year"])[TARGET].median()
by_name = train.groupby(["brand","model"])[TARGET].median()
ref = test.join(by_year.rename("a"), on=["brand","model","year"])
ref = ref.join(by_name.rename("b"), on=["brand","model"])
baseline = ref.a.fillna(ref.b).fillna(train[TARGET].median()).to_numpy()
report = pd.DataFrame({
    "Trening (5 bo‘lakdagi belgilar)": result["train"],
    "Validatsiya": scores(validation[TARGET],predict(model,config,validation)),
    "Test": scores(y,pred),
    "Oddiy median usuli (test)": scores(y,baseline)
}).T
display(report.rename(columns={"n":"Soni", "median":"MedAE", "within20":"±20% ichida", "mdape":"Median foiz xatosi"}).round(3))
gain = 100*(1-report.loc["Test","mae"]/report.iloc[-1]["mae"])
print(f"Median usuliga nisbatan MAE {gain:.1f}% ga kamaydi.")
print(f"Narx oralig‘i testning {100*np.mean((lo<=y)&(y<=hi)):.1f}% qismini qamrab oldi.")''')
md("""### 5.1. Model qayerda ko‘proq adashadi?

Chap grafikdagi har bir nuqta bitta e’lon. Diagonal ustidagi nuqtalarda prognoz balandroq, pastidagilarda esa pastroq. O‘ng tomonda e’lon narxi bo‘yicha guruhlangan xatolar berilgan. Bu guruhlarga ajratish natijani tushuntirish uchun ishlatiladi.""")
code('''detail = test.copy()
detail["prognoz"] = pred
detail["xato"] = np.abs(pred-y)
detail["xato_foiz"] = 100*detail.xato/y
detail["guruh"] = pd.cut(y, bins=[0,5000,15000,30000,60000,np.inf], right=False,
                         labels=["< 5", "5–15", "15–30", "30–60", "≥ 60"])
segments = detail.groupby("guruh",observed=True).agg(
    soni=("xato","size"), MAE=("xato","mean"), MedAE=("xato","median"),
    MAPE=("xato_foiz","mean"))
display(segments.round(2))
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.16,
                    subplot_titles=["E’lon narxi va prognoz", "Guruhlar bo‘yicha MAE"])
fig.add_trace(go.Scattergl(x=y, y=pred, mode="markers", text=test.brand+" "+test.model,
    marker=dict(size=4,opacity=.33,color=BLUE),
    hovertemplate="%{text}<br>E’lon %{x:,.0f} USD<br>Prognoz %{y:,.0f} USD<extra></extra>"),1,1)
fig.add_trace(go.Scatter(x=[300,500000],y=[300,500000],mode="lines",
                         line=dict(dash="dash",color=ORANGE),hoverinfo="skip"),1,1)
fig.add_trace(go.Bar(x=segments.index.astype(str), y=segments.MAE, marker_color=BLUE,
                     hovertemplate="MAE %{y:,.0f} USD<extra></extra>"),1,2)
fig.update_xaxes(type="log",title="E’lon narxi (USD)",dtick=1,row=1,col=1)
fig.update_yaxes(type="log",title="Prognoz (USD)",dtick=1,row=1,col=1)
fig.update_xaxes(title="E’lon narxi (ming USD)",row=1,col=2)
fig.update_yaxes(title="MAE (USD)",row=1,col=2)
fig.update_layout(showlegend=False, height=440)
fig.show()''')
md("""### 5.2. 0,90 maqsadiga erishildimi?

Barcha e’lonlarni saqlagan holda natijani oldingi model bilan solishtiramiz. Alohida diagnostika uchun marka yoki model nomi **Other** bo‘lgan e’lonlarni ham tekshiramiz. Ushbu guruhdagi turli avtomobillarni bitta nom ostida ajratish qiyin.""")
code('''named = ((test.brand != "Other") & (test.model != "Other")).to_numpy(dtype=bool)
rows = {"Barcha test e’lonlari": scores(y,pred),
        "Marka va model yozilgan": scores(y[named],pred[named]),
        "Marka yoki model Other": scores(y[~named],pred[~named])}
display(pd.DataFrame(rows).T[["n","r2","mae","rmse"]].round(4))
share = 100*np.sum((y[~named]-pred[~named])**2)/np.sum((y-pred)**2)
print(f"Other guruhining kvadrat xatodagi ulushi {share:.1f}%")
old = {"Trening R²":0.95024757, "Test R²":0.85791530, "Test MAE":2158.90, "Test RMSE":8035.20}
new = {"Trening R²":result["train"]["r2"], "Test R²":rows["Barcha test e’lonlari"]["r2"],
       "Test MAE":scores(y,pred)["mae"], "Test RMSE":scores(y,pred)["rmse"]}
compare = pd.DataFrame({"Avvalgi":old,"Yangi":new}).T
compare["R² farqi"] = compare["Trening R²"] - compare["Test R²"]
display(compare.round(4))
print("To‘liq testda R² > 0,90" if new["Test R²"] > .90 else "To‘liq testda R² 0,90 dan oshmadi.")''')
md("""**Mahalliy ishga tushirish natijasi.** To‘liq testdagi R² 0,858 dan 0,863 ga chiqdi. Trening va test R² farqi 0,092 dan 0,082 ga tushdi. RMSE 8 035 dan 7 892 dollarga kamaydi. Biroq MAE 2 159 dan 2 200 dollarga oshdi. Katta xatolarga sezgir mezon yaxshilanganda ham odatiy xato ortishi mumkin.

**Cheklov.** Markasi va modeli aniq yozilgan 11 886 ta e’londa R² 0,931. Qolgan 671 ta e’lon kvadrat xatoning 59,5 foiziga sabab bo‘ldi. Umumiy 0,90 maqsadiga yetish uchun shu e’lonlarning asl marka va modeli, komplektatsiya hamda avariya tarixi kerak bo‘lishi mumkin. Bu test avvalgi versiyani ham baholash uchun ishlatilgan. Mustaqil tasdiqlash uchun yangi e’lonlar kerak. Paket versiyalari farq qilsa, Colab natijalari biroz o‘zgarishi mumkin.

## 6. Bir avtomobil narxini hisoblash

Quyidagi lug‘atdagi qiymatlarni o‘zgartirib, yangi taxmin olish mumkin. Kategoriyalarni CSVdagi yozilishida kiriting. Boshqa kataklarni qaytadan bajarish shart emas.""")
code('''car = pd.DataFrame([{
    "brand": "Chevrolet", "model": "Malibu", "year": 2022,
    "mileage_km": 45000, "engine_l": 2.0, "fuel_type": "Petrol",
    "transmission": "Automatic", "body_type": "Sedan", "color": "White",
    "condition": "Excellent", "owners": 1, "region": "Tashkent"
}])
price = predict(model, config, car)
lower, upper = interval(price,config["calibration"])
print(f"{car.brand[0]} {car.model[0]} · {car.year[0]}-yil · {car.mileage_km[0]:,} km")
print(f"Taxminiy e’lon narxi {price[0]:,.0f} USD")
print(f"Narx oralig‘i {lower[0]:,.0f} – {upper[0]:,.0f} USD")''')
md("""### Veb model bilan solishtirish

Loyihada saqlangan model mavjud bo‘lsa, uni alohida yuklab, barcha test prognozlarini solishtiramiz. Daftar veb ilova fayllariga o‘zgartirish kiritmaydi.""")
code(src(f.load_models)+'''
folder = Path("artifacts")
if (folder/"xgb_0_42.ubj").exists() and (folder/"config.json").exists():
    web_cfg = json.loads((folder/"config.json").read_text())
    saved = load_models(folder,web_cfg)
    web_pred = predict(saved, web_cfg, test)
    np.testing.assert_allclose(web_pred, pred, rtol=1e-5)
    print(f"Barcha {len(test):,} ta test prognozi veb model bilan mos keldi.")
else:
    print("Mustaqil hisoblash yakunlandi. Mahalliy veb fayllari bu muhitda talab qilinmaydi.")''')
name="AvtoBaho.ipynb"
nb.write(book,name)
NotebookClient(book,timeout=180,kernel_name="python3").execute()
nb.validate(book)
nb.write(book,name)
for c in book.cells:
    for out in c.get('outputs',[]):
        if out.output_type=="stream":print(out.text[:250])

