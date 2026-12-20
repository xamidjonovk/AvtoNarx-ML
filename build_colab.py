"""Build the Uzbek guided notebook. All data and Python functions travel with it."""

import base64
import gzip
import hashlib
import inspect
from pathlib import Path

import nbformat as nb
from backend import features as f
import train as t

book = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "colab": {"provenance": []},
    }
)


def add(cell):
    cell.metadata["id"] = cell.id
    book.cells.append(cell)


def md(text):
    add(nb.v4.new_markdown_cell(text.strip()))


def code(text, title=None):
    meta = {}
    if title:
        text = "#@title " + title + "\n" + text.strip()
        meta = {"cellView": "form", "jupyter": {"source_hidden": True}}
    add(nb.v4.new_code_cell(text.strip(), metadata=meta))


def source(*functions):
    raw = "\n\n".join(inspect.getsource(fn) for fn in functions)
    return (
        raw.replace(
            "Shuffle whole feature profiles. Fill rounding gaps with smaller groups.",
            "Bir xil tavsiflarni ajratmaymiz. Qoldiqni kichik guruhlar bilan to‘ldiramiz.",
        )
        .replace(
            "Weakly represented categories borrow strength from their parent.",
            "Misollar kam bo‘lsa, kengroq guruhning narxiga ko‘proq tayanamiz.",
        )
        .replace(
            "Depth and round limits were checked on three grouped folds within training.",
            "Daraxt chuqurligi va soni treningdagi tajribalar asosida cheklangan.",
        )
    )


md("""# AvtoBaho · Mashina qancha turadi?

**2022-yilgi Chevrolet Malibu 45 000 km yurgan. Toshkentda unga qanday narx qo‘yish mumkin?**

Buni aniqlash uchun OLX e’lonlarini tozalaymiz, o‘xshash mashinalarni solishtiramiz va XGBoost bilan narxni hisoblaymiz. Biz sotuvchi so‘ragan narxni baholaymiz. Mashina oxirida necha pulga sotilganini bilmaymiz.

**Boshlash uchun** yuqoridagi **Run all** tugmasini bosing. CSV daftar ichida. Asosiy kod qatorlari ko‘rinib turadi. Yordamchi funksiyalarni ko‘rish uchun **Show code** tugmasini bosing.

**O‘zingiz sinash uchun** oxirgi bo‘limdagi yil yoki masofani o‘zgartiring.""")
data = Path("olx_clean.csv").read_bytes()
payload = base64.b64encode(gzip.compress(data, compresslevel=9, mtime=0)).decode(
    "ascii"
)
code(
    '''import io, base64, gzip, hashlib, math, sys
import numpy as np
import pandas as pd
import xgboost as xgb
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import display, HTML

pio.renderers.default = "colab" if "google.colab" in sys.modules else "plotly_mimetype"
SEED, YEAR, TARGET = 42, 2026, "price_usd"
CAT = ["brand","model","fuel_type","transmission","body_type","color","condition","region"]
NUM = ["year","mileage_km","engine_l","owners"]
FEATURES = CAT + NUM
# Kirish fayli siqilgan. Uni xotirada ochib, to‘liqligini tekshiramiz.
packed = """
'''
    + "\n".join(payload[j : j + 512] for j in range(0, len(payload), 512))
    + '''
"""
csv_bytes = gzip.decompress(base64.b64decode(packed))
assert hashlib.sha256(csv_bytes).hexdigest() == "'''
    + hashlib.sha256(data).hexdigest()
    + """"
""",
    "CSV fayli va Python kutubxonalarini tayyorlash",
)

code(
    """BLUE, TEAL, AMBER = "#255BD7", "#087F73", "#B45309"

def son(x):
    return f"{x:,.0f}".replace(",", " ")

def pul(x):
    return son(x) + " $"

def sonlar(rows):
    tiles = "".join(
        f'<div style="flex:1 1 155px;padding:14px 17px;background:{tone};border-radius:12px">'
        f'<div style="font-size:14px;font-weight:600;color:{ink}">{label}</div>'
        f'<div style="font-size:25px;line-height:1.45;font-weight:700;color:#152B4B">{value}</div>'
        f'<div style="font-size:13px;color:#43556E">{note}</div></div>'
        for (label,value,note),(tone,ink) in zip(rows,[("#edf3ff",BLUE),("#e5f7f3",TEAL),("#fff3e2",AMBER)])
    )
    display(HTML('<div style="font-family:Arial,sans-serif;display:flex;gap:10px;flex-wrap:wrap;max-width:940px">' + tiles + '</div>'))

def chizma(fig, title, x, y, height=365):
    fig.update_layout(template="plotly_white", height=height, hovermode="x unified",
        font=dict(family="Arial", size=14, color="#20334E"),
        title=dict(text=title, x=.025, font_size=18),
        margin=dict(l=64,r=35,t=95,b=55),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(title=x,showgrid=False,automargin=True)
    fig.update_yaxes(title=y,gridcolor="#E0E8F2",zeroline=False,tickformat=",.0f",automargin=True)
    fig.show(config={"displayModeBar":False,"responsive":True})

def taqsimot(train, validation, test):
    parts = [("Trening",train,BLUE),("Validatsiya",validation,TEAL),("Test",test,"#A5510E")]
    n = sum(len(d) for _,d,_ in parts)
    bars = "".join(f'<div style="flex:{len(d)};background:{color};text-align:center;color:white;line-height:42px;font-weight:bold">{len(d)/n:.0%}</div>' for _,d,color in parts)
    labels = "".join(f'<span style="color:{color};font-size:14px"><b>{name}</b> · {son(len(d))} ta</span>' for name,d,color in parts)
    display(HTML(f'<div style="font-family:Arial,sans-serif;background:#F5F8FD;border-radius:14px;padding:16px;max-width:900px"><div style="border-radius:8px;display:flex;overflow:hidden;font-size:13px">{bars}</div><div style="display:flex;gap:18px;flex-wrap:wrap;margin-top:14px">{labels}</div></div>'))

def narx_grafigi(jadval):
    fig = go.Figure()
    for name,color in [("Malibu",BLUE),("Cobalt",TEAL)]:
        series = jadval[name]
        fig.add_scatter(x=series.index,y=series.values,mode="lines+markers",
                        name=name,line=dict(color=color,width=3),marker_size=8,
                        hovertemplate="%{y:,.0f} $<extra></extra>")
        fig.add_annotation(x=2022, y=series.loc[2022],text="<b>"+pul(series.loc[2022])+"</b>",
                           showarrow=False,yshift=20,bgcolor="white",font_color=color)
    fig.add_vline(x=2022,line_dash="dot",line_color="#94A6BD",layer="below")
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[0,float(jadval.max().max())*1.22])
    chizma(fig,"Malibu va Cobalt uchun median narx","Ishlab chiqarilgan yil","Narx ($)")

def organish_grafigi(result):
    fig=go.Figure()
    for key,name,color in [("train","Trening",BLUE),("validation","Validatsiya",AMBER)]:
        fig.add_scatter(x=list(range(5,101,5)), y=result["curve"][key],mode="lines",
                        name=name,line=dict(width=3,color=color),hovertemplate="%{y:,.0f} $<extra></extra>")
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(rangemode="tozero")
    chizma(fig,"Daraxtlar qo‘shilganda xato qanday o‘zgaradi?","Ishlatilgan daraxtlar ulushi","RMSE ($)")

def model_sozlamasi(train):
    return {"categories":{c:sorted(train[c].unique().tolist()) for c in CAT if c!="model"},
            "encoder":fit_encoder(train)}

def natija_jadvali(result, valid, test_scores):
    rows = []
    for label,s in [("Trening",result["train"]),("Validatsiya",valid),("Test",test_scores)]:
        rows.append([label,son(s["n"]),f"{s['r2']:.4f}",pul(s["mae"]),pul(s["rmse"])])
    display(pd.DataFrame(rows,columns=["To‘plam","E’lonlar","R²","MAE","RMSE"]).set_index("To‘plam"))

def xato_grafigi(y, pred):
    xato = 100*np.abs(y-pred)/y
    bins = [xato<=10,(xato>10)&(xato<=20), (xato>20)&(xato<=30),xato>30]
    pct = [100*b.mean() for b in bins]
    labels = ["10% gacha","10–20%","20–30%","30% dan ko‘p"]
    fig=go.Figure(go.Bar(x=pct,y=labels,orientation="h",
        marker_color=[TEAL,BLUE,"#7486A5",AMBER],text=[f"{v:.1f}%" for v in pct],
        textposition="outside",cliponaxis=False,customdata=[int(b.sum()) for b in bins],
        hovertemplate="%{customdata:,} ta e’lon<extra></extra>"))
    fig.update_yaxes(autorange="reversed",type="category")
    fig.update_xaxes(range=[0,max(pct)*1.26],ticksuffix="%")
    chizma(fig,"Testdagi narx xatolari","E’lonlar ulushi","",315)

def qiyoslash(test, y, pred):
    named = ((test.brand!="Other") & (test.model!="Other")).to_numpy(dtype=bool)
    rows=[]
    for name,mask in [("Marka va model yozilgan",named),("Marka yoki model noma’lum",~named)]:
        s=scores(y[mask],pred[mask])
        rows.append([name,son(s["n"]),f"{s['r2']:.4f}",pul(s["mae"])])
    display(pd.DataFrame(rows,columns=["Guruh","E’lonlar","R²","MAE"]).set_index("Guruh"))
    share=100*np.sum((y[~named]-pred[~named])**2)/np.sum((y-pred)**2)
    print(f"Nomi to‘liq bo‘lmagan e’lonlar ulushi {100*(~named).mean():.1f}%.")
    print(f"Ularning jami kvadrat xatodagi ulushi {share:.1f}%.")
""",
    "Jadvallar va grafiklarni tayyorlaydigan funksiyalar",
)

md("""## 1. E’lonlarni o‘qiymiz va tozalaymiz

Har bir qator bitta e’lon. **pandas** CSVni jadvalga aylantiradi. Dastlab 12 ta xususiyatdan to‘rttasini va sotuvchi so‘ragan narxni ko‘ramiz. Oxirgi ustun model topishi kerak bo‘lgan qiymat.""")
code("""# CSVni o‘qiymiz. Model nomidagi raqamlarni matn sifatida saqlaymiz.
raw = pd.read_csv(io.BytesIO(csv_bytes), dtype={c: "string" for c in CAT})

# Beshta e’lonni misol qilib ko‘ramiz.
ustunlar = ["brand", "model", "year", "mileage_km", "price_usd"]
misol = raw[ustunlar].sample(5, random_state=42)
misol.columns = ["Marka", "Model", "Yil", "Masofa (km)", "Narx ($)"]
display(misol.reset_index(drop=True))""")
md("""### Dvigatel hajmi 0 litr bo‘lsa, bu xatomi?

Elektromobilda bu odatiy holat. Benzinli mashinada esa hajm noto‘g‘ri yozilgan bo‘lishi mumkin. Shuning uchun avval yoqilg‘i turini tekshiramiz.

Quyidagi **clean** funksiyasi yozuvlarni tartibga keltiradi, noto‘g‘ri sonlar va takrorlarni tekshiradi. Elektromobildan boshqa mashinalarda 0 litrni **noma’lum** deb belgilaydi.""")
code(source(f.clean), "Tozalash qoidalari · clean")
code("""df, audit = clean(raw)
sonlar([
    ("Toza jadval", son(len(df)), "ta e’lon saqlandi"),
    ("Elektromobil", son(audit["electric_zero"]), "ta 0 litr o‘z holicha qoldi"),
    ("Boshqa mashinalar", son(audit["engine_unknown"]), "ta hajm noma’lum deb belgilandi")
])
print("To‘liq takrorlangan qatorlar soni", audit["duplicates"])""")
md("""Qatorlar soni o‘zgarmadi. Dvigatel hajmi noma’lum bo‘lsa ham, e’londa yil, masofa va boshqa foydali ma’lumotlar bor.

## 2. Nega ma’lumotni uchga bo‘lamiz?

| Qism | Vazifasi |
|---|---|
| **Trening · 70%** | Model narx bilan mashina xususiyatlari orasidagi bog‘lanishni o‘rganadi. |
| **Validatsiya · 10%** | Qaysi sozlama yaxshiroq ishlashini va narx oralig‘ini aniqlaymiz. |
| **Test · 20%** | Tayyor modelni avval ko‘rmagan e’lonlarda tekshiramiz. |

Bir xil tavsifli ikkita e’lon turli qismlarga tushsa, test sun’iy ravishda osonlashishi mumkin. **split** bunday e’lonlarni birga saqlaydi.""")
code(source(f.groups, f.split), "Bir xil tavsifli e’lonlarni guruhlash · split")
code("""train, test, validation = split(df)

# Validatsiyaning yarmi sozlamani tanlashga, yarmi narx oralig‘iga ketadi.
tune, cal = split(validation, (0.5, 0.5), seed=43)
taqsimot(train, validation, test)""")

md("""## 3. Malibu va Cobalt narxlari qanday farq qiladi?

Buning uchun faqat treningdagi Chevrolet e’lonlarini olamiz. Har yil uchun **medianani** hisoblaymiz. Bu narxlarni kichikdan kattaga terganda o‘rtada turadigan qiymat.

Masalan, 10 ming, 12 ming va 50 ming dollarlik uchta mashinaning median narxi **12 ming dollar**.""")
code("""# 2018–2024-yillarda chiqqan ikkita modelni tanlaymiz.
chevrolet = train[train["brand"] == "Chevrolet"]
tanlov = chevrolet[chevrolet["model"].isin(["Malibu", "Cobalt"])]
tanlov = tanlov[tanlov["year"].between(2018, 2024)]

# Har bir yil va model uchun bitta median narx olamiz.
narxlar = tanlov.groupby(["year", "model"])["price_usd"].median().unstack()
narx_grafigi(narxlar)
farq = narxlar.loc[2022, "Malibu"] - narxlar.loc[2022, "Cobalt"]
print("2022-yilda chiqqan Malibu va Cobalt median narxlari farqi", pul(farq))""")
md("""**Grafikni qanday o‘qiymiz?** Tik nuqtali chiziq 2022-yilni ko‘rsatadi. Ko‘k nuqta Malibu, yashil nuqta Cobalt narxi. Bu ikki modelning bir yilda ishlab chiqarilgani ularning narxi teng bo‘lishini anglatmaydi. Endi yurilgan masofa, holat va hududni ham hisobga olamiz.

## 4. XGBoost qanday o‘rganadi?

Birinchi daraxt mashina yili va boshqa belgilar asosida taxmin beradi. Keyingi daraxtlar avvalgi taxminning xatosini kamaytirishga harakat qiladi.

Ayrim modellar kam uchraydi. Shuning uchun o‘xshash mashinalarning narxini ham belgi sifatida ishlatamiz. Treningdagi har bir e’lon uchun bu ma’lumotni **boshqa e’lonlardan** hisoblaymiz. Shunda e’lon o‘z javobini modelga oldindan aytib qo‘ymaydi.""")
code(
    source(
        f.keys,
        f.reference_stats,
        f.nearby,
        f.fit_encoder,
        f.price_features,
        f.cross_fit,
        f.transform,
        f.matrix,
        f.matrices,
        f.invert,
        f.combine,
        f.component_predictions,
        f.predict,
    ),
    "Mashina xususiyatlarini tayyorlash va prognozlarni birlashtirish",
)
md("""Daraxtlar juda murakkab bo‘lsa, model treningdagi tasodifiy tafsilotlarni ham yodlab olishi mumkin. Bu **overfitting** deyiladi.

Buni kamaytirish uchun daraxt chuqurligini 4–5 bilan cheklaymiz. Uch xil sozlamaning har birini uch martadan sinaymiz. **train_models** shu to‘qqizta XGBoost modelini o‘qitadi va validatsiyada ularning natijalarini qanday birlashtirishni tanlaydi.""")
code(
    source(t.scores, t.train_models, t.calibrate, f.interval),
    "XGBoost o‘qitish, xatoni hisoblash va narx oralig‘ini topish",
)
code("""# Treningdan olingan ma’lumotlar bilan modellarni o‘qitamiz.
config = model_sozlamasi(train)
model, result = train_models(train, tune, config)

# Oraliqni hisoblash uchun ajratilgan e’lonlarda xatoni o‘lchaymiz.
cal_pred = predict(model, config, cal)
config["calibration"] = calibrate(cal["price_usd"].to_numpy(), cal_pred)
organish_grafigi(result)""")
md("""**Pastga tushgan chiziq xato kamayganini bildiradi.** Ko‘k chiziq treningni, to‘q sariq chiziq validatsiyani ko‘rsatadi. Ko‘k chiziq pasayishda davom etib, sariq chiziq deyarli tekis bo‘lib qolsa, yangi daraxtlar boshqa e’lonlarda kam foyda bermoqda.

## 5. Model qancha xato qiladi?

**predict** har bir test mashinasiga narx beradi. **scores** shu bahoni e’londagi narx bilan solishtiradi.

Masalan, model 22 000 dollar, sotuvchi 20 000 dollar desa, xato **2 000 dollar** yoki **10%** bo‘ladi.""")
code("""# Modelga narx ustunini bermaymiz.
y = test["price_usd"].to_numpy()
pred = predict(model, config, test[FEATURES])
test_ball = scores(y, pred)

sonlar([
    ("Testdagi R²", f"{test_ball['r2']:.4f}", "1 ga yaqinroq bo‘lsa, yaxshiroq"),
    ("O‘rtacha xato · MAE", pul(test_ball["mae"]), "narxlar orasidagi o‘rtacha farq"),
    ("Median xato", pul(test_ball["median"]), "e’lonlarning yarmida xato bundan oshmadi")
])""")
md("""**R²** narxlar orasidagi tafovutni model qay darajada tushuntirishini ko‘rsatadi. R² 0,86 bo‘lsa, bu har 100 mashinadan 86 tasining narxi aniq topildi degani emas.

**MAE** har bir xatoni dollarda hisoblab, o‘rtachasini oladi. **RMSE** katta xatolarga ko‘proq ahamiyat beradi. Har ikkisida ham kichikroq qiymat yaxshiroq.""")
code("""valid_pred = predict(model, config, validation[FEATURES])
valid_ball = scores(validation["price_usd"], valid_pred)
natija_jadvali(result, valid_ball, test_ball)

# Bir xil testdagi avvalgi model bilan solishtiramiz.
print(f"Avvalgi R² 0.8579, yangi R² {test_ball['r2']:.4f}.")
print(f"Avvalgi MAE 2 159 $, yangi MAE {pul(test_ball['mae'])}.")
print(f"Trening va test R² farqi avval 0.0923, hozir {result['train']['r2'] - test_ball['r2']:.4f}.")""")
md("""### Xato ko‘pincha necha foiz bo‘ladi?

10 000 dollarlik mashinada 20% xato 2 000 dollarni anglatadi. Quyidagi grafikda har bir e’lon faqat bitta guruhga kiradi. Birinchi ikki qator birgalikda xatosi 20% dan oshmagan e’lonlarni ko‘rsatadi.""")
code("""xato_grafigi(y, pred)
print(f"Har 100 ta e’lonning taxminan {test_ball['within20']:.0f} tasida xato 20% dan oshmadi.")""")
md("""### Nega R² 0,90 ga yetmadi?

Ayrim sotuvchilar marka yoki model o‘rniga **Other** deb yozgan. Bitta nom ostida juda arzon va juda qimmat mashinalar aralashib qolgan. Ikki guruhni ajratib, xatoni solishtiramiz.""")
code("""# Ikkala guruh ham yuqoridagi umumiy test natijasiga kiradi.
qiyoslash(test, y, pred)""")
md("""**Xulosa.** Marka va model yozilganda xato ancha kichik. Umumiy testda R² biroz oshdi, ammo 0,90 ga yetmadi. Trening va test orasidagi farq qisqardi. Shu bilan birga, dollardagi o‘rtacha mutlaq xato biroz oshdi.

## 6. Endi o‘zingiz narxni hisoblang

Pastdagi maydonlarda ishlab chiqarilgan yil va masofani tanlang. Misoldagi Chevrolet Malibu oq rangli, 2 litrli, benzinli, avtomat va a’lo holatda. Bitta egasi bor. Hudud Toshkent.

**Tajriba.** Dastlab 45 000 km bilan bahoni ko‘ring. So‘ng masofani 100 000 km ga o‘zgartirib, faqat shu katakning ▶ tugmasini bosing. Qolgan ma’lumotlar o‘zgarmaydi.""")
code(
    """yil = 2022 #@param {type:"slider", min:2018, max:2024, step:1}
masofa_km = 45000 #@param {type:"integer"}
if not 0 <= masofa_km <= 1000000:
    raise ValueError("Masofani 0 dan 1 000 000 km gacha kiriting.")

# Bitta qator bitta avtomobilni bildiradi.
mashina = pd.DataFrame([{
    "brand":"Chevrolet", "model":"Malibu", "year":yil, "mileage_km":masofa_km,
    "engine_l":2.0, "fuel_type":"Petrol", "transmission":"Automatic",
    "body_type":"Sedan", "color":"White", "condition":"Excellent",
    "owners":1, "region":"Tashkent"
}])
baho = predict(model, config, mashina)
past, yuqori = interval(baho, config["calibration"])
sonlar([
    ("Malibu · " + str(yil), pul(baho[0]), son(masofa_km) + " km · Toshkent"),
    ("Taxminiy oraliq", pul(past[0]) + " – " + pul(yuqori[0]), "Validatsiyadagi xatolar asosida")
])
lo, hi = interval(pred, config["calibration"])
assert len(pred)==len(test) and np.isfinite(pred).all()
assert ((lo>0) & (lo<=pred) & (pred<=hi)).all()
qamrov = 100 * np.mean((lo<=y) & (y<=hi))
print(f"Testdagi {son(len(y))} ta e’lonning {qamrov:.1f} foizida narx shu usulda hisoblangan oraliqqa tushdi.")""",
    "Chevrolet Malibu · yil va masofani o‘zgartiring",
)
md(
    """**Natijani qanday ishlatish mumkin?** Bahoni o‘xshash e’lonlar bilan solishtiring. Komplektatsiya va avariya tarixi CSVda yo‘q. Shu sababli alohida mashinaning sotuv narxi ko‘rsatilgan oraliqdan tashqarida ham bo‘lishi mumkin."""
)
nb.validate(book)
nb.write(book, "AvtoBaho_Colab.ipynb")
