# AvtoBaho

O‘zbekistondagi OLX avtomobil e’lonlari asosida AQSH dollarida narx hisoblaydigan mahalliy loyiha. Model e’lon narxini baholaydi. Bitim summasi yoki keyingi yil narxini bilish uchun CSVda yetarli ma’lumot yo‘q.

## Ishga tushirish

Mavjud muhitda yangi paketlar kerak emas. Loyiha papkasida quyidagi buyruqni bajaring yoki Finder orqali **start.command** faylini oching.

```sh
./start.command
```

- [AvtoBaho](http://127.0.0.1:3000) sahifasida formani to‘ldiring va **Narxni hisoblash** tugmasini bosing. Bozor grafigida shu marka va modelning treningdagi median narxlari ko‘rsatiladi. Grafikka kamida beshta e’lonli guruhlar kiradi. Muqova rasmi bezak uchun.
- **Model tahlili** bo‘limida test natijalari, Plotly grafiklari va CSV yuklab olish tugmasi bor. **Tarix** shu brauzerda oxirgi 30 hisob-kitobni saqlaydi.
- [FastAPI hujjatlari](http://127.0.0.1:8000/docs) orqali API so‘rovlarini sinab ko‘rish mumkin.
- Ikkala xizmat ham faqat shu kompyuterda tinglaydi. Ishga tushirgan terminalda Ctrl+C bosilsa xizmatlar to‘xtaydi. Skript yangi paket o‘rnatmaydi.

## O‘zbekcha Jupyter daftari

[AvtoBaho.ipynb](AvtoBaho.ipynb) ichida kod, tushuntirish, bajarilgan kataklar va interaktiv grafiklar bor. Jupyter bilan ishlaydigan muharrirda loyiha ichidagi `.venv/bin/python` yadrosini tanlang. Hamma kataklarni yuqoridan pastga bajarish mumkin. Daftar asl CSV va veb modelini o‘zgartirmaydi. Grafiklarni alohida ko‘rish uchun [Plotly hisobotini](artifacts/report.html) brauzerda oching.

[Google Colab nusxasi](https://colab.research.google.com/drive/1HMc9jQK9kM716HGywmBMM-_sREXk90k5) va [mustaqil fayl](AvtoBaho_Colab.ipynb) asl CSVni siqilgan holda o‘z ichiga oladi. Drive ulash yoki qo‘shimcha fayl yuklash kerak emas. Runtime menyusida Run all orqali barcha kataklarni bajaring.

## Yangi prognoz

“Hisoblash” tugmasi har safar FastAPI xizmatidagi POST /api/predict orqali XGBoost prognozini oladi. Model server ishga tushganda xotiraga yuklanadi. Tarixdan ochilganda avvalgi hisob-kitob ko‘rsatiladi. Yangilash uchun qayta hisoblang.

Ro‘yxatda treningdagi 78 ta marka va 1 010 ta marka-model jufti bor. Boshqasi uchun “Marka va modelni qo‘lda kiritish”ni belgilang. API orqali murojaat qilsangiz, allow_unseen qiymatini true qiling. Tizim ilgari uchramagan nomni to‘liq farqlay olmaydi. Bunday holatda boshqa belgilar asosida dastlabki baho chiqaradi va narx oralig‘ini ko‘rsatmaydi.

## Natijalar

| To‘plam | E’lon | MAE, USD | RMSE, USD | R² | MAPE |
|---|---:|---:|---:|---:|---:|
| Trening, 70% | 43 949 | 1 910 | 4 974 | 0.945 | 17.90% |
| Validatsiya, 10% | 6 278 | 2 230 | 9 418 | 0.814 | 19.89% |
| Test, 20% | 12 557 | 2 200 | 7 892 | 0.863 | 19.71% |
| Oddiy median usuli, test | 12 557 | 2 948 | 11 778 | 0.695 | 26.88% |

Testdagi median mutlaq xato 1 020 USD. Prognozlarning 67.4 foizi e’lon narxidan ko‘pi bilan 20 foiz farq qildi. 60 000 USD va undan yuqori narxdagi 337 e’londa o‘rtacha mutlaq xato 22 759 USD bo‘ldi. Kam uchraydigan, noyob yoki juda qimmat mashinalarning bahosini o‘xshash e’lonlar bilan solishtiring.

Avvalgi to‘liq test R² 0,8579 edi, hozir 0,8629. Trening va test R² farqi 0,0923 dan 0,0823 ga tushdi. RMSE 144 USD ga kamaydi, MAE 41 USD ga oshdi. To‘liq testda 0,90 maqsadiga yetilmadi. Markasi va modeli yozilgan 11 886 e’londa R² 0,9314 bo‘ldi. Qolgan 671 e’lon kvadrat xatoning 59,5 foiziga sabab bo‘ldi. Ikkala guruh ham to‘liq testda qoldi. Oldingi versiya bilan taqqoslashda aynan bir xil qatorlardan foydalanildi. Yangi ma’lumotlarda mustaqil baholash hali kerak.

## Ma’lumot va usul

1. Asl [olx_clean.csv](olx_clean.csv) saqlandi. Matn, son, yil, narx, takror va bo‘sh kataklar tekshirildi. To‘liq takrorlar topilmadi. 3 457 elektromobilda 0 litr saqlandi. Boshqa 20 ta nol hajm noma’lumga o‘tkazildi. XGBoost bunday bo‘shliqni o‘zi qayta ishlaydi. Juda arzon yoki qimmat e’lonlar ham baholashda qoldi. Kamida o‘n yillik mashinada 1 000 km dan kam masofa alohida belgilandi.
2. 60 294 ta noyob tavsif guruhi 42 urug‘ qiymati bilan aralashtirildi. 12 belgisi bir xil e’lonlar bitta to‘plamda saqlandi. Sana va VIN yo‘qligi sabab kelgusi davrga moslik hamda ozgina o‘zgartirib takrorlangan e’lonlar to‘liq tekshirilmagan.
3. Treningni besh bo‘lakka ajratib, har bir bo‘lak uchun marka, model va yilga doir narx belgilarini qolgan to‘rttasidan hisobladik. Yangi e’lonlar uchun faqat trening statistikasi ishlatiladi. Trening ko‘rsatkichlari shu besh bo‘lakdan olingan belgilar bilan hisoblangan, model esa butun treningga moslangan.
4. XGBoost modellari narxning 10 000 ga bo‘lingan qiymatini 0,25, 0,60 va 0,75 darajalarga ko‘tarib o‘rganadi. Har bir variant 3 marta, turli boshlang‘ich qiymatlar bilan o‘qitiladi. Chuqurlik 4–5, daraxtlar soni mos ravishda 240, 160 va 150. Uchinchi variant ishlab chiqarilgan yili yaqin mashinalarning o‘rtacha narxidan ham foydalanadi. Ushbu belgi ham faqat treningdan, har bir guruhning o‘z narxini chiqarib hisoblangan. Birinchi prognoz 12 ming dollardan oshganda ikkinchi va uchinchi variantlarning hissasi oshadi, 42 mingdan boshlab ularning aralashmasi ishlatiladi. Validatsiyaning 3 139 ta misolida besh nisbatdan RMSE bo‘yicha 80% va 20% tanlandi.
5. Qolgan 3 139 ta validatsiya yozuvida taxminiy narx guruhlari bo‘yicha mutlaq logarifmik xatoning 80 foizlik chegarasi hisoblandi. Testdagi amaliy qamrov 81.0%. Bu ko‘rsatkich alohida mashina uchun kafolat bermaydi. Test model tanlash va narx oralig‘ini sozlashda ishlatilmagan.

## Fayllar va qayta o‘qitish

- [train.py](train.py) tozalashdan yakuniy hisobotgacha barcha bosqichlarni bajaradi. [backend/features.py](backend/features.py) trening va hisoblash uchun umumiy kodni saqlaydi.
- [data/](data/) ichida cleaned.csv, train.csv, validation.csv va test.csv bor.
- [artifacts/](artifacts/) ichida 9 ta xgb_*.ubj fayli, config.json, metrics.json, test_predictions.csv va report.html bor. Avvalgi model previous papkasiga ajratilgan.
- [backend/main.py](backend/main.py) FastAPI ilovasi. [frontend/app/](frontend/app/) Next.js interfeysi. Plotly.js loyiha ichida saqlanadi.
- [test_project.py](test_project.py) asl fayl, guruhlar, narx belgilari, saqlangan model va API tekshiruvlarini o‘z ichiga oladi.

Qayta o‘qitish data va artifacts ichidagi hosila fayllarni yangilaydi. Avval xizmatlarni to‘xtating. Faqat tekshirish uchun ikkinchi buyruq yetarli.

```sh
.venv/bin/python train.py
.venv/bin/python -m unittest -v
./start.command
```

Frontend kodini yangilagandan keyin xizmatlarni to‘xtatib, `(cd frontend && npm run build)` buyrug‘ini bajaring va qayta ishga tushiring.

Daftarlarni qayta yaratish uchun treningdan keyin avval `.venv/bin/python build_notebook.py`, so‘ng `.venv/bin/python build_colab.py` buyruqlarini ishlating. Ular mahalliy nusxalarni yangilaydi. Drive nusxasi alohida saqlanadi.

## Muhitni boshqa papkada tiklash

Ushbu qadamlar hozirgi tayyor muhit uchun kerak emas. Yangi muhitda Python 3.13, uv va Node.js 24 ishlatiladi. Avval paket o‘rnatishga ruxsat borligiga ishonch hosil qiling.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-notebook.txt
(cd frontend && npm ci)
```

Faqat veb va trening uchun requirements.txt yetarli. Notebook uchun requirements-notebook.txt barcha Python bog‘liqliklarini ham qamrab oladi. Apple Silicon macOS tizimida OpenMP topilmasa, `bash setup_libomp.sh` Homebrew tarqatgan libomp 23.1.8 arxivini tekshirib, faqat .venv ichidagi XGBoost nusxasiga ulaydi. Tizimga Homebrew o‘rnatilmaydi.
