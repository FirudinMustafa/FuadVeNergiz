# FuadVeNergiz

Müşteri satın alma davranışını tahmin etmeye yönelik makine öğrenmesi projesi.

## Proje Hakkında

Bu proje iki tekniği birleştirir:
1. **Association Rule Mining** — Apriori algoritması ile ürünler arası birliktelik kuralları çıkarımı
2. **Satın Alma Tahmini** — Çıkarılan kurallardan türetilen özelliklerle Random Forest sınıflandırıcısı

Amaç: Bir müşterinin geçmiş işlem geçmişine bakarak gelecek ay belirli bir ürünü satın alıp almayacağını tahmin etmek.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `analysis.py` | Veri ön işleme, kural madenciliği, özellik mühendisliği ve model eğitimi |
| `app.py` | Flask web arayüzü |
| `templates/index.html` | Dashboard sayfası |
| `output/` | Model, kurallar, grafikler ve metadata |
| `transactions_2009_2011_FINAL.xlsx` | Ham işlem verisi |

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

### Analizi Çalıştır
```bash
python analysis.py
```

### Web Arayüzünü Başlat
```bash
python app.py
```
Tarayıcıda `http://localhost:5000` adresine git.

## Model Sonuçları

- **Hedef Ürün:** 85123A
- **AUC:** 0.688
- **Accuracy:** 0.765
- **Eğitim Örnekleri:** 9,003
- **Test Örnekleri:** 371
