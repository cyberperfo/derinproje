# AMC-Defense-DL: Derin Öğrenme ile Otomatik Modülasyon Sınıflandırması

Elektronik Harp ve Bilişsel Radyo sistemleri için düşük SNR, sönümleme ve karıştırma
altında I/Q tabanlı RF sinyallerinin modülasyon türünü (11 sınıf) tespit eden
**1D-CNN + BiLSTM + Self-Attention** modeli.

> Bu README proje ilerledikçe (mimari diyagramı, sonuçlar, demo) güncellenecektir.

## Google Colab ile Çalıştırma (önerilen)

1. [notebooks/colab_calistir.ipynb](notebooks/colab_calistir.ipynb) dosyasını Colab'da açın, çalışma zamanı olarak **T4 GPU** seçin.
2. İlk hücrede kodu getirme yöntemini seçin (zip yükleme / Google Drive / GitHub) ve hücreleri sırayla çalıştırın.

## Yerel Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Veri

| Kaynak | Açıklama |
|---|---|
| RadioML 2016.10a | 220.000 örnek, 11 sınıf, 20 SNR seviyesi (-20…+18 dB), örnek başına 2×128 I/Q |
| Sentetik | Aynı format; RRC/Gauss darbe şekillendirme, Rayleigh/Rician sönümleme, CFO, faz, opsiyonel ton/gürültü karıştırıcı, AWGN |

```bash
# Sentetik veri (indirme gerekmez)
python data/prepare_data.py synthetic --n-per-pair 500

# RadioML 2016.10a (https://www.deepsig.ai/datasets adresinden indirdikten sonra)
python data/prepare_data.py radioml --archive path/to/RML2016.10a.tar.bz2

# Ön işleme + %70/%15/%15 (sınıf x SNR) tabakalı ayrım özeti
python -m src.preprocessing --source synthetic --n-per-pair 200
python -m src.preprocessing --source radioml
```

## Eğitim ve Değerlendirme

```bash
python -m src.train --model cnn_bilstm_attn --n-per-pair 500   # ana model
python -m src.train --model cnn1d --n-per-pair 500             # baseline
python -m src.classical --models rf svm --n-per-pair 500       # klasik ML
python -m src.evaluate                                         # grafikler + metrikler + hata analizi
```

Çıktılar: `outputs/figures/` (loss_acc_curve, snr_accuracy, cm_low_snr, cm_high_snr),
`outputs/results/` (metrics.json, error_analysis.md), `outputs/checkpoints/`.

## Canlı Demo (Streamlit)

```bash
streamlit run src/app.py
```

Demo `outputs/checkpoints/*.pt` dosyalarındaki eğitilmiş modelleri yükler. Üç sekmesi vardır:

- **Canlı Sınıflandırma:** Modülasyon, SNR, sönümleme, karıştırıcı (ton veya dar bant gürültü, JSR) ve CFO seçilir, yeni bir I/Q çerçevesi üretilir. Ekranda tahmin, güven, gecikme, softmax olasılıkları, I/Q zaman serisi, ana modelin dikkat ağırlıkları, takımyıldız ve güç spektrumu gösterilir. Kendi kaydınızı `.npy` olarak, (2,128) veya (N,2,128) biçiminde yükleyebilirsiniz.
- **Model Karşılaştırma:** Aynı çerçeveyi tüm yüklü modellere verir ve tahminlerini yan yana gösterir.
- **SNR Taraması:** Seçilen modülasyon için −20…+18 dB aralığında canlı doğruluk eğrisi çizer.

Colab'da çalıştırmak için notebook'taki Adım 4 hücrelerini kullanın. Bu hücreler cloudflared ile geçici bir `trycloudflare.com` bağlantısı açar.

## Testler

```bash
python -m pytest -q
```

## Proje Yapısı

```
amc-defense-dl/
├── data/prepare_data.py        # Sentetik veri üretimi / RadioML arşiv açma
├── src/
│   ├── signal_generator.py     # Modülatörler + kanal modeli (AWGN, Rayleigh, CFO, jamming)
│   ├── preprocessing.py        # Yükleme, normalizasyon, tabakalı ayrım, DataLoader
│   ├── models.py               # 1D-CNN + CNN-BiLSTM-Attention
│   ├── train.py / classical.py / evaluate.py  # Eğitim + değerlendirme
│   ├── inference.py            # Demo çıkarım yardımcıları
│   └── app.py                  # Streamlit canlı demo
├── notebooks/  presentation/  outputs/  tests/
└── requirements.txt
```
