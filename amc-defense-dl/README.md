# AMC-Defense-DL: Derin Öğrenme ile Otomatik Modülasyon Sınıflandırması

Elektronik Harp ve Bilişsel Radyo sistemleri için düşük SNR, sönümleme ve karıştırma
altında I/Q tabanlı RF sinyallerinin modülasyon türünü (11 sınıf) tespit eden
**1D-CNN + BiLSTM + Self-Attention** modeli.

**Öne çıkanlar**

- Derin modeller SNR ≥ 0 dB'de **%81** doğruluğa ulaşıyor; klasik ML'den (RF/SVM, %62) yaklaşık **20 puan** üstte.
- 1D-CNN, CNN-BiLSTM-Attention ile başa baş gidiyor; ana modelin parametre sayısı **9 kat** fazla ama doğruluğu artmıyor.
- Karıştırıcısız eğitilen modeller JSR 0 dB karıştırmada %81'den **%44'e** düşüyor. Karıştırıcıyla eğitim (AJ) bunu **%66'ya** çıkarıyor (+22 puan). Bunun bedeli temiz koşulda yalnızca yaklaşık 1 puan.

Ayrıntılar için [Sonuçlar](#sonuçlar) bölümüne bakın.

## Sonuçlar

Tüm sonuçlar sentetik veriyle (11 sınıf × 20 SNR × 500 örnek, Rayleigh sönümleme, CFO) Colab T4 GPU'da elde edildi. Veri %70/%15/%15 oranında (sınıf × SNR) tabakalı olarak ayrıldı; test kümesinde 16.501 örnek var. "SNR ≥ 0 dB" sütunu, 0…18 dB aralığındaki örneklerin ortalama doğruluğudur.

### Model karşılaştırması

| Model | Parametre | Genel doğruluk | Makro F1 | Doğruluk (SNR ≥ 0 dB) | Doğruluk @ 18 dB | En iyi epoch |
|---|---:|---:|---:|---:|---:|---:|
| **CNN-BiLSTM-Attention** (ana model) | 1.037.835 | %55,1 | 0,536 | %81,2 | %88,5 | 24 |
| 1D-CNN (baseline) | 114.699 | %54,8 | 0,543 | %81,2 | %87,5 | 38 |
| Random Forest | — (öznitelik tabanlı) | %39,4 | 0,392 | %61,7 | %76,5 | — |
| SVM | — (öznitelik tabanlı) | %39,1 | 0,388 | %61,6 | %76,6 | — |

![SNR'a göre doğruluk](outputs/figures/snr_accuracy.png)

- **Derin ve klasik modeller:** Derin modeller her SNR'de RF/SVM'in üstünde. Fark en çok −4…+6 dB aralığında açılıyor (21–27 puan). Elle tasarlanmış öznitelikler (kümülantlar, istatistikler) gürültüde hızla bozuluyor.
- **Ana model ve 1D-CNN:** İki eğri neredeyse üst üste. Bu veri ve 128 örneklik çerçeve boyunda BiLSTM ve dikkat katmanı ölçülebilir bir kazanç sağlamıyor. Gömülü veya düşük güçlü bir sistem için 9 kat daha küçük olan 1D-CNN daha mantıklı. Dikkat katmanının asıl katkısı yorumlanabilirlik: demoda modelin çerçevenin hangi bölümüne odaklandığı görülebiliyor.
- **Üst sınır (~%88):** Yüksek SNR'de bile doğruluk %88 civarında kalıyor. Sebebi model kapasitesi değil, verinin kendisi; ayrıntılar aşağıda.

### Hata analizi

![Karışıklık matrisi, yüksek SNR](outputs/figures/cm_high_snr.png)

Yüksek SNR'de (0…18 dB) en çok karışan sınıflar:

| Gerçek → Tahmin | Oran | Neden |
|---|---:|---|
| QAM16 → QAM64 | %78,0 | 128 örneklik çerçeve yalnızca ~16 sembol içeriyor; bu, 64 noktalı takımyıldızı ayırt etmeye yetmiyor. QAM16 noktaları QAM64 ızgarasının alt kümesine çok yakın. |
| AM-DSB → WBFM | %9,5 | Ses sinyalindeki sessiz kesitlerde ikisi de saf taşıyıcıya dönüşüyor; bu çerçeveler fiziksel olarak ayırt edilemez. RadioML'de de bilinen bir karışıklık. |
| WBFM → AM-DSB | %7,5 | Aynı neden. |

Düşük SNR'de (−10…−2 dB) bunlara GFSK ↔ CPFSK (ikisi de sürekli fazlı ikili FSK) ve PAM4 → BPSK (ikisi de tek boyutlu takımyıldız) karışıklıkları ekleniyor. Tam rapor: [outputs/results/error_analysis.md](outputs/results/error_analysis.md).

### Dayanıklılık ve karıştırıcıyla eğitim (anti-jamming)

Modeller eğitimde görmedikleri kanal koşullarında yeni üretilmiş verilerle test edildi. **AJ** modeller aynı mimari ve hiperparametrelerle, ama karıştırıcılı veriyle yeniden eğitildi:

- Örneklerin %50'si karıştırıldı, diğer yarısı temiz kaldı.
- Karıştırıcı tipi örnek başına rastgele seçildi: ton veya dar bant gürültü.
- JSR örnek başına rastgele seçildi: U[−10, +5] dB.

Tablodaki değerler SNR ≥ 0 dB doğruluğudur.

| Senaryo | CNN-BiLSTM-Attn | CNN-BiLSTM-Attn (AJ) | 1D-CNN | 1D-CNN (AJ) | AJ kazancı (ana / 1D) |
|---|---:|---:|---:|---:|---:|
| Eğitim koşulu (karıştırıcısız) | %81,2 | %80,4 | %81,3 | %79,9 | −0,8 / −1,4 |
| Yalnız AWGN (sönümlemesiz) | %86,6 | %85,2 | %86,4 | %84,7 | −1,4 / −1,6 |
| Rician (K = 4 dB) | %83,7 | %82,5 | %83,6 | %81,7 | −1,2 / −1,9 |
| 5× frekans kayması (CFO) | %78,7 | %76,6 | %79,3 | %78,2 | −2,1 / −1,1 |
| 5× Doppler (hızlı sönümleme) | %70,6 | %71,4 | %72,7 | %72,8 | +0,8 / +0,2 |
| Ton karıştırıcı, JSR −10 dB | %70,1 | %75,5 | %69,2 | %74,3 | +5,3 / +5,1 |
| Gürültü karıştırıcı, JSR −5 dB | %60,1 | %70,3 | %58,2 | %69,9 | +10,2 / +11,7 |
| **Ton karıştırıcı, JSR 0 dB** | %44,1 | **%66,3** | %44,8 | **%64,9** | **+22,2 / +20,1** |
| **Gürültü karıştırıcı, JSR 0 dB** | %44,7 | **%62,5** | %43,6 | **%61,5** | **+17,9 / +17,9** |
| Ton karıştırıcı, JSR +10 dB (eğitim aralığı dışı) | %17,9 | %46,9 | %17,6 | %49,1 | +29,0 / +31,5 |
| Gürültü karıştırıcı, JSR +10 dB (eğitim aralığı dışı) | %17,5 | %41,1 | %17,5 | %41,3 | +23,6 / +23,8 |

![Dayanıklılık senaryoları](outputs/figures/robustness_bar.png)

- **En zayıf nokta karıştırma:** Karıştırıcısız eğitilen modeller JSR 0 dB'de yaklaşık %44'e düşüyor. Sönümleme tipi (AWGN, Rician) ve CFO değişikliklerinde ise yalnızca birkaç puan kaybediyorlar.
- **Karıştırıcıyla eğitim işe yarıyor:** JSR 0 dB'deki kayıp yaklaşık 37 puandan 14–18 puana iniyor. Temiz koşulda kayıp yalnızca 1 puan civarında.
- **Kısmi genelleme:** Eğitimde en fazla +5 dB JSR görülmesine rağmen +10 dB'de AJ modeller %41–49'da kalıyor. Temel modeller bu koşulda %18'e, yani neredeyse tahmin düzeyine düşüyor.
- **Diğer bozulmalara etkisi yok:** Doppler ve CFO sonuçları ±2 puan içinde kalıyor. Karıştırıcı eğitimi bunlara ne yardım ediyor ne zarar veriyor.
- **Kazancı mimari değil, veri sağlıyor:** Her iki mimari de neredeyse aynı kazancı elde ediyor.
- **Sınırlamalar:**
  - JSR 0 dB'de AJ modeller hâlâ temiz koşulun 14–18 puan altında.
  - 5× Doppler'de tüm modeller yaklaşık 10 puan kaybediyor; bu, eğitimde ele alınmadı.
  - Sonuçlar sentetik veriye ait; RadioML 2016.10a veya gerçek kayıtlarla doğrulanmadı.

Tam tablo: [outputs/results/robustness.md](outputs/results/robustness.md). Tüm sayılar: [outputs/results/metrics.json](outputs/results/metrics.json), [outputs/results/robustness.json](outputs/results/robustness.json).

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

## Dayanıklılık ve Karıştırıcıyla Eğitim (Anti-Jamming)

```bash
python -m src.robustness   # tüm checkpoint'ler, 11 kanal senaryosu (karıştırıcı, Rician, CFO, Doppler...)

# Karıştırıcıyla eğitim: örneklerin %50'si karıştırılır, tip rastgele (ton / dar bant gürültü),
# JSR örnek başına U[-10, +5] dB
python -m src.train --model cnn_bilstm_attn --run-name cnn_bilstm_attn_aj --n-per-pair 500 \
    --jammer mixed --jsr-db -10 --jsr-db-max 5 --jammer-prob 0.5
python -m src.train --model cnn1d --run-name cnn1d_aj --n-per-pair 500 \
    --jammer mixed --jsr-db -10 --jsr-db-max 5 --jammer-prob 0.5
python -m src.robustness   # temel ve AJ modelleri yan yana; tabloda "AJ − temel" farkları
```

Çıktılar: `outputs/figures/robustness_bar.png`, `robustness_snr.png`, `outputs/results/robustness.md`.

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
