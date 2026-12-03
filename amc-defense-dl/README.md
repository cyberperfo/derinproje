# AMC-Defense-DL: Derin Öğrenme ile Otomatik Modülasyon Sınıflandırması

Elektronik Harp ve Bilişsel Radyo sistemleri için düşük SNR, sönümleme ve karıştırma
altında I/Q tabanlı RF sinyallerinin modülasyon türünü (11 sınıf) tespit eden
**1D-CNN + BiLSTM + Self-Attention** modeli.

**Öne çıkanlar**

- Derin modeller SNR ≥ 0 dB'de **%81** doğruluğa ulaşıyor; klasik ML'den (RF/SVM, %62) yaklaşık **20 puan** üstte.
- 1D-CNN, CNN-BiLSTM-Attention ile başa baş gidiyor; ana modelin parametre sayısı **9 kat** fazla ama doğruluğu artmıyor.
- Karıştırıcısız eğitilen modeller JSR 0 dB karıştırmada %81'den **%44'e** düşüyor. Karıştırıcıyla eğitim (AJ) bunu **%66'ya** çıkarıyor (+22 puan). Bunun bedeli temiz koşulda yalnızca yaklaşık 1 puan.

Ayrıntılar için [Sonuçlar](#sonuçlar) bölümüne bakın.

## Problem ve Önemi

Otomatik modülasyon sınıflandırması (AMC), alınan bir radyo sinyalinin modülasyon türünü (BPSK, QAM16, WBFM...) önceden bilgi olmadan tespit etmektir. Elektronik harpte tehdit yayınlarını tanımlamak ve karıştırma stratejisi seçmek, bilişsel radyoda ise boş spektrumu ve birincil kullanıcıları tespit etmek için ilk adımdır. Zorluk, sinyalin düşük SNR, sönümleme, frekans kayması ve kasıtlı karıştırma altında gözlenmesidir [2], [16].

## Literatür

### Klasik (öznitelik tabanlı) yöntemler

- **Olabilirlik tabanlı yöntemler** teorik olarak optimaldir, ancak kanal parametrelerinin bilinmesini gerektirir ve hesaplama maliyetleri yüksektir [2].
- **Kümülant tabanlı yöntemler:** Swami ve Sadler [1], yüksek mertebeden kümülantlarla hiyerarşik bir sınıflandırıcı önerdi. Bu yöntem, bu projedeki RF/SVM baseline'ının dayanağıdır. Like vd. [3] farklı mertebeden döngüsel kümülantları hiyerarşik olarak kullanarak sınıflandırmayı düz sönümlemeli kanala genişletti. Kümülantların DNN ile sınıflandırıldığı çalışmalar da vardır [4].
- **Güçlü/zayıf yön:** Hızlı ve yorumlanabilirler. Dgani ve Cohen [5], basit bir kümülant sınıflandırıcısının çok düşük hesaplama maliyetiyle karmaşık derin modellere rakip olabildiğini raporladı. Öte yandan öznitelikler elle tasarlanır ve düşük SNR'de derin modellerin gerisinde kalırlar [6].

### Derin öğrenme yöntemleri

- **CNN:** O'Shea vd. [6], ham I/Q verisiyle eğitilen bir CNN'in kümülant tabanlı yöntemleri, özellikle düşük SNR'de, geçtiğini gösterdi ve RadioML 2016.10a veri setini yayımladı. Bu projedeki 1D-CNN baseline'ı bu çalışmanın karşılığıdır. ResNet [9] ve dilated conv + SE bloklu CNN'ler [10], RadioML 2018.01A'da yüksek SNR'de %98'in üzerine çıkar.
- **CNN + RNN (hibrit):** West ve O'Shea [7], CNN ile LSTM'i birleştiren CLDNN'i önerdi. Rajendran vd. [8], genlik/faz girdili LSTM'in zamansal yapıyı iyi yakaladığını gösterdi. Bu projede de genlik/faz kanalları girdiye eklenir. Güncel çalışmalarda CNN-BiLSTM-DNN [11] RadioML 2016.10a/10b'de %62,7–64,8, ICRNNA (CNN + BiLSTM + dikkat, 0,79 M parametre) [12] %63,2 ortalama doğruluk raporluyor.
- **Dikkat mekanizması ve Transformer:** ConvLSTM-Transformer [13] yüksek SNR'de %93,5'e ulaşıyor. CCLDNN [14], dikkat mekanizmasının düşük SNR'de performansı artırdığını ve RadioML 2016.10a'da 0–18 dB aralığında %80'in üzerinde ortalama doğruluk raporluyor.

### Karşılaştırma

| Çalışma | Yöntem | Veri seti | Raporlanan doğruluk | Güçlü / zayıf yön |
|---|---|---|---|---|
| Swami & Sadler [1] | Kümülant + hiyerarşik karar | Simülasyon | — (teorik analiz) | Hafif, yorumlanabilir / düşük SNR'de zayıf |
| O'Shea vd. [6] | CNN (ham I/Q) | RadioML 2016.10a | yüksek SNR'de ~%75 | Öznitelik tasarımı gerektirmez / zamansal bağlamı sınırlı |
| West & O'Shea [7] | CLDNN (CNN + LSTM) | RadioML 2016 | CNN'den daha yüksek | Yerel + zamansal öznitelik / daha fazla parametre |
| O'Shea vd. [9] | ResNet | RadioML 2018.01A | yüksek SNR'de ~%95+ | Derin ve güçlü / büyük model, uzun çerçeve (1024) |
| Harper vd. [10] | Dilated CNN + SE | RadioML 2018.01A | tepe %98,9, genel %63,7 | Durum-tekniği / genel doğruluk sınırlı |
| Zhang vd. [11] | CNN-BiLSTM-DNN | RadioML 2016.10a/10b | ortalama %62,7–64,8 | Düşük SNR'de iyi / gürültü giderme ön işlemine bağlı |
| El-Haryqy vd. [12] | CNN + BiLSTM + dikkat | RadioML 2016.10a | ortalama %63,2 | 0,79 M parametre, verimli / mutlak doğruluk sınırlı |
| Elkhatib vd. [13] | ConvLSTM-Transformer | RadioML | yüksek SNR'de %93,5 | Gürültü giderme gerektirmez / karmaşık mimari |

> Sayılar farklı veri setleri, SNR aralıkları ve veri ayrımlarıyla elde edildiği için doğrudan kıyaslanamaz [10]. Bu projenin sonuçları da sentetik veriye aittir.

### Açık sorunlar

- **Düşük SNR:** 0 dB altında doğruluk genellikle %50'nin altına düşüyor [15].
- **QAM16 ↔ QAM64 karışıklığı:** İki sınıf aynı aileden olduğu için sıkça karıştırılıyor [15]. Bu projede de en büyük hata kaynağı bu (bkz. [Hata analizi](#hata-analizi)).
- **Genelleme ve dayanıklılık:** Modellerin eğitimde görmedikleri kanal koşullarına genellemesi hâlâ çözülmemiş bir sorun [16].
- **Karıştırma:** İncelenen çalışmaların neredeyse tamamı yalnızca AWGN ve sönümleme altında test ediliyor; kasıtlı karıştırma (jamming) altındaki davranış nadiren ölçülüyor.

## Yöntem Seçimi ve Gerekçe

**Neden derin öğrenme?** Literatür [6] ve bu projedeki RF/SVM deneyleri, elle tasarlanmış özniteliklerin düşük SNR'de hızla bozulduğunu gösteriyor. Ham I/Q'dan öğrenen modeller bu aralıkta 20 puana kadar daha iyi.

**Neden CNN + BiLSTM + Self-Attention?** I/Q verisi bir **zaman serisidir** ve modülasyon iki ölçekte iz bırakır:

1. **Yerel ölçek (birkaç örnek):** Faz atlamaları, genlik seviyeleri ve darbe şekli. **1D-CNN** bu kısa desenleri kaydırmaya duyarsız şekilde yakalar [6].
2. **Sembol dizisi ölçeği (tüm çerçeve):** FSK'deki frekans geçişleri ve analog modülasyonlardaki yavaş zarf değişimi. **BiLSTM** çerçeveyi iki yönden okuyarak bu uzun bağımlılıkları modeller [7], [8].
3. **Odak:** Sönümleme veya karıştırma altında çerçevenin bazı bölümleri daha bilgilendiricidir. **Self-attention** ve attention pooling bu bölümlere ağırlık verir [12], [14]. Ayrıca demoda modelin nereye baktığını gösterir (yorumlanabilirlik).

Bu yapı literatürde en iyi sonuçları veren hibrit aileyle [11], [12] aynı yaklaşımdır. **1D-CNN baseline'ı** ise [6]'nın karşılığıdır ve BiLSTM ile dikkat katmanının gerçekten katkı sağlayıp sağlamadığını ölçmek (ablasyon) için kullanılmıştır.

**Bu projenin katkısı:** Literatürde az çalışılmış **karıştırma (jamming) dayanıklılığının** ölçülmesi, ardından karıştırıcıyla eğitimin (anti-jamming) etkisinin iki mimaride karşılaştırılması.

### Mimari ve hiperparametreler

| | CNN-BiLSTM-Attention (ana model) | 1D-CNN (baseline) |
|---|---|---|
| Girdi | 4×128: I, Q, genlik, faz | 4×128: I, Q, genlik, faz |
| Gövde | Conv(64, k7) → Conv(64, k5) → MaxPool → Conv(128, k3), her biri BN + ReLU | 4 × [Conv (64, 64, 128, 128 kanal; k = 7, 5, 3, 3) + BN + ReLU + MaxPool] |
| Ardışık katman | 2 katmanlı BiLSTM (128/yön, dropout 0,3) → 4 kafalı self-attention + artık bağlantı + LayerNorm → attention pooling | Global ortalama havuzlama (zamansal modelleme yok) |
| Sınıflandırıcı | FC 256→128, GELU, Dropout 0,5 → FC 128→11 | FC 128→128, ReLU, Dropout 0,5 → FC 128→11 |
| Parametre | 1.037.835 | 114.699 |

| Hiperparametre | Değer |
|---|---|
| Kayıp fonksiyonu | Cross-entropy, label smoothing 0,05 |
| Optimizasyon | AdamW, lr 1e-3, weight decay 1e-2 |
| Öğrenme oranı planı | Cosine annealing (lr → lr × 0,01) |
| Batch / epoch | 256 / en fazla 60 |
| Erken durdurma | val_loss 10 epoch iyileşmezse; en iyi ağırlıklar geri yüklenir |
| Gradyan kırpma | 5,0 |
| Veri artırma | Rastgele faz döndürme (eğitim kümesinde) |
| Karma hassasiyet | AMP (GPU'da) |
| Tohum | 42 |
| Donanım | Google Colab, NVIDIA T4 |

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

**Neden sentetik veri?** RadioML 2016.10a'da kanal koşulları sabittir ve karıştırıcı (jamming) içermez. Bu projenin ana sorusu karıştırmaya dayanıklılık olduğu için kanal zincirinin (sönümleme tipi, Doppler, CFO, karıştırıcı tipi ve JSR) tam kontrol edilebilmesi gerekiyordu. Sentetik veri RadioML ile aynı biçimdedir (11 sınıf, 20 SNR, 2×128 I/Q). Ayrıca kod gerçek RadioML arşivini de okuyabilir (aşağıdaki komut).

**Veri analizi ve ön işleme:**

- **Sınıf dağılımı:** Tamamen dengelidir: her (sınıf, SNR) çifti için 500 örnek, toplam 110.000 örnek.
- **Gerçekçilik:** Analog sınıflarda (AM-DSB, AM-SSB, WBFM) RadioML'deki sessiz ses kesitleri de taklit edilir. Bu, hata analizindeki AM-DSB ↔ WBFM karışıklığının kaynağıdır.
- **Ayrım:** %70 / %15 / %15 (eğitim / doğrulama / test), (sınıf × SNR) çiftine göre tabakalı. Böylece her SNR'de her sınıf, her kümede eşit temsil edilir. Test kümesi 16.501 örnektir.
- **Normalizasyon:** Her çerçeve birim ortalama güce ölçeklenir. Bu, alıcıdaki otomatik kazanç kontrolüne (AGC) karşılık gelir. Normalizasyon çerçeve başına yapıldığı ve eğitim istatistiği kullanmadığı için veri sızıntısı oluşmaz. `zscore` seçeneği de yalnız eğitim kümesinden hesaplanır.
- **Girdi öznitelikleri:** Ham I ve Q'ya genlik ve ardışık örnekler arası faz farkı kanalları eklenir (4×128). Faz farkı anlık frekansa karşılık gelir ve sabit faz kaymasından etkilenmez.
- **Veri artırma:** Eğitimde rastgele faz döndürme uygulanır. Modülasyon türü faz dönmesine karşı değişmez olduğu için etiket korunur.
- **Temizleme:** Veri üretildiği için eksik veya bozuk örnek yoktur. Gürültü, problemin parçası olduğundan bilerek korunur; ayrı bir gürültü giderme adımı uygulanmaz.
- **Tekrar üretilebilirlik:** Tüm üretim tek bir seed (42) ile yapılır; aynı seed bit bit aynı veriyi üretir.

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

## Kaynakça

[1] A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," *IEEE Trans. Commun.*, vol. 48, no. 3, pp. 416–429, 2000.

[2] O. A. Dobre, A. Abdi, Y. Bar-Ness, and W. Su, "Survey of automatic modulation classification techniques: classical approaches and new trends," *IET Commun.*, vol. 1, no. 2, pp. 137–156, 2007.

[3] E. Like, V. D. Chakravarthy, P. Ratazzi, and Z. Wu, "Signal classification in fading channels using cyclic spectral analysis," *EURASIP J. Wireless Commun. Netw.*, vol. 2009, Art. no. 879812, 2009, doi: 10.1155/2009/879812.

[4] W. Xie vd., "Deep learning in digital modulation recognition using high order cumulants," *IEEE Access*, vol. 7, 2019, doi: 10.1109/ACCESS.2019.2916833.

[5] B. Dgani and I. Cohen, "Efficient cumulant-based automatic modulation classification using machine learning," *Sensors*, vol. 24, no. 2, Art. no. 701, 2024.

[6] T. J. O'Shea, J. Corgan, and T. C. Clancy, "Convolutional radio modulation recognition networks," in *Proc. Int. Conf. Eng. Appl. Neural Netw. (EANN)*, 2016, pp. 213–226.

[7] N. E. West and T. O'Shea, "Deep architectures for modulation recognition," in *Proc. IEEE DySPAN*, 2017.

[8] S. Rajendran, W. Meert, D. Giustiniano, V. Lenders, and S. Pollin, "Deep learning models for wireless signal classification with distributed low-cost spectrum sensors," *IEEE Trans. Cogn. Commun. Netw.*, vol. 4, no. 3, pp. 433–445, 2018.

[9] T. J. O'Shea, T. Roy, and T. C. Clancy, "Over-the-air deep learning based radio signal classification," *IEEE J. Sel. Topics Signal Process.*, vol. 12, no. 1, pp. 168–179, 2018.

[10] C. A. Harper, M. A. Thornton, and E. C. Larson, "Automatic modulation classification with deep neural networks," *Electronics*, vol. 12, no. 18, Art. no. 3962, 2023.

[11] X. Zhang, Z. Luo, and W. Xiao, "CNN-BiLSTM-DNN-based modulation recognition algorithm at low SNR," *Applied Sciences*, vol. 14, no. 13, Art. no. 5879, 2024.

[12] N. El-Haryqy vd., "Improved automatic modulation recognition using deep learning with additive attention," *Results in Engineering*, 2025, doi: 10.1016/j.rineng.2025.104783.

[13] Z. Elkhatib, F. Kamalov, S. Moussa, A. Ben Mnaouer, M. C. E. Yagoub, and H. Yanikomeroglu, "Radio modulation classification optimization using combinatorial deep learning technique," *IEEE Access*, vol. 12, 2024, doi: 10.1109/ACCESS.2024.3357628.

[14] Z. He and X. Zeng, "Research on communication signal modulation recognition based on a CCLDNN," *Electronics*, vol. 13, no. 9, Art. no. 1604, 2024, doi: 10.3390/electronics13091604.

[15] O. F. Abd-Elaziz, M. Abdalla, and R. A. Elsayed, "Deep learning-based automatic modulation classification using robust CNN architecture for cognitive radio networks," *Sensors*, vol. 23, no. 23, Art. no. 9467, 2023.

[16] Q. Zheng vd., "Recent advances in automatic modulation classification technology: methods, results, and prospects," *Int. J. Intell. Syst.*, vol. 2025, Art. no. 4067323, 2025, doi: 10.1155/int/4067323.
