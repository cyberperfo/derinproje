# Dayanıklılık testi

Doğruluk, SNR ≥ 0 dB örnekleri üzerinden; parantez içi temiz eğitim koşuluna göre değişim (puan).
(AJ) = karıştırıcıyla eğitilmiş model (anti-jamming); diğerleri karıştırıcısız eğitildi.

| Senaryo | CNN-BiLSTM-Attention (SNR≥0) | CNN-BiLSTM-Attention (AJ) (SNR≥0) | 1D-CNN (SNR≥0) | 1D-CNN (AJ) (SNR≥0) | Fark: AJ − temel (CNN-BiLSTM-Attention) | Fark: AJ − temel (1D-CNN) |
|---|---:|---:|---:|---:|---:|---:|
| Eğitim koşulu (karıştırıcısız) | %81.2 | %80.4 | %81.3 | %79.9 | -0.8 | -1.4 |
| Yalnız AWGN (sönümlemesiz) | %86.6 (+5.4) | %85.2 (+4.8) | %86.4 (+5.1) | %84.7 (+4.8) | -1.4 | -1.6 |
| Rician (K = 4 dB) | %83.7 (+2.5) | %82.5 (+2.1) | %83.6 (+2.3) | %81.7 (+1.8) | -1.2 | -1.9 |
| Ton karıştırıcı, JSR −10 dB | %70.1 (-11.0) | %75.5 (-5.0) | %69.2 (-12.1) | %74.3 (-5.6) | +5.3 | +5.1 |
| Ton karıştırıcı, JSR 0 dB | %44.1 (-37.1) | %66.3 (-14.1) | %44.8 (-36.5) | %64.9 (-15.1) | +22.2 | +20.1 |
| Dar bant gürültü karıştırıcı, JSR −5 dB | %60.1 (-21.1) | %70.3 (-10.2) | %58.2 (-23.1) | %69.9 (-10.0) | +10.2 | +11.7 |
| 5× frekans kayması (CFO) | %78.7 (-2.5) | %76.6 (-3.9) | %79.3 (-2.0) | %78.2 (-1.7) | -2.1 | -1.1 |
| 5× Doppler (hızlı sönümleme) | %70.6 (-10.6) | %71.4 (-9.0) | %72.7 (-8.6) | %72.8 (-7.1) | +0.8 | +0.2 |
| Dar bant gürültü karıştırıcı, JSR 0 dB | %44.7 (-36.5) | %62.5 (-17.9) | %43.6 (-37.7) | %61.5 (-18.4) | +17.9 | +17.9 |
| Ton karıştırıcı, JSR +10 dB (eğitim aralığı dışı) | %17.9 (-63.3) | %46.9 (-33.5) | %17.6 (-63.7) | %49.1 (-30.8) | +29.0 | +31.5 |
| Gürültü karıştırıcı, JSR +10 dB (eğitim aralığı dışı) | %17.5 (-63.7) | %41.1 (-39.3) | %17.5 (-63.8) | %41.3 (-38.6) | +23.6 | +23.8 |
