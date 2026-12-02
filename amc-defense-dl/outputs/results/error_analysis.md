# Hata Analizi ve Model Karşılaştırması

Ana model: **CNN-BiLSTM-Attention** — test kümesi: 16,501 örnek

## Model karşılaştırması (test kümesi)

| Model | Parametre | Genel doğruluk | Makro F1 | Ort. doğruluk (SNR ≥ 0 dB) | Doğruluk @ 18 dB |
|---|---:|---:|---:|---:|---:|
| CNN-BiLSTM-Attention | 1,037,835 | %55.1 | 0.536 | %81.2 | %88.5 |
| 1D-CNN | 114,699 | %54.8 | 0.543 | %81.2 | %87.5 |
| Random Forest | — (öznitelik tabanlı) | %39.4 | 0.392 | %61.7 | %76.5 |
| SVM | — (öznitelik tabanlı) | %39.1 | 0.388 | %61.6 | %76.6 |

## Sınıf bazlı F1 — CNN-BiLSTM-Attention

| Sınıf | F1 |
|---|---:|
| 8PSK | 0.519 |
| AM-DSB | 0.709 |
| AM-SSB | 0.525 |
| BPSK | 0.651 |
| CPFSK | 0.571 |
| GFSK | 0.604 |
| PAM4 | 0.668 |
| QAM16 | 0.089 |
| QAM64 | 0.441 |
| QPSK | 0.592 |
| WBFM | 0.523 |

## En çok karışan sınıflar — Düşük SNR (-10…-2 dB, doğruluk %41.6, n=4,125)

- **QAM16 → QAM64**: QAM16 örneklerinin %28.8'i (108 örnek) QAM64 olarak tahmin edildi.  
  *Neden:* İkisi de kare ızgaralı QAM; QAM16 noktaları QAM64 ızgarasının alt kümesine çok yakındır. 128 örneklik çerçeve (8 örnek/sembol) yalnızca ~16 sembol içerir: 64 noktalı takımyıldızı doldurmaya yetmez. Gürültü ve sönümleme genlik seviyelerini bulanıklaştırır; 4. derece kümülantlar da birbirine yakındır (|C42| ≈ 0.68 ve 0.62).
- **GFSK → CPFSK**: GFSK örneklerinin %23.7'i (89 örnek) CPFSK olarak tahmin edildi.  
  *Neden:* İkisi de sürekli fazlı, sabit zarflı ikili FSK'dır; GFSK yalnızca frekans geçişlerini Gauss filtresiyle yumuşatır. Gürültü bu ince geçiş farkını maskeler.
- **CPFSK → GFSK**: CPFSK örneklerinin %17.9'i (67 örnek) GFSK olarak tahmin edildi.  
  *Neden:* İkisi de sürekli fazlı, sabit zarflı ikili FSK'dır; GFSK yalnızca frekans geçişlerini Gauss filtresiyle yumuşatır. Gürültü bu ince geçiş farkını maskeler.
- **PAM4 → BPSK**: PAM4 örneklerinin %17.6'i (66 örnek) BPSK olarak tahmin edildi.  
  *Neden:* İkisi de tek boyutlu (gerçel) takımyıldızdır; rastgele faz dönmesinden sonra da bir doğru üzerinde kalırlar. Ayrım yalnızca genlik seviye sayısına (2 / 4) dayanır; gürültü bunu bulanıklaştırır.
- **WBFM → AM-DSB**: WBFM örneklerinin %16.3'i (61 örnek) AM-DSB olarak tahmin edildi.  
  *Neden:* Kaynak sinyaldeki sessiz kesitlerde AM-DSB de WBFM de saf taşıyıcıya dönüşür; bu çerçeveler fiziksel olarak ayırt edilemez. İkisi de yavaş değişen analog mesaj taşır; kısa pencerede (128 örnek) FM'in frekans sapması da sınırlı görünür. RadioML'de de bilinen bir karışıklıktır.

## En çok karışan sınıflar — Yüksek SNR (0…18 dB, doğruluk %81.2, n=8,250)

- **QAM16 → QAM64**: QAM16 örneklerinin %78.0'i (585 örnek) QAM64 olarak tahmin edildi.  
  *Neden:* İkisi de kare ızgaralı QAM; QAM16 noktaları QAM64 ızgarasının alt kümesine çok yakındır. 128 örneklik çerçeve (8 örnek/sembol) yalnızca ~16 sembol içerir: 64 noktalı takımyıldızı doldurmaya yetmez. Gürültü ve sönümleme genlik seviyelerini bulanıklaştırır; 4. derece kümülantlar da birbirine yakındır (|C42| ≈ 0.68 ve 0.62).
- **AM-DSB → WBFM**: AM-DSB örneklerinin %9.5'i (71 örnek) WBFM olarak tahmin edildi.  
  *Neden:* Kaynak sinyaldeki sessiz kesitlerde AM-DSB de WBFM de saf taşıyıcıya dönüşür; bu çerçeveler fiziksel olarak ayırt edilemez. İkisi de yavaş değişen analog mesaj taşır; kısa pencerede (128 örnek) FM'in frekans sapması da sınırlı görünür. RadioML'de de bilinen bir karışıklıktır.
- **WBFM → AM-DSB**: WBFM örneklerinin %7.5'i (56 örnek) AM-DSB olarak tahmin edildi.  
  *Neden:* Kaynak sinyaldeki sessiz kesitlerde AM-DSB de WBFM de saf taşıyıcıya dönüşür; bu çerçeveler fiziksel olarak ayırt edilemez. İkisi de yavaş değişen analog mesaj taşır; kısa pencerede (128 örnek) FM'in frekans sapması da sınırlı görünür. RadioML'de de bilinen bir karışıklıktır.
- **QAM64 → QAM16**: QAM64 örneklerinin %7.3'i (55 örnek) QAM16 olarak tahmin edildi.  
  *Neden:* İkisi de kare ızgaralı QAM; QAM16 noktaları QAM64 ızgarasının alt kümesine çok yakındır. 128 örneklik çerçeve (8 örnek/sembol) yalnızca ~16 sembol içerir: 64 noktalı takımyıldızı doldurmaya yetmez. Gürültü ve sönümleme genlik seviyelerini bulanıklaştırır; 4. derece kümülantlar da birbirine yakındır (|C42| ≈ 0.68 ve 0.62).
- **QAM16 → 8PSK**: QAM16 örneklerinin %6.7'i (50 örnek) 8PSK olarak tahmin edildi.  
  *Neden:* Yüksek SNR'de nadir görülen karışıklık; sönümleme derinliği (Rayleigh) veya CFO kaynaklı olabilir.
