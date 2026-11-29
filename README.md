# Sinir Ağı ile Tablo Verisi Sınıflandırma

Yalnızca NumPy kullanılarak sıfırdan yazılmış çok katmanlı algılayıcı (MLP) – Proje Raporu

## 1. Amaç ve veri seti

Bu çalışmada hazır makine öğrenmesi kütüphanesi kullanılmadan, yalnızca NumPy ile bir sinir ağı yazılmış ve tablo verisi üzerinde ikili sınıflandırma için eğitilmiştir. Grafik çizimi için matplotlib kullanılmış, model ve metrik hesapları tamamen NumPy ile yapılmıştır.

Veri seti: Banknote Authentication – UCI. Gerçek ve sahte banknot görüntülerinden dalgacık (wavelet) dönüşümü ile çıkarılan sayısal özelliklere bakarak banknotun gerçek mi sahte mi olduğu tahmin edilir.

- Örnek sayısı: 1372 (762 gerçek, 610 sahte); eksik veri yok.
- Girdi: 4 sayısal özellik (dalgacık dönüşümlü görüntünün varyansı, çarpıklığı ve basıklığı ile görüntünün entropisi).
- Hedef: 0 = gerçek banknot, 1 = sahte banknot. Sınıf dağılımı görece dengelidir (%56 – %44).

## 2. Veri hazırlama

- Veri rastgele olarak %80 eğitim (1098 örnek) ve %20 test (274 örnek) olarak ayrılmıştır. Ayrım sınıf oranlarını koruyacak şekilde (stratified) ve sabit rastgelelik tohumu (seed=42) ile yapılmıştır.
- Özellikler z-skoru ile standartlaştırılmıştır. Ortalama ve standart sapma yalnızca eğitim verisinden hesaplanıp test verisine uygulanmıştır; böylece test verisinden bilgi sızmaz.
- Test verisi eğitim sırasında kullanılmamıştır.

## 3. Model mimarisi

| Katman | Nöron sayısı | Aktivasyon | Parametre sayısı |
| --- | --- | --- | --- |
| Girdi | 4 | – | – |
| Gizli katman 1 | 16 | Sigmoid | 4·16 + 16 = 80 |
| Gizli katman 2 | 8 | Sigmoid | 16·8 + 8 = 136 |
| Çıkış | 1 | Sigmoid | 8·1 + 1 = 9 |

- İki gizli katman kullanılmıştır. Veri 4 özellikli ve küçük olduğu için bu derinlik yeterlidir; daha derin ağ gereksiz karmaşıklık getirir.
- Aktivasyon: sigmoid, σ(z) = 1/(1+e^(−z)), türevi σ(z)(1−σ(z)). Çıkış değeri 1 sınıfının olasılığı olarak yorumlanır; 0,5 eşiğiyle sınıf belirlenir.
- Kayıp fonksiyonu: MSE, L = ½·ortalama((ŷ − y)²).
- Ağırlıklar ve bias değerleri başlangıçta [−0,5; 0,5] aralığında rastgele seçilmiştir.
- Geri yayılım elle yazılmıştır. Çıkış katmanı hatası δ = (ŷ − y)·ŷ(1 − ŷ) olarak hesaplanıp katmanlara geri yayılır.

## 4. Eğitim ve hiperparametreler

Eğitim, derste gösterilen biçimde tam batch gradyan inişi ile yapılmıştır: her epoch'ta tüm eğitim örnekleri tek seferde işlenir, ağırlık artımlarının ortalaması alınır ve ağırlıklar bir kez güncellenir. Öğrenme oranı 2, epoch sayısı 2000, gizli katmanlar 16-8 olarak belirlenmiştir.

Her epoch sonunda eğitim kümesi üzerindeki MSE ve doğruluk kaydedilmiştir. Test verisi eğitim sırasında hiçbir şekilde kullanılmamıştır.

## 5. Hata grafiği

![Epoch boyunca eğitim hatası ve eğitim doğruluğu](hata-grafigi.png)

Eğitim hatası (MSE) 0,1211 değerinden 0,0018 değerine düzgün şekilde düşmüştür. Eğitim doğruluğu yaklaşık %56 ile başlamış (çoğunluk sınıfı oranı), ilk 200 epoch içinde %97 üzerine çıkmış ve son epoch'ta %99,9 olmuştur.

## 6. Test sonuçları

Test kümesi (274 örnek) üzerindeki karmaşıklık matrisi (satır: gerçek, sütun: tahmin):

|  | Tahmin: Gerçek (0) | Tahmin: Sahte (1) |
| --- | --- | --- |
| Gerçek: Gerçek (0) | 152 | 0 |
| Gerçek: Sahte (1) | 0 | 122 |

Performans metrikleri (karmaşıklık matrisinden elle hesaplanmıştır):

| Metrik | Gerçek (0) | Sahte (1) | Macro ort. |
| --- | --- | --- | --- |
| Precision | 1,0000 | 1,0000 | 1,0000 |
| Recall | 1,0000 | 1,0000 | 1,0000 |
| Jaccard | 1,0000 | 1,0000 | 1,0000 |

| Genel metrik | Değer |
| --- | --- |
| Accuracy | 1,0000 |
| Cohen's Kappa | 1,0000 |

**Kullanılan formüller (TP, FP, FN sınıf bazlıdır):**

- Accuracy = (TP toplamı) / N
- Precision = TP / (TP + FP);  Recall = TP / (TP + FN)
- Jaccard = TP / (TP + FP + FN)
- Kappa = (p_o − p_e) / (1 − p_e); p_o gözlenen uyum (accuracy), p_e rastlantısal uyumdur.

## 7. Değerlendirme

Model test verisinde %100,0 doğruluk ve 1,0000 kappa değerine ulaşmıştır; 274 test örneğinin hiçbiri yanlış sınıflandırılmamıştır. Tüm precision, recall ve jaccard değerleri 1,0000'dır.

Eğitim doğruluğu (%99,9) ile test doğruluğu birbirine çok yakındır; belirgin bir aşırı öğrenme gözlenmemiştir. Bu yüksek başarının ana sebebi, iki sınıfın bu dört özellikle büyük ölçüde ayrılabilmesidir. Öğrenme oranı ve epoch sayısı test verisine bakılarak değil, eğitim kaybı ve ders notlarındaki örnekler esas alınarak seçilmiştir. Test kümesi 274 örnek olduğundan farklı rastgele ayrımlarda bir iki örnek hata görülebilir.
