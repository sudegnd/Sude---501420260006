# Şekil yorumları (otomatik üretilmiştir; sayılar results_summary.json ile aynıdır)

**fig01** — Golub verisi 47 ALL / 25 AML (%34.7 AML) içerir; GSE7186'da AML oranı %19.0'e düşer ve ALL sınıfı B-ALL (87) ile T-ALL (11) alt tiplerinin birleşimidir. Dengesizlik nedeniyle stratified bölme, class_weight ve dengeli doğruluk kullanıldı.

**fig02** — Tüm veri düzenleme adımları tek bir Pipeline içinde yalnız eğitim katında fit edilir; hiperparametreler iç 3-kat döngüde seçilir ve dış test katı yalnız bir kez, değerlendirme için kullanılır. Beş model de diske kaydedilmiş aynı 25 dış katı paylaşır.

**fig03** — Ham Golub sinyali ağır sağ kuyrukludur (çarpıklık 7.18); kırpma+log2 sonrası çarpıklık 0.54'e iner, ancak değerlerin tabanda (log2 20) yığılması dağılımı sansürlü bir karışıma çevirir. GSE7186 zaten simetrik log-oran ölçeğindedir (çarpıklık -0.011); bu nedenle ona kırpma/log2 uygulanmadı.

**fig04** — Golub'da PC1+PC2 varyansın %19.5'ini açıklar ve sınıflar kısmen örtüşür (t-SNE silhouette, perp=15: 0.14); eğitim/test örnekleri iç içedir (silhouette 0.05). GSE7186'da AML daha belirgin ayrışır (t-SNE silhouette 0.39).

**fig05** — Etikete göre seçilmiş 40 gen iki zıt ifade bloğu oluşturur; ancak seçim tüm örneklerle yapıldığından bu ayrım iyimserdir ve yalnız keşif amaçlıdır. Modellerde gen seçimi her eğitim katında yeniden yapılmıştır.

**fig06** — Golub 5×5 CV'de en yüksek ortalama dengeli doğruluk RF ile elde edildi (0.970 ± 0.046); GSE7186'da LR-EN öndedir (0.994). Kat dağılımı en geniş model Golub'da DT (referans), GSE7186'da DT (referans)'dir.

**fig07** — Golub 38/34 testinde LR-EN ROC-AUC 1.000, CV'de 0.995; azınlık sınıfı (AML) için PR-AUC Golub CV'de 0.992, GSE7186'da 0.997 olup ayrıştırma gücü eşik seçiminden bağımsız olarak yüksektir.

**fig08** — 5×5 CV'de (5 tekrar toplamı) LR-EN/SVM/RF/MLP Golub'da 23 AML→ALL ve 33 ALL→AML, GSE7186'da 10 AML→ALL ve 32 ALL→AML hatası yaptı; DT referansı tek başına sırasıyla 51 ve 26 hata ile en zayıf modeldir.

**fig09** — Golub'da LR-EN iç CV dengeli doğruluğu C=0.01 için 0.500 (aşırı ceza → yüksek bias), en iyi C=100 için 0.948'tür; lineer SVM'de C aralığındaki ortalama değişim 0.946–0.954 arasındadır.

**fig10** — k taramasında en yüksek dengeli doğruluk Golub'da LR/SVM/RF için k=250/1000/500, GSE7186'da k=100/1000/500 ile elde edildi; az sayıda gen yüksek başarım için yeterlidir.

**fig11** — LR-EN'in sıfır olmayan gen kümeleri katlar arasında ort. Jaccard 0.41 ile kısmen kararlıdır; ilk 20 genin 12'i sonvize.pdf'deki klasik Golub genleriyle örtüşür.

**fig12** — İç doğrulama kaybı eğitim kaybını yakından izler; early stopping (patience=12) iç eğrilerin Golub'da %65, GSE7186'da %73'inde 100 epoch'tan önce tetiklendi. Seçilen medyan epoch sayısı Golub'da 44, GSE7186'da 59'dir; doğrulama kaybının artmaması, güçlü düzenlileştirme (dropout + weight decay) altında belirgin ezberleme olmadığını gösterir.

**fig13** — Rastgele etiketlerde sızıntılı seçim dengeli doğruluğu 0.790'e şişirirken sızıntısız pipeline 0.536 (şans düzeyi) verir; gerçek etiketlerde ortalama fark +0.014'tür.

**fig14** — Yöntem sıralamasının iki veri seti arasındaki Spearman korelasyonu ρ=0.30 (p=0.62); 5 yöntemle test gücü düşüktür.

**fig15** — GSE7186'da dış kat başına ayar dahil süre en yüksek MLP (B1) (46.0 s), en düşük DT (referans) (0.22 s) modelindedir. Ablasyonda en büyük düşüş Golub'da 'sel_pca' (-0.013), GSE7186'da 'sel_pca' (-0.071) varyantında görüldü.
