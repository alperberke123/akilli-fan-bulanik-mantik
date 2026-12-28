# 🌀 Bulanık Mantık ile Sıcaklık ve Neme Dayalı Akıllı Fan Hızı Kontrolü

Bu proje, ortam **sıcaklığı (°C)** ve **bağıl nem (%)** değerlerine göre fan hızını (**%0–100**) **Mamdani Bulanık Çıkarım Yöntemi** (`scikit-fuzzy`, üçgen üyelik fonksiyonları `trimf` ve `centroid` durulaştırma) ile belirleyen ve klasik **Sabit Eşikli (Crisp)** kontrol yaklaşımıyla gerçek sensör verileri üzerinde karşılaştıran etkileşimli bir **Streamlit** uygulamasıdır.

## 👥 Proje Ekibi
- **Hüseyin Fidan** — `22118080002`
- **Alper Berke Özcan** — `22118080031`

---

## 🚀 Özellikler ve Mimari

### 1. İki Farklı Çalışma Modu (`trimf` Üyelik Fonksiyonları)
- **Mod 1 — Geniş Ortam Simülasyonu (`10–40 °C`, `%0–100` Nem):**
  - **Sıcaklık:** Soğuk `[10, 10, 22]`, Normal `[18, 24, 30]`, Sıcak `[26, 40, 40]`
  - **Nem:** Düşük `[0, 0, 45]`, Orta `[30, 50, 70]`, Yüksek `[55, 100, 100]`
  - **Sabit Eşikler:** Sıcaklık `(20.0, 28.0) °C`, Nem `(%38.0, %62.0)`
- **Mod 2 — UCI Ofis Veri Seti Modu (`18–26 °C`, `%15–45` Nem):**
  - **Sıcaklık:** Soğuk `[18, 18, 21]`, Normal `[19.5, 21.5, 23.5]`, Sıcak `[22, 26, 26]`
  - **Nem:** Düşük `[15, 15, 25]`, Orta `[20, 27, 34]`, Yüksek `[30, 45, 45]`
  - **Sabit Eşikler:** Sıcaklık `(20.2, 22.8) °C`, Nem `(%22.5, %32.0)`
- **Ortak Çıktı — Fan Hızı (`%0–100`):**
  - **Üyelik Fonksiyonları:** Yavaş `[0, 0, 45]`, Orta `[25, 50, 75]`, Hızlı `[55, 100, 100]`
  - **Durulaştırma Yöntemi:** `centroid` (ağırlık merkezi)
  - **Sabit Eşikli Kademeler:** Yavaş `%20`, Orta `%50`, Hızlı `%85`

### 2. 9 Kural Tabanı (Mamdani — `VE / min` Operatörü)

| Sıcaklık \ Nem | Düşük | Orta | Yüksek |
| :--- | :---: | :---: | :---: |
| **Soğuk** | Yavaş | Yavaş | Orta |
| **Normal** | Yavaş | Orta | Hızlı |
| **Sıcak** | Orta | Hızlı | Hızlı |

### 3. Arayüz ve canlı sunum

**Simülasyon** ekranında sıcaklık ve nemi kaydırıcılarla veya sayı kutularından değiştirin. Her modda beş hazır senaryo vardır. Sıfırla düğmesi o modun başlangıç değerlerini getirir. Pervane animasyonu fan komutunu temsil eder. Uygulama fiziksel motor devri ölçmez.

- Mod 1'de **Dört kural** seçeneği 28 °C ve %60 bağıl nemi ayarlar. İlk iki grafikte çizgilerin kesiştiği noktaları, üçüncü grafikte birleşik alanı ve ağırlık merkezini inceleyin.
- **4 etkin kural** satırını açın. K5 için Normal ve Orta derecelerinin küçüğü 0,3333 olur. Hızlı sonucunu veren K6, K8 ve K9 için en yüksek değer 0,1429 ile K8'e aittir. Birleşik alanın ağırlık merkezi %57,90 fan hızı verir. Aynı koşullarda sabit eşik komutu %85 olur.
- Sıfırla düğmesine basıp nemi %50'de tutun. Sıcaklığı 27,9 °C'den 28,0 °C'ye çıkarın. Bulanık komut %57,35'ten %57,90'a, sabit eşikli komut %50'den %85'e geçer.

**Veri analizi** ilk açılışta Mod 2'yi ve yerel `datatraining.txt` dosyasının tümünü kullanır. Bu ekranın mod seçimi simülasyondan bağımsızdır. 8.143 ölçüm arasında 8.142 geçiş vardır. En az 15 puanlık değişim sayısı bulanık kontrolde 0, sabit eşikli kontrolde 86'dır. Kayıt aralığını değiştirerek sonuçları karşılaştırabilirsiniz. Alt bölümde sensör grafiği, ham ölçümler ve iki komutu içeren CSV indirme düğmesi bulunur. Kendi dosyanız için `Temperature` ve `Humidity` sütunlarını kullanın. Tarih sütunu `date` isteğe bağlıdır.

**Kontrol yüzeyi** simülasyonun modunu kullanır. 3B grafiği döndürün, sabit eşik yüzeyini açın veya ısı haritasındaki kesikli sınırları inceleyin. Alt bölümde 3 × 3 kural tabanı, üçgen üyelik parametreleri ve sabit eşikler yer alır.

---

## 📁 Dosya Yapısı

```text
akilli-fan-bulanik-mantik/
├── app.py              # Türkçe Streamlit arayüzü
├── arayuz.css          # Yerleşim, renkler ve fan göstergesi
├── .streamlit/
│   └── config.toml     # Yerel tema ayarları
├── baslat.bat          # Windows başlatıcısı
├── fuzzy_engine.py     # Mamdani bulanık çıkarım motoru, vektörlü hesaplayıcı ve sabit eşik modeli
├── data_loader.py      # UCI Occupancy Detection (.txt/.csv) okuyucu, temizleyici ve yedek veri üretici
├── data/               # UCI Occupancy Detection veri dosyaları (datatraining.txt, datatest.txt, datatest2.txt)
├── requirements.txt    # Python paket bağımlılıkları (NumPy 1.x ve 2.x uyumlu)
├── README.md           # Proje dokümantasyonu
└── .gitignore          # Git hariç tutma kuralları
```

---

## 🛠️ Kurulum ve Çalıştırma

Arayüz Python 3.14 ve Streamlit 1.69.0 ile test edildi. İlk kurulumda paketleri indirmek için internet gerekir. Kurulum tamamlandığında simülasyon ve projeyle gelen veri dosyaları çevrimdışı çalışır. Uygulamayı proje klasöründen başlatın.

### 1. Sanal Ortam Oluşturma ve Bağımlılıkların Kurulumu

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Uygulamayı Başlatma

**Windows'ta Tek Tıkla Başlatma:**
Klasör içerisindeki `baslat.bat` dosyasına çift tıklamanız yeterlidir (gerekirse `.venv` kurulumunu da otomatik tamamlar ve tarayıcıyı açar).

**Terminal Üzerinden Başlatma:**
```bash
streamlit run app.py
```

Tarayıcınızda varsayılan olarak `http://localhost:8501` adresinde açılacaktır.

---

## 📚 Veri Seti Kaynağı
- **UCI Machine Learning Repository — Occupancy Detection Data Set:**  
  Candanedo, L. M., & Feldheim, V. (2016). *Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models.* Energy and Buildings, 112, 28–39.  
  URL: https://archive.ics.uci.edu/dataset/357/occupancy+detection
