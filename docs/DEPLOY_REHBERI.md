# 🌐 Canlı Web Yayını (Deploy) Rehberi — Herkese Açık Link Oluşturma

`http://127.0.0.1:8000` yalnızca kendi bilgisayarınızda çalışır. Projeyi **herkese açık, 7/24 çalışan ve telefon/tarayıcıdan tek tıkla açılan bir web sayfası** haline getirmek için en uygun ücretsiz platform **Hugging Face Spaces (Docker SDK — 16 GB RAM ücretsiz)** servisidir.

> Neden Render / Vercel değil? PyTorch + BERT modelleri ~1–2 GB RAM ister; Render ücretsiz planı (512 MB RAM) yetersiz kalır. Hugging Face Spaces ücretsiz **2 vCPU + 16 GB RAM** verir.

---

## 🚀 Yol 1: 7/24 Kalıcı Ücretsiz Web Sitesi (Hugging Face Spaces — Önerilen)

### Adım 1: Eğitilmiş Model Ağırlıklarını Hugging Face Hub'a Yükle (İsteğe Bağlı ama Önerilen)
*(Bu adımı yapmazsanız da site açılır ve kural + yedek QA motoruyla çalışır; yaptığınızda canlı sitede gerçek BERT QA ve NER modelleriniz çalışır!)*

1. https://huggingface.co adresinde ücretsiz hesap açın ve **Settings → Access Tokens** kısmından `Write` yetkili bir token oluşturun.
2. Terminalde giriş yapıp kendi eğittiğiniz `checkpoints/qa_legal` modelinizi yükleyin:
   ```bash
   cd /home/joulamberry/Masaüstü/hukuk_otomasyonu
   .venv/bin/python -c "from huggingface_hub import HfApi; api = HfApi(token='HF_TOKENINIZ'); api.create_repo('KULLANICI_ADINIZ/hukuk-qa-bert', exist_ok=True); api.upload_folder(folder_path='checkpoints/qa_legal', repo_id='KULLANICI_ADINIZ/hukuk-qa-bert')"
   ```
   *(Arkadaşınız da aynı şekilde `checkpoints/ner_turkish_legal` klasörünü `KULLANICI_ADINIZ/hukuk-ner-bert` olarak yükleyebilir.)*

### Adım 2: Hugging Face Space Oluştur
1. https://huggingface.co/new-space sayfasına gidin.
2. Ayarları şu şekilde seçin:
   - **Space name:** `hukuk-otomasyonu`
   - **SDK:** **Docker** → şablon olarak **Blank** seçin
   - **Hardware:** **CPU basic · 2 vCPU · 16 GB RAM · Free**
   - **Visibility:** **Public** (herkes linkle girebilsin)
3. **Create Space** butonuna basın.

### Adım 3: Kodu Space'e Gönder
Proje klasöründe Space reposunu remote olarak ekleyip gönderin (`Dockerfile` ve `.dockerignore` projede hazır!):
```bash
git remote add hf https://huggingface.co/spaces/KULLANICI_ADINIZ/hukuk-otomasyonu
git push hf main
```
*(Eğer `arayüz` dalından doğrudan test etmek isterseniz `git push hf arayüz:main` kullanabilirsiniz.)*

### Adım 4: Ortam Değişkenlerini Tanımla (Eğitilmiş Modeller İçin)
Space sayfasında **Settings → Variables and secrets → New variable**:
- `QA_MODEL_REPO` = `KULLANICI_ADINIZ/hukuk-qa-bert` *(veya hazır genel Türkçe QA için `savasy/bert-base-turkish-squad`)*
- `NER_MODEL_REPO` = `KULLANICI_ADINIZ/hukuk-ner-bert` *(NER modelini yüklediğinizde ekleyin)*
- *(Model depolarınız Private ise Secrets kısmına `HF_TOKEN` ekleyin.)*

Space 3–5 dakika içinde Docker imajını kurup **Running** durumuna geçecektir. Artık şu linki herkese atabilirsiniz:
- **Canlı Web Sayfası:** `https://KULLANICI_ADINIZ-hukuk-otomasyonu.hf.space`
- **Canlı Swagger API:** `https://KULLANICI_ADINIZ-hukuk-otomasyonu.hf.space/docs`

---

## ⚡ Yol 2: 10 Saniyede Geçici Demo Linki (Sadece Sunum / Hızlı Test İçin)
Bilgisayarınız açıkken elinizdeki yerel sunucuyu anında herkese açık bir `https://` linkine çevirmek isterseniz:
1. Birinci terminalde uygulamayı açın:
   ```bash
   .venv/bin/python -m src.api
   ```
2. İkinci terminalde Cloudflare Quick Tunnel çalıştırın (`cloudflared` kuruluysa):
   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   Terminalde çıkan `https://....trycloudflare.com` adresini kopyalayıp anında paylaşabilirsiniz (terminali kapattığınızda link kapanır).
