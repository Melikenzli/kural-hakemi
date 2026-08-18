# Kural Hakemi (çok-oyunlu)

Foundry Local üzerinde çalışan, tamamen yerel (offline) bir RAG uygulaması.
Bir oyun seçer, bir durum/soru girersin; sistem yalnızca o oyunun kural
maddeleri içinde arar ve **gerekçeli + kaynaklı** bir karar
(Geçerli / Geçersiz / Belirsiz) üretir.

Şu an dahil oyunlar: **Catan**, **UNO**

## Nasıl çalışır

```
Tarayıcı (oyun seçici + giriş kutusu)
   │  POST /ask  { query, game }
   ▼
Flask backend (app.py)
   │  1. soruyu embed et            → qwen3-embedding-0.6b
   │  2. SADECE seçilen oyunun       → cosine similarity
   │     maddeleri arasında top-5 çek
   │  3. gerekçeli karar promptu     → qwen3-4b (JSON çıktı)
   ▼
Karar kartı: Karar / Gerekçe / Dayanak maddeler / Güven
```

## Gereksinimler

- Foundry Local kurulu
- İndirilmiş modeller:
  ```
  foundry model download qwen3-4b
  foundry model download qwen3-embedding-0.6b
  ```
- Python 3.11+

## Çalıştırma

```bash
pip install -r requirements.txt
python app.py
```

Tarayıcıda: `http://127.0.0.1:5000`

## Yeni oyun eklemek

`data/` klasörüne yeni bir `.json` dosyası koy (örn. `monopoly.json`).
Her madde şu formatta:

```json
{ "id": "benzersiz-id", "oyun": "Monopoly", "topic": "Kural Başlığı", "text": "Kural metni..." }
```

Uygulamayı yeniden başlat — oyun otomatik olarak açılır menüde görünür ve
indekslenir. Kod değiştirmeye gerek yok. (`oyun` alanını yazmazsan dosya
adından türetilir.)

Arayüzdeki örnek soruları da eklemek istersen `templates/index.html`
içindeki `EXAMPLES` nesnesine oyunun adıyla bir dizi ekle.

## Nasıl geliştirilir

- **Model**: muhakeme zayıfsa `app.py` içindeki `CHAT_MODEL` değiştir (ör. qwen2.5-7b)
- **Vektör deposu**: madde sayısı artınca SQLite / Qdrant'a geç
- **Sesli soru**: Foundry Local `transcribe` ile sesli giriş
