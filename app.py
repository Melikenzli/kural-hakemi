"""
Kural Hakemi — Foundry Local RAG (çok-oyunlu)
data/ klasöründeki her .json bir oyunun kural setidir.
Kullanıcı bir oyun seçer, bir durum/soru yazar;
sistem yalnızca o oyunun maddeleri içinde arar ve
gerekçeli + kaynaklı bir karar üretir.
"""
import os
import glob
import json
import math
import re
from flask import Flask, request, jsonify, render_template
from foundry_local_sdk import Configuration, FoundryLocalManager

# ---------- Model adları ----------
EMBEDDING_MODEL = "qwen3-embedding-0.6b"
CHAT_MODEL = "qwen3-4b"   # daha güçlü muhakeme için yükseltildi
TOP_K = 5

app = Flask(__name__)

STATE = {
    "embedding_client": None,
    "chat_client": None,
    "rules": [],
    "rule_embeddings": [],
    "games": [],
}


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def find_relevant(query_embedding, candidate_indices, top_k=TOP_K):
    scores = [(i, cosine_similarity(query_embedding, STATE["rule_embeddings"][i]))
              for i in candidate_indices]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def initialize():
    print("SDK başlatılıyor...")
    config = Configuration(app_name="kural_hakem")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    print("Embedding modeli yükleniyor...")
    emb_model = manager.catalog.get_model(EMBEDDING_MODEL)
    emb_model.download(lambda p: print(f"\r  embedding: {p:.0f}%", end="", flush=True))
    print()
    emb_model.load()
    STATE["embedding_client"] = emb_model.get_embedding_client()

    print("Sohbet modeli yükleniyor...")
    chat_model = manager.catalog.get_model(CHAT_MODEL)
    chat_model.download(lambda p: print(f"\r  chat: {p:.0f}%", end="", flush=True))
    print()
    chat_model.load()
    STATE["chat_client"] = chat_model.get_chat_client()

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    all_rules = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        for r in rules:
            r.setdefault("oyun", os.path.splitext(os.path.basename(path))[0].title())
        all_rules.extend(rules)
        print(f"  yüklendi: {os.path.basename(path)} ({len(rules)} madde)")

    STATE["rules"] = all_rules
    STATE["games"] = sorted({r["oyun"] for r in all_rules})

    texts = [f"{r['oyun']} — {r['topic']}: {r['text']}" for r in all_rules]
    print(f"Toplam {len(texts)} kural maddesi embed ediliyor...")
    resp = STATE["embedding_client"].generate_embeddings(texts)
    STATE["rule_embeddings"] = [item.embedding for item in resp.data]
    print(f"Hazır. Oyunlar: {', '.join(STATE['games'])}\n")


def build_prompt(query, game, retrieved_rules):
    context = "\n\n".join(
        f"[Madde: {r['topic']}]\n{r['text']}" for r in retrieved_rules
    )
    system_msg = (
        f"Sen bir {game} kural hakemisin. Görevin, sana verilen kural maddelerine "
        "dayanarak oyuncunun sorduğu durumun kurallara uygun olup olmadığına karar vermek.\n\n"
        "ÇOK ÖNEMLİ: Düşünme (reasoning) yapma, <think> bloğu KULLANMA. "
        "Doğrudan ve SADECE istenen JSON'u yaz, başka hiçbir metin ekleme.\n\n"
        "KURALLAR:\n"
        "- SADECE aşağıda verilen kural maddelerine dayan. Kendi bilgini ekleme.\n"
        "- Adım adım düşün: önce soruyu ilgili maddeyle karşılaştır, sonra karar ver.\n"
        "- Birden fazla madde ilgiliyse hepsini birlikte değerlendir; istisna genel kuralı ezer.\n"
        "- Maddeler soruyu net cevaplamıyorsa karar olarak 'Belirsiz' ver.\n"
        "- Yanıtını SADECE şu JSON formatında ver, başka hiçbir şey yazma:\n"
        '{\n'
        '  "karar": "Geçerli" | "Geçersiz" | "Belirsiz",\n'
        '  "aciklama": "Kısa gerekçe (2-3 cümle), sadece maddelere dayalı",\n'
        '  "dayanak": ["ilgili madde başlığı", ...],\n'
        '  "guven": "yüksek" | "orta" | "düşük"\n'
        '}\n\n'
        "ÖRNEK 1:\n"
        'Durum: "Elimde 5 kartım var, 7 attım, kart atmalı mıyım?" (Catan)\n'
        '{"karar":"Geçersiz","aciklama":"Kural yalnızca 8 veya daha fazla kartı olan '
        'oyuncunun yarısını atmasını gerektirir. 5 kart bu eşiğin altında olduğu için '
        'atman gerekmez.","dayanak":["7 Atma ve Haydut"],"guven":"yüksek"}\n\n'
        "ÖRNEK 2 (dikkat: bir kuralın KOŞULUNU tersten okuma):\n"
        'Durum: "Elimde uygun renk kart varken Wild Draw Four oynayabilir miyim?" (UNO)\n'
        '{"karar":"Geçersiz","aciklama":"Wild Draw Four yalnızca elinde üstteki kartın '
        'rengine uyan başka hiçbir kart YOKKEN oynanabilir. Elinde uygun renk kart '
        'olduğu için bu kartı oynamak kural dışıdır.","dayanak":["Wild Draw Four (+4) '
        'Kartı"],"guven":"yüksek"}\n\n'
        "ÖRNEK 3 (dikkat: 'YA DA' koşulu — tek şart yeterli):\n"
        'Durum: "Kırmızı 7 üstteyken mavi 7 oynayabilir miyim?" (UNO)\n'
        '{"karar":"Geçerli","aciklama":"UNO oyununda bir kart RENK YA DA SAYI bakımından '
        'eşleşiyorsa oynanır; ikisinin birden eşleşmesi GEREKMEZ. Mavi 7 ile kırmızı 7 '
        'aynı sayıya (7) sahip olduğu için oynanabilir; renklerinin farklı olması sorun '
        'değildir.","dayanak":["Kart Oynama Kuralı"],"guven":"yüksek"}\n\n'
        f"KURAL MADDELERİ:\n{context}"
    )
    user_msg = f"Durum/Soru: {query} /no_think"
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_decision(raw_text):
    # reasoning modellerinin <think>...</think> bloğunu at
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"```json|```", "", cleaned).strip()

    # ilk '{' ten başlayıp dengeli kapanan '}' i bul (iç içe/parantezli metinlere dayanıklı)
    def extract_balanced(s):
        start = s.find("{")
        if start == -1:
            return None
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
        return None

    candidate = extract_balanced(cleaned)
    if candidate:
        # önce düz dene
        for attempt in (candidate, candidate.replace("\n", " ")):
            try:
                data = json.loads(attempt)
                # zorunlu alanları normalize et
                return {
                    "karar": data.get("karar", "Belirsiz"),
                    "aciklama": data.get("aciklama", ""),
                    "dayanak": data.get("dayanak", []) if isinstance(data.get("dayanak"), list) else [],
                    "guven": data.get("guven", "orta"),
                }
            except json.JSONDecodeError:
                continue

    # JSON yoksa: düz metinden karar kelimesini yakalamayı dene (yedek)
    low = cleaned.lower()
    karar = None
    if "geçersiz" in low or "gecersiz" in low or "kural dışı" in low or "kural disi" in low:
        karar = "Geçersiz"
    elif "geçerli" in low or "gecerli" in low:
        karar = "Geçerli"
    if karar:
        # açıklama olarak ilk anlamlı cümleyi al
        aciklama = cleaned.strip()
        if len(aciklama) > 400:
            aciklama = aciklama[:400] + "..."
        return {
            "karar": karar,
            "aciklama": aciklama or "Karar kurallara göre belirlendi.",
            "dayanak": [],
            "guven": "orta",
        }

    return {
        "karar": "Belirsiz",
        "aciklama": "Model geçerli bir karar üretemedi, lütfen tekrar deneyin.",
        "dayanak": [],
        "guven": "düşük",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/games")
def games():
    return jsonify({"games": STATE["games"]})


@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(force=True)
        query = (data.get("query") or "").strip()
        game = (data.get("game") or "").strip()
        if not query:
            return jsonify({"error": "Boş soru"}), 400
        if game not in STATE["games"]:
            return jsonify({"error": f"Geçersiz oyun: {game}"}), 400

        q_resp = STATE["embedding_client"].generate_embedding(query)
        q_emb = q_resp.data[0].embedding

        candidate_indices = [i for i, r in enumerate(STATE["rules"]) if r["oyun"] == game]
        results = find_relevant(q_emb, candidate_indices)
        retrieved = [STATE["rules"][i] for i, _ in results]

        messages = build_prompt(query, game, retrieved)
        raw = ""
        # düşük sıcaklık = kurala daha sadık, tutarlı yanıt.
        # SDK bu parametreyi desteklemezse parametresiz devam et.
        try:
            stream = STATE["chat_client"].complete_streaming_chat(messages, temperature=0.2)
        except TypeError:
            stream = STATE["chat_client"].complete_streaming_chat(messages)
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                raw += content

        decision = parse_decision(raw)
        # TEŞHİS: modelin ham çıktısını terminale yaz
        print("\n===== HAM MODEL ÇIKTISI =====")
        print(repr(raw[:1500]))
        print("===== AYRIŞTIRILAN KARAR:", decision.get("karar"), "=====\n")
        decision["getirilen_maddeler"] = [
            {"baslik": r["topic"], "metin": r["text"]} for r in retrieved
        ]
        return jsonify(decision)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e), "tur": type(e).__name__}), 500


if __name__ == "__main__":
    initialize()
    app.run(host="127.0.0.1", port=5000, debug=False)
