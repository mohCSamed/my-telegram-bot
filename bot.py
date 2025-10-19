# bot.py
import os
import re
import csv
import json
import time
import threading
from datetime import datetime
from io import BytesIO

import numpy as np
from PIL import Image
import telebot

# optional components
USE_TF = False
try:
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2
    USE_TF = True
except Exception:
    USE_TF = False

USE_XGB = False
try:
    from xgboost import XGBRegressor
    USE_XGB = True
except Exception:
    USE_XGB = False

from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from joblib import dump, load

import cv2
try:
    import pytesseract
    HAVE_OCR = True
except Exception:
    HAVE_OCR = False

# ---------------- settings ----------------
TOKEN_FILE = "token.txt"
DATA_ROOT = "accounts_data"
IMAGES_DIR = os.path.join(DATA_ROOT, "images")
FACES_DIR = os.path.join(DATA_ROOT, "faces")
INDEX_CSV = os.path.join(DATA_ROOT, "data.csv")
MODEL_FILE = os.path.join(DATA_ROOT, "model.joblib")
META_FILE = os.path.join(DATA_ROOT, "meta.json")

IMG_SIZE = (224, 224)   # for MobileNetV2
FALLBACK_SIZE = (64, 64)
FACE_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

MIN_SAMPLES_TO_TRAIN = 30
RETRAIN_EVERY = 25

# keywords helpful for heuristics
KEYWORDS = ["نوادر", "نادر", "دبل", "ريت", "كوين", "كوينز", "limited", "rare", "legend"]

# ensure folders
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(DATA_ROOT, exist_ok=True)

# load token
if not os.path.exists(TOKEN_FILE):
    raise SystemExit("حط ملف token.txt فيه توكن البوت بتاعك")
with open(TOKEN_FILE, "r", encoding="utf-8") as f:
    TOKEN = f.read().strip()

bot = telebot.TeleBot(TOKEN)

# set up TF feature extractor if available
feature_model = None
preprocess_input = None
if USE_TF:
    try:
        base = mobilenet_v2.MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        feature_model = base
        preprocess_input = mobilenet_v2.preprocess_input
        print("TensorFlow MobileNetV2 enabled for feature extraction.")
    except Exception as e:
        USE_TF = False
        print("Failed to init TF model:", e)

# ---------------- helpers ----------------
def clean_text_remove_mentions(text):
    # remove @mentions completely (so their numbers are ignored)
    return re.sub(r'@\S+', '', text)

def extract_price_from_text(text):
    """
    Extracts price: ignores mentions, finds 'سعر' pattern, else last number.
    Returns int or None.
    """
    if not text:
        return None
    t = clean_text_remove_mentions(text)
    # convert Arabic digits
    trans = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    t = t.translate(trans)
    # look for explicit 'سعر' pattern
    m = re.search(r'(?i)سعر\s*[:\-\—]?\s*\[?\s*(\d{1,7})\s*\]?', t)
    if m:
        return int(m.group(1))
    # look for a number followed by ج or جنيه or symbol
    m2 = re.search(r'(\d{2,7})\s*(?:ج|جنيه|EGP|💵)?', t[::-1])  # reversed fallback won't work reliably; instead pick last found:
    all_nums = re.findall(r'(\d{2,7})', t)
    if all_nums:
        return int(all_nums[-1])
    return None

def save_account(account_id, img_paths, caption, price):
    # create account folder
    acc_folder = os.path.join(DATA_ROOT, f"account_{account_id}")
    os.makedirs(acc_folder, exist_ok=True)
    # copy thumbnails into account folder
    local_saved = []
    for i, p in enumerate(img_paths, start=1):
        dest = os.path.join(acc_folder, f"photo_{i}.jpg")
        try:
            Image.open(p).convert("RGB").save(dest)
        except Exception:
            # fallback copy raw bytes
            try:
                with open(p, "rb") as src, open(dest, "wb") as dst:
                    dst.write(src.read())
            except:
                pass
        local_saved.append(dest)
    # save meta.json
    meta = {
        "account_id": account_id,
        "saved_at": datetime.utcnow().isoformat(),
        "image_paths": local_saved,
        "caption": caption,
        "price": price
    }
    with open(os.path.join(acc_folder, "meta.json"), "w", encoding="utf-8") as jf:
        json.dump(meta, jf, ensure_ascii=False, indent=2)
    # append to index CSV
    if not os.path.exists(INDEX_CSV):
        with open(INDEX_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["account_id","timestamp","image_paths_json","caption","price"])
    with open(INDEX_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([account_id, datetime.utcnow().isoformat(), json.dumps(local_saved, ensure_ascii=False), caption, price if price is not None else ""])

def detect_faces_save(image_bytes, account_id):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_cv is None:
        return []
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(FACE_CASCADE)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30,30))
    face_paths = []
    for i, (x,y,w,h) in enumerate(faces, start=1):
        crop = img_cv[y:y+h, x:x+w]
        face_path = os.path.join(FACES_DIR, f"{account_id}_face_{i}.jpg")
        cv2.imwrite(face_path, crop)
        face_paths.append(face_path)
    if not face_paths:
        # fallback to center crop
        pil = Image.open(BytesIO(image_bytes)).convert("RGB")
        w,h = pil.size
        side = min(w,h)//2
        cx,cy = w//2, h//2
        crop = pil.crop((cx-side//2, cy-side//2, cx+side//2, cy+side//2))
        fallback_path = os.path.join(FACES_DIR, f"{account_id}_face_1.jpg")
        crop.save(fallback_path)
        face_paths.append(fallback_path)
    return face_paths

def ocr_read_text_from_image(image_path):
    if not HAVE_OCR:
        return ""
    try:
        return pytesseract.image_to_string(Image.open(image_path), lang="ara+eng")
    except Exception:
        return ""

def image_feature_vector(path):
    try:
        if USE_TF and feature_model is not None:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE)
            arr = np.array(img).astype("float32")
            arr = preprocess_input(arr)
            arr = np.expand_dims(arr, axis=0)
            emb = feature_model.predict(arr)
            return emb.flatten()
        else:
            img = Image.open(path).convert("L").resize(FALLBACK_SIZE)
            return np.array(img).flatten()/255.0
    except Exception as e:
        print("feature error:", e)
        return None

def extract_text_features(caption):
    if not caption:
        caption = ""
    c = caption.lower()
    feats = [1 if kw in c else 0 for kw in KEYWORDS]
    m = re.search(r'(\d{2,7})\s*(?:k|coins|كوين|كوينز)?', c)
    coins = int(m.group(1)) if m else 0
    feats.append(coins)
    return np.array(feats, dtype=float)

def load_labeled_dataset():
    if not os.path.exists(INDEX_CSV):
        return None, None, None
    rows = list(csv.DictReader(open(INDEX_CSV, "r", encoding="utf-8")))
    X,y,ids = [],[],[]
    for r in rows:
        price = r.get("price","")
        if price is None or price == "":
            continue
        try:
            p = float(re.sub(r'[^\d.]','', price))
        except:
            continue
        img_list = json.loads(r["image_paths_json"])
        if not img_list:
            continue
        fv = image_feature_vector(img_list[0])
        if fv is None:
            continue
        tfv = extract_text_features(r.get("caption",""))
        feat = np.concatenate([fv, tfv])
        X.append(feat); y.append(p); ids.append(r["account_id"])
    if not X:
        return None, None, None
    return np.array(X), np.array(y), ids

_model = None
_model_lock = threading.Lock()

def load_model_if_exists():
    global _model
    if os.path.exists(MODEL_FILE):
        try:
            with _model_lock:
                _model = load(MODEL_FILE)
            return True
        except Exception as e:
            print("Error loading model:", e)
            return False
    return False

def train_and_save_model(force=False):
    X,y,ids = load_labeled_dataset()
    if X is None:
        return False, "لا توجد بيانات مسعرة كافية."
    n = X.shape[0]
    if n < MIN_SAMPLES_TO_TRAIN and not force:
        return False, f"نحتاج على الأقل {MIN_SAMPLES_TO_TRAIN} أمثلة. المتوفر الآن: {n}"
    if USE_XGB:
        mdl = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05)
    else:
        mdl = Ridge(alpha=1.0)
    mdl.fit(X,y)
    dump(mdl, MODEL_FILE)
    with open(META_FILE, "w", encoding="utf-8") as jf:
        json.dump({"trained_at": datetime.utcnow().isoformat(), "n_samples": n, "model_type": "xgb" if USE_XGB else "ridge"}, jf, ensure_ascii=False, indent=2)
    load_model_if_exists()
    return True, f"تم التدريب وحفظ الموديل ({n} عينات)."

def predict_price_from_image(path, caption=""):
    if not load_model_if_exists():
        return None, "لم يتم تدريب موديل بعد."
    with _model_lock:
        try:
            fv = image_feature_vector(path)
            tfv = extract_text_features(caption)
            feat = np.concatenate([fv, tfv])
            p = _model.predict([feat])[0]
            # small rule: boost if keyword 'نوادر' etc.
            if any(k in (caption or "").lower() for k in ["نوادر","نادر","rare","limited"]):
                p *= 1.12
            return float(p), None
        except Exception as e:
            return None, str(e)

def nearest_examples(path, caption="", topk=3):
    X,y,ids = load_labeled_dataset()
    if X is None:
        return []
    fv = image_feature_vector(path)
    tfv = extract_text_features(caption)
    feat = np.concatenate([fv, tfv])
    nbrs = NearestNeighbors(n_neighbors=min(topk, X.shape[0]), metric="euclidean").fit(X)
    dists, idxs = nbrs.kneighbors([feat])
    res = []
    for dist, i in zip(dists[0], idxs[0]):
        res.append({"account_id": ids[i], "price": float(y[i]), "dist": float(dist)})
    return res

# ---------------- Pending albums handling ----------------
pending_albums = {}

# ---------------- Handlers ----------------
@bot.message_handler(commands=["start"])
def cmd_start(m):
    bot.reply_to(m, "👋 اهلا! ابعت صورة الحساب مع الكابشن اللي فيه الوصف والسعر. البوت هيحفظ، يقتلع وشوش اللاعيبة، ويحاول يتعلّم!")

@bot.message_handler(commands=["retrain"])
def cmd_retrain(m):
    bot.reply_to(m, "⏳ جاري محاولة التدريب الآن ...")
    ok,msg = train_and_save_model(force=True)
    bot.reply_to(m, msg)

@bot.message_handler(commands=["analyze"])
def cmd_analyze(m):
    # analyze last account of this user
    if not os.path.exists(INDEX_CSV):
        bot.reply_to(m, "مافيش بيانات محفوظة لحد دلوقتي.")
        return
    rows = list(csv.DictReader(open(INDEX_CSV, "r", encoding="utf-8")))
    user_id = str(m.from_user.id)
    user_rows = [r for r in rows if r["account_id"].startswith(user_id)]
    if not user_rows:
        bot.reply_to(m, "مافيش حساب محفوظ باسمك.")
        return
    last = user_rows[-1]
    caption = last.get("caption","")
    img_list = json.loads(last["image_paths_json"])
    tmp = img_list[0]
    reasons = []
    # keywords
    kws = [kw for kw in KEYWORDS if kw in (caption or "").lower()]
    if kws:
        reasons.append("كلمات مفتاحية: " + ", ".join(kws))
    # nearest examples
    near = nearest_examples(tmp, caption, topk=3)
    if near:
        reasons.append("أمثلة مشابهة: " + "; ".join([f"ID:{n['account_id']} سعر:{int(n['price'])} (dist:{n['dist']:.2f})" for n in near]))
    # OCR attempt
    ocr_text = ocr_read_text_from_image(tmp) if HAVE_OCR else ""
    if ocr_text:
        reasons.append("نص مقروء من الصورة (OCR): " + (ocr_text.strip()[:200] + "..." if len(ocr_text)>200 else ocr_text.strip()))
    if not reasons:
        reasons = ["لا توجد ملاحظات كافية — بحاجة أمثلة أكثر أو قواعد إضافية."]
    # send analysis
    bot.reply_to(m, "🔎 تحليل للحساب:\n- الوصف: {}\n- أسباب:\n • {}".format(caption, "\n • ".join(reasons)))
    # send face crops if any
    acc_id = last["account_id"]
    faces = [f for f in os.listdir(FACES_DIR) if f.startswith(acc_id)]
    for f in faces[:6]:
        try:
            with open(os.path.join(FACES_DIR, f), "rb") as fh:
                bot.send_photo(m.chat.id, fh)
        except:
            pass

@bot.message_handler(commands=["recent"])
def cmd_recent(m):
    if not os.path.exists(INDEX_CSV):
        bot.reply_to(m, "مافيش بيانات محفوظة لحد دلوقتي.")
        return
    rows = list(csv.DictReader(open(INDEX_CSV, "r", encoding="utf-8")))
    out = []
    for r in rows[-10:]:
        out.append(f"{r['account_id']} — { (r['price'] or 'غير معروف') } — {r['caption'][:40]}")
    bot.reply_to(m, "آخر الحسابات:\n" + "\n".join(out) if out else "مفيش حسابات")

@bot.message_handler(commands=["setprice"])
def cmd_setprice(m):
    parts = m.text.split()
    if len(parts) < 3:
        bot.reply_to(m, "استخدم: /setprice <account_id> <price>")
        return
    acc = parts[1].strip()
    try:
        price = int(parts[2])
    except:
        bot.reply_to(m, "اكتب رقم صالح للسعر")
        return
    # update CSV and meta.json
    if not os.path.exists(INDEX_CSV):
        bot.reply_to(m, "مافيش بيانات")
        return
    rows = list(csv.DictReader(open(INDEX_CSV, "r", encoding="utf-8")))
    updated = False
    for r in rows:
        if r["account_id"] == acc:
            r["price"] = str(price)
            # update meta.json as well
            acc_folder = os.path.join(DATA_ROOT, f"account_{acc}")
            meta_path = os.path.join(acc_folder, "meta.json")
            if os.path.exists(meta_path):
                try:
                    meta = json.load(open(meta_path, "r", encoding="utf-8"))
                    meta["price"] = price
                    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                except:
                    pass
            updated = True
            break
    if not updated:
        bot.reply_to(m, "مش لاقي account_id ده")
        return
    # write back CSV
    with open(INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["account_id","timestamp","image_paths_json","caption","price"])
        writer.writeheader()
        writer.writerows(rows)
    bot.reply_to(m, f"✅ تم تحديث السعر للحساب {acc} إلى {price}")

# handle photos (single or in media_group)
@bot.message_handler(content_types=["photo"])
def handle_photo(m):
    try:
        # if part of media group
        if m.media_group_id:
            gid = m.media_group_id
            if gid not in pending_albums:
                pending_albums[gid] = {"photos": [], "caption": m.caption or "", "user_id": m.from_user.id, "ts": time.time()}
            file_info = bot.get_file(m.photo[-1].file_id)
            b = bot.download_file(file_info.file_path)
            pending_albums[gid]["photos"].append(b)
            return
        # single
        file_info = bot.get_file(m.photo[-1].file_id)
        b = bot.download_file(file_info.file_path)
        process_incoming(m, [b], m.caption or "")
    except Exception as e:
        bot.reply_to(m, f"❌ خطأ: {e}")

def process_incoming(message_obj, photos_bytes_list, caption):
    user = message_obj.from_user
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    account_id = f"{user.id}_{timestamp}"
    saved_paths = []
    # save raw images
    for i, b in enumerate(photos_bytes_list, start=1):
        pth = os.path.join(IMAGES_DIR, f"{account_id}_{i}.jpg")
        with open(pth, "wb") as f:
            f.write(b)
        saved_paths.append(pth)
    # detect faces from first image and save
    face_paths = detect_faces_save(photos_bytes_list[0], account_id)
    # run OCR on first image (optional)
    ocr_text = ocr_read_text_from_image(saved_paths[0]) if HAVE_OCR else ""
    # extract price
    price = extract_price_from_text(caption)
    # save account row & meta
    save_account(account_id, saved_paths, caption + ("\n\nOCR_text:\n" + ocr_text if ocr_text else ""), price)
    # reply
    bot.reply_to(message_obj, f"✅ تم حفظ الحساب (ID: {account_id}). السعر: {price if price is not None else 'غير معروف'}")
    # if labeled, maybe retrain
    if price is not None:
        rows = list(csv.DictReader(open(INDEX_CSV, "r", encoding="utf-8")))
        labeled = sum(1 for r in rows if r.get("price","") not in (None,""))
        last_trained = 0
        if os.path.exists(META_FILE):
            try:
                m = json.load(open(META_FILE, "r", encoding="utf-8"))
                last_trained = m.get("n_samples",0)
            except:
                last_trained = 0
        if labeled >= MIN_SAMPLES_TO_TRAIN and (labeled - last_trained) >= RETRAIN_EVERY:
            bot.send_message(message_obj.chat.id, "🔁 كمية كافية للتدريب. جاري تدريب موديل جديد...")
            ok,msg = train_and_save_model(force=True)
            bot.send_message(message_obj.chat.id, msg)
    else:
        # try to predict if model exists
        tmp = saved_paths[0]
        pred, err = predict_price_from_image(tmp, caption)
        if pred is not None:
            bot.send_message(message_obj.chat.id, f"🔮 التقدير الحالي للسعر: {pred:.0f} جنيه")
            near = nearest_examples(tmp, caption, topk=3)
            if near:
                bot.send_message(message_obj.chat.id, "أمثلة مشابهة:\n" + "\n".join([f"ID:{n['account_id']} سعر:{int(n['price'])} (dist:{n['dist']:.2f})" for n in near]))
        else:
            bot.send_message(message_obj.chat.id, f"⚠️ لم أستطع التنبؤ الآن: {err}")

# pending albums sweeper
def sweep_pending(timeout=1.5):
    now = time.time()
    gids = [g for g,info in pending_albums.items() if now - info["ts"] > timeout]
    for gid in gids:
        info = pending_albums.pop(gid)
        fake_msg = type("M",(object,),{"from_user": type("U",(object,),{"id": info["user_id"]}), "message_id": int(time.time())})
        process_incoming(fake_msg, info["photos"], info.get("caption",""))

def sweeper_loop():
    while True:
        try:
            sweep_pending(timeout=1.5)
            time.sleep(1.0)
        except Exception:
            time.sleep(1.0)

t = threading.Thread(target=sweeper_loop, daemon=True)
t.start()

print("✅ Bot running. Commands: /start /retrain /analyze /recent /setprice")
bot.infinity_polling()
