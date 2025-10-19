import os
import json
import re
import shutil
from datetime import datetime

ROOT = "accounts_data"  # غيّره لو عندك اسم مختلف
INDEX_CSV = os.path.join(ROOT, "log.csv")  # مش ضروري لكن هنحاول نقرأه لو موجود

def extract_price_from_text(text):
    if not text:
        return None
    # نُحوّل أرقام عربية لإنجليزية
    tran = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    text = text.translate(tran)
    # نبحث عن أول رقم طويل كفاية
    m = re.search(r'(\d{2,8})', text.replace(',', ''))
    return int(m.group(1)) if m else None

def folder_has_price(folder_path):
    # 1) meta.json
    meta_path = os.path.join(folder_path, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as jf:
                meta = json.load(jf)
            price = meta.get("price")
            if price is None:
                return False
            # لو السعر نص، نجرّب نحلّله
            try:
                if isinstance(price, (int, float)):
                    return True
                # لو string
                price_num = extract_price_from_text(str(price))
                return price_num is not None
            except:
                return False
        except:
            return False

    # 2) info.txt
    info_path = os.path.join(folder_path, "info.txt")
    if os.path.exists(info_path):
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                txt = f.read()
            return extract_price_from_text(txt) is not None
        except:
            return False

    # 3) حاول نقرأ من index/log.csv لو موجود فيه سجل للفولدر ده
    if os.path.exists(INDEX_CSV):
        try:
            import csv
            with open(INDEX_CSV, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    # نفترض إن عمود الـ folder_path في آخر الأعمدة أو قريب
                    for cell in row:
                        if cell and os.path.normpath(cell) == os.path.normpath(folder_path):
                            # حاول إيجاد سعر في الصف كله
                            row_text = ",".join(row)
                            return extract_price_from_text(row_text) is not None
        except:
            pass

    # لو مفيش أي من الملفات أو ما فيهاش سعر → نعتبرها بلا سعر
    return False

def find_folders_without_price():
    if not os.path.exists(ROOT):
        print("مجلد الحسابات مش موجود:", ROOT)
        return []
    candidates = []
    for name in os.listdir(ROOT):
        folder = os.path.join(ROOT, name)
        if os.path.isdir(folder) and name.startswith("account_"):
            has_price = folder_has_price(folder)
            if not has_price:
                candidates.append(folder)
    return candidates

def main():
    to_remove = find_folders_without_price()
    if not to_remove:
        print("مافيش فولدرات بدون سعر — كله تمام 👍")
        return

    print("الفولدرات اللي ملوش سعر (حتتم معالجتها):")
    for p in to_remove:
        print(" -", p)
    print(f"\nالمجموع: {len(to_remove)} فولدر")

    print("\nاختر واحد من الاختيارات التالية:")
    print("  d  -> حذف نهائي (delete)")
    print("  m  -> نقل لمجلد احتياطي بدلاً من الحذف (move)")
    print("  c  -> إلغاء (cancel)")

    choice = input("اكتب حرف الخيار (d/m/c) ثم Enter: ").strip().lower()
    if choice not in ("d", "m"):
        print("ألغاء العملية. ولا حاجة حصلت.")
        return

    if choice == "m":
        dst_root = os.path.join(ROOT, f"removed_no_price_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(dst_root, exist_ok=True)

    for p in to_remove:
        try:
            if choice == "d":
                shutil.rmtree(p)
                print("تم حذف:", p)
            else:
                name = os.path.basename(p)
                dst = os.path.join(dst_root, name)
                shutil.move(p, dst)
                print("تم نقل:", p, "→", dst)
        except Exception as e:
            print("خطأ أثناء معالجة:", p, "->", e)

    print("\nانتهى. افحص الفولدر", ROOT, "دلوقتي.")

if __name__ == "__main__":
    main()
