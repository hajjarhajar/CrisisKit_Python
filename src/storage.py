import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "crisiskit.db"
DEFAULT_ITEMS = [
    ("Water", "Drinking water (3-day supply)"), ("Food", "Non-perishable food (3-day supply)"),
    ("Health & First Aid", "First aid kit"), ("Health & First Aid", "Personal medications"),
    ("Lighting & Power", "Flashlight"), ("Lighting & Power", "Extra batteries"),
    ("Lighting & Power", "Portable phone charger / power bank"), ("Communication", "Battery-powered or hand-crank radio"),
    ("Documents & Money", "Copies of important documents in a waterproof bag"), ("Documents & Money", "Emergency contact list"),
    ("Clothing & Hygiene", "Change of clothes and warm layers"), ("Clothing & Hygiene", "Personal hygiene supplies"),
    ("Tools & Supplies", "Whistle"), ("Tools & Supplies", "Manual can opener"), ("Tools & Supplies", "Cash in small bills"),
]

def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with _connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS analyses (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT NOT NULL, language TEXT NOT NULL, categories TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS checklist (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, category TEXT NOT NULL, checked INTEGER DEFAULT 0, custom INTEGER DEFAULT 0)")
        count = conn.execute("SELECT COUNT(*) FROM checklist").fetchone()[0]
        if count == 0:
            conn.executemany("INSERT INTO checklist(label,category,checked,custom) VALUES(?,?,0,0)", DEFAULT_ITEMS)

def save_analysis(message, language, categories):
    with _connect() as conn:
        conn.execute("INSERT INTO analyses(message,language,categories) VALUES(?,?,?)", (message, language, ", ".join(categories)))

def get_history():
    with _connect() as conn:
        rows = conn.execute("SELECT created_at AS Date, language AS Language, message AS Message, categories AS Categories FROM analyses ORDER BY id DESC").fetchall()
    return pd.DataFrame([dict(r) for r in rows])

def get_checklist():
    with _connect() as conn:
        rows = conn.execute("SELECT id,label,category,checked,custom FROM checklist ORDER BY id").fetchall()
    return [dict(id=r["id"], label=r["label"], category=r["category"], checked=bool(r["checked"]), custom=bool(r["custom"])) for r in rows]

def set_checklist_item(item_id, checked):
    with _connect() as conn:
        conn.execute("UPDATE checklist SET checked=? WHERE id=?", (int(checked), int(item_id)))

def add_custom_item(label, category):
    with _connect() as conn:
        conn.execute("INSERT INTO checklist(label,category,checked,custom) VALUES(?,?,0,1)", (label, category))

def delete_custom_item(item_id):
    with _connect() as conn:
        conn.execute("DELETE FROM checklist WHERE id=? AND custom=1", (int(item_id),))

def reset_checklist():
    with _connect() as conn:
        conn.execute("DELETE FROM checklist WHERE custom=1")
        conn.execute("UPDATE checklist SET checked=0")
        remaining = conn.execute("SELECT COUNT(*) FROM checklist").fetchone()[0]
        if remaining == 0:
            conn.executemany("INSERT INTO checklist(label,category,checked,custom) VALUES(?,?,0,0)", DEFAULT_ITEMS)
