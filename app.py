from pathlib import Path
import streamlit as st
import pandas as pd

from src.assistant import analyze_message, model_status
from src.content import GUIDES, HAZARDS, KIT_CATEGORIES, KIT_ITEMS, CATEGORY_INFO, LABEL_ADVICE
from src.storage import (
    init_db, get_checklist, set_checklist_item, add_custom_item,
    delete_custom_item, reset_checklist, save_analysis, get_history,
)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "crisis_model.joblib"

st.set_page_config(page_title="CrisisKit — Be prepared", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
init_db()

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#071422;--navy2:#0c2340;--navy3:#143258;--ember:#e86a17;--canvas:#f3f6fb;--ink:#122033;--muted:#64748b;--line:#e3e9f1;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--canvas)}
[data-testid="stHeader"]{background:rgba(243,246,251,.92)}
[data-testid="stToolbar"]{right:1rem}
section[data-testid="stSidebar"]{background:var(--navy);border-right:1px solid #18314e}
section[data-testid="stSidebar"] *{color:#e7edf5}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#9aacc0}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{background:transparent;border-radius:12px;padding:9px 12px;margin:3px 0;color:#cbd5e1;font-weight:600}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff12;color:white}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#ffffff18;color:white}
section[data-testid="stSidebar"] [data-testid="stRadio"] input{accent-color:var(--ember)}
.block-container{max-width:1320px;padding-top:1.35rem;padding-bottom:3rem}
h1,h2,h3,h4{font-family:'Manrope',sans-serif;color:var(--navy2);letter-spacing:-.025em}
h1{font-size:1.85rem!important;font-weight:800!important} h2{font-weight:800!important} h3{font-weight:700!important}
p{line-height:1.6}
.ck-topline{font-size:11px;font-weight:800;letter-spacing:.17em;text-transform:uppercase;color:var(--ember);margin-bottom:3px}
.ck-pagehead{display:flex;align-items:center;justify-content:space-between;gap:16px;border-bottom:1px solid var(--line);padding:0 0 16px;margin-bottom:22px}
.ck-pagehead h1{margin:0!important}
.ck-status{display:inline-flex;align-items:center;gap:7px;border:1px solid #dce7e1;background:#f0f8f3;color:#28734b;border-radius:999px;padding:6px 11px;font-size:12px;font-weight:700}
.ck-status.warn{background:#fff7ed;border-color:#fed7aa;color:#9a4c0b}
.ck-hero{background:linear-gradient(115deg,#0c2340 0%,#143258 100%);border-radius:24px;padding:34px 36px;color:white;position:relative;overflow:hidden;box-shadow:0 12px 30px #0c234018}
.ck-hero:after{content:'+';position:absolute;right:40px;top:-95px;font-size:310px;line-height:1;color:#ffffff08;font-weight:800}
.ck-hero .eyebrow{color:#ffc18f;font-size:13px;font-weight:700;letter-spacing:.03em}
.ck-hero h2{color:white!important;font-size:clamp(28px,3.2vw,42px)!important;line-height:1.12;margin:10px 0 12px!important;max-width:650px}
.ck-hero p{color:#d1dbe8;max-width:650px;margin:0;font-size:14px}
.ck-hero-stat{background:#ffffff12;border:1px solid #ffffff20;border-radius:18px;padding:18px;position:relative;z-index:1}
.ck-hero-stat .big{font-family:'Manrope';font-size:29px;font-weight:800;color:white}
.ck-hero-stat .small{font-size:12px;color:#cbd5e1}
.ck-section-title{font-family:'Manrope';font-size:18px;font-weight:800;color:var(--navy2);margin:26px 0 12px}
.ck-card{background:white;border:1px solid var(--line);border-radius:18px;padding:18px 19px;height:100%;box-shadow:0 2px 7px #0c234008}
.ck-card:hover{border-color:#f4b27e}
.ck-icon{width:42px;height:42px;border-radius:13px;background:#fff1e7;color:var(--ember);display:flex;align-items:center;justify-content:center;font-size:21px;margin-bottom:13px}
.ck-card h3{font-size:15px!important;margin:0 0 6px!important}
.ck-card p{font-size:13px;color:var(--muted);margin:0}
.ck-action{background:white;border:1px solid var(--line);border-radius:16px;padding:15px 17px;margin-bottom:10px}
.ck-action strong{color:var(--navy2);font-size:14px}.ck-action span{color:var(--muted);font-size:12px}
.ck-panel{background:white;border:1px solid var(--line);border-radius:20px;padding:22px;box-shadow:0 2px 7px #0c234008}
.ck-muted{font-size:13px;color:var(--muted)}
.ck-callout{border-radius:14px;padding:13px 16px;background:#fff7ed;border:1px solid #fed7aa;color:#8a430b;font-size:13px;line-height:1.55}
.ck-tip{background:#f7f9fc;border-left:3px solid var(--ember);border-radius:8px;padding:11px 13px;margin:7px 0;font-size:13px;color:#334155}
.ck-progress{height:9px;background:#e9eef5;border-radius:99px;overflow:hidden}.ck-progress>div{height:100%;background:linear-gradient(90deg,#e86a17,#f59b53);border-radius:99px}
.ck-chip{display:inline-block;background:#eef3f9;color:#27415f;border-radius:999px;padding:5px 10px;font-size:11px;font-weight:700;margin:2px}
.stButton>button{border-radius:11px;border:1px solid #d9e1eb;font-weight:700;min-height:42px}
.stButton>button[kind="primary"]{background:var(--ember);border-color:var(--ember);color:white}
.stButton>button[kind="primary"]:hover{background:#c6530c;border-color:#c6530c;color:white}
.stTextArea textarea,.stTextInput input,.stSelectbox div[data-baseweb="select"]{border-radius:12px!important;border-color:#d9e1eb!important}
.stProgress>div>div>div>div{background:var(--ember)}
[data-testid="stMetric"]{background:white;border:1px solid var(--line);padding:13px 16px;border-radius:15px}
[data-testid="stMetricLabel"]{color:var(--muted)}
[data-testid="stExpander"]{background:white;border:1px solid var(--line);border-radius:14px}
footer{visibility:hidden}
#MainMenu{visibility:hidden}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Sidebar / navigation
if "nav_override" in st.session_state:
    st.session_state["page_nav"] = st.session_state.pop("nav_override")
with st.sidebar:
    st.markdown("""
    <div style='display:flex;align-items:center;gap:12px;padding:13px 4px 24px'>
      <div style='width:43px;height:43px;border-radius:13px;background:#e86a17;display:flex;align-items:center;justify-content:center;font-size:22px'>🛡️</div>
      <div><div style='font-family:Manrope;font-weight:800;font-size:19px;color:white'>CrisisKit</div><div style='font-size:11px;color:#9aacc0'>Emergency preparedness</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='font-size:10px;font-weight:800;letter-spacing:.16em;color:#71869f;margin:0 0 9px 10px'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", ["Dashboard", "AI Assistant", "Survival Guide", "Emergency Kit"], label_visibility="collapsed", key="page_nav")
    st.markdown("<div style='height:1px;background:#ffffff1c;margin:22px 0'></div>", unsafe_allow_html=True)
    ready = MODEL_PATH.exists()
    ai_text = "Trained model ready" if ready else "Model not trained"
    ai_color = "#65c995" if ready else "#f4b27e"
    st.markdown(f"<div style='font-size:11px;color:#9aacc0;margin-bottom:6px'>AI SYSTEM</div><div style='display:flex;align-items:center;gap:8px;font-size:12px;color:{ai_color};font-weight:700'><span>●</span>{ai_text}</div>", unsafe_allow_html=True)
    st.markdown("<div style='position:fixed;bottom:25px;font-size:11px;line-height:1.6;color:#8295aa;max-width:205px'>Guides and checklist are stored locally on this device. Always follow official emergency instructions.</div>", unsafe_allow_html=True)

# Header shared across pages
page_titles = {"Dashboard":"Dashboard", "AI Assistant":"AI Assistant", "Survival Guide":"Survival Guide", "Emergency Kit":"Emergency Kit"}
model_ready = MODEL_PATH.exists()
status_text = "AI model ready" if model_ready else "AI model unavailable"
status_class = "" if model_ready else " warn"
st.markdown(f"<div class='ck-pagehead'><div><div class='ck-topline'>CRISISKIT / PREPAREDNESS PLATFORM</div><h1>{page_titles[page]}</h1></div><div class='ck-status{status_class}'>● &nbsp;{status_text}</div></div>", unsafe_allow_html=True)


def render_dashboard():
    checks = get_checklist()
    total = len(checks)
    done = sum(1 for x in checks if x["checked"])
    pct = int(done / total * 100) if total else 0
    left, right = st.columns([1.55, .85], gap="large")
    with left:
        st.markdown("""
        <div class='ck-hero'>
          <div class='eyebrow'>BE PREPARED. STAY INFORMED. STAY SAFE.</div>
          <h2>Your safety starts with preparation.</h2>
          <p>Practical emergency guides, a personal readiness checklist, and an AI-powered message classifier — together in one place, designed to remain useful when connectivity is limited.</p>
        </div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown(f"<div class='ck-hero-stat' style='height:100%;min-height:190px'><div class='small' style='letter-spacing:.12em;font-weight:800'>PREPAREDNESS SUMMARY</div><div class='big' style='margin-top:12px'>{pct}% ready</div><div class='ck-progress' style='margin:13px 0 10px;background:#ffffff30'><div style='width:{pct}%;background:#f39a55'></div></div><div class='small'>{done} of {total} emergency kit items completed</div><div class='small' style='margin-top:15px'>AI status: {'trained model available' if model_ready else 'training required'}</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='ck-section-title'>Emergency categories</div>", unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    for col, item in zip(cols, CATEGORY_INFO):
        with col:
            st.markdown(f"<div class='ck-card'><div class='ck-icon'>{item['icon']}</div><h3>{item['title']}</h3><p>{item['description']}</p></div>", unsafe_allow_html=True)

    st.markdown("<div class='ck-section-title'>Quick actions</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("<div class='ck-card'><div class='ck-icon'>💬</div><h3>AI Emergency Assistant</h3><p>Classify an emergency message and identify likely needs.</p></div>", unsafe_allow_html=True)
        if st.button("Open AI Assistant →", key="go_ai", use_container_width=True):
            st.session_state["nav_override"] = "AI Assistant"
            st.rerun()
    with c2:
        st.markdown("<div class='ck-card'><div class='ck-icon'>📘</div><h3>Survival Guide</h3><p>Review practical steps before, during, and after an emergency.</p></div>", unsafe_allow_html=True)
        if st.button("Open Survival Guide →", key="go_guide", use_container_width=True):
            st.session_state["nav_override"] = "Survival Guide"
            st.rerun()
    with c3:
        st.markdown("<div class='ck-card'><div class='ck-icon'>🎒</div><h3>Emergency Kit</h3><p>Track supplies and prepare a kit for your household.</p></div>", unsafe_allow_html=True)
        if st.button("Prepare your kit →", key="go_kit", use_container_width=True):
            st.session_state["nav_override"] = "Emergency Kit"
            st.rerun()

    st.markdown("<div class='ck-section-title'>Hazard cards</div>", unsafe_allow_html=True)
    hcols = st.columns(3, gap="medium")
    for col, hazard in zip(hcols, HAZARDS[:3]):
        with col:
            st.markdown(f"<div class='ck-card'><div class='ck-icon'>{hazard['icon']}</div><h3>{hazard['title']}</h3><p>{hazard['summary']}</p></div>", unsafe_allow_html=True)
    st.caption("CrisisKit provides general preparedness information. It does not provide verified real-time alerts or contact emergency services.")



def render_assistant():
    st.markdown("""
    <div class="ck-panel">
        <div class="ck-topline">CRISISKIT INTELLIGENCE</div>
        <h2 style="margin:0 0 8px">AI Emergency Assistant</h2>
        <p class="ck-muted">
            Describe the emergency. Our model identifies
            possible hazards and assistance needs.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not model_ready:
        st.warning(
            "The trained model was not found. "
            "Please run: python train_model.py"
        )
        return

    # ------------------------------------------------
    # EXAMPLES FOR TESTING
    # ------------------------------------------------

    examples = {
        "Flood": {
            "English": (
                "We are trapped in a flooded house. "
                "We have no drinking water and one person is injured."
            ),
            "Français": (
                "Nous sommes bloqués dans une maison inondée. "
                "Nous n'avons pas d'eau potable et une personne est blessée."
            )
        },
        "Fire": {
            "English": (
                "There is a fire in our building. "
                "The hallway is full of smoke and we need help."
            ),
            "Français": (
                "Il y a un incendie dans notre immeuble. "
                "Le couloir est rempli de fumée et nous avons besoin d'aide."
            )
        },
        "Earthquake": {
            "English": (
                "An earthquake damaged our house. "
                "We need shelter, water and medical assistance."
            ),
            "Français": (
                "Un séisme a endommagé notre maison. "
                "Nous avons besoin d'un abri, d'eau et d'une aide médicale."
            )
        },
        "Storm": {
            "English": (
                "A strong storm damaged our roof. "
                "We need a safe place to stay."
            ),
            "Français": (
                "Une forte tempête a endommagé notre toit. "
                "Nous avons besoin d'un endroit sûr."
            )
        }
    }

    # ------------------------------------------------
    # MESSAGE FORM
    # ------------------------------------------------

    st.markdown(
        "<div class='ck-section-title'>Describe your situation</div>",
        unsafe_allow_html=True
    )

    with st.form("analysis_form"):
        language = st.radio(
            "Message language",
            ["English", "Français"],
            horizontal=True
        )

        example_choice = st.selectbox(
            "Try a sample emergency",
            ["Write my own message"] + list(examples.keys())
        )

        default_message = ""
        if example_choice != "Write my own message":
            default_message = examples[example_choice][language]

        message = st.text_area(
            "Emergency message",
            value=default_message,
            height=140,
            placeholder=(
                "Example: We are trapped in a flooded house "
                "and we have no drinking water."
            )
        )

        with st.expander("Advanced settings"):
            threshold = st.slider(
                "Detection threshold",
                min_value=0.15,
                max_value=0.80,
                value=0.35,
                step=0.05,
                help=(
                    "Lower thresholds may detect more categories, "
                    "but can also increase false positives."
                )
            )

        submitted = st.form_submit_button(
            "Analyze emergency",
            type="primary",
            use_container_width=True
        )

    # ------------------------------------------------
    # RUN MODEL
    # ------------------------------------------------

    if submitted:
        if not message.strip():
            st.error("Please describe the emergency first.")
        else:
            try:
                with st.spinner("CrisisKit AI is analyzing your message..."):
                    result = analyze_message(
                        message,
                        language,
                        MODEL_PATH,
                        threshold
                    )

                save_analysis(
                    message,
                    language,
                    result["categories"]
                )

                st.session_state["last_analysis"] = result
                st.session_state["last_message"] = message
                st.session_state["last_language"] = language

            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                return

    # ------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------

    result = st.session_state.get("last_analysis")

    if not result:
        st.markdown("""
        <div class="ck-panel" style="margin-top:20px">
            <div class="ck-topline">HOW IT WORKS</div>
            <h3>From an emergency message to useful information</h3>
            <p class="ck-muted">
                1. Describe what is happening.<br>
                2. The model identifies possible categories.<br>
                3. CrisisKit displays related preparedness advice.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    result_language = st.session_state.get("last_language", "English")

    if result_language == "Français" and result.get("translated_text"):
        with st.expander("View English translation used by the AI"):
            st.write(result["translated_text"])

    categories = result.get("categories", [])
    scores_data = result.get("scores", [])

    # Identify hazards and needs using category names.
    hazard_words = (
        "flood", "storm", "fire", "earthquake", "cold"
    )

    need_words = (
        "water", "food", "shelter", "medical",
        "rescue"
    )

    hazards = []
    needs = []

    for category in categories:
        normalized = category.lower()

        if any(word in normalized for word in hazard_words):
            hazards.append(category)
        elif any(word in normalized for word in need_words):
            needs.append(category)

    # ------------------------------------------------
    # ANALYSIS SUMMARY
    # ------------------------------------------------

    st.markdown(
        "<div class='ck-section-title'>Analysis results</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<div class='ck-muted'>"
        f"Message analyzed: {st.session_state.get('last_message', '')}"
        f"</div>",
        unsafe_allow_html=True
    )

    m1, m2 = st.columns(2)

    with m1:
        st.metric("Possible hazards", len(hazards))

    with m2:
        st.metric("Possible assistance needs", len(needs))

    # ------------------------------------------------
    # HAZARDS AND NEEDS
    # ------------------------------------------------

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown("""
        <div class="ck-panel">
            <div class="ck-topline">HAZARD DETECTION</div>
            <h3>Possible hazards</h3>
        </div>
        """, unsafe_allow_html=True)

        if hazards:
            for category in hazards:
                st.markdown(
                    f"<div class='ck-tip'>"
                    f"⚠️ <strong>{category}</strong>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        else:
            st.info("No hazard category was detected above the threshold.")

    with col2:
        st.markdown("""
        <div class="ck-panel">
            <div class="ck-topline">ASSISTANCE DETECTION</div>
            <h3>Possible needs</h3>
        </div>
        """, unsafe_allow_html=True)

        if needs:
            for category in needs:
                st.markdown(
                    f"<div class='ck-tip'>"
                    f"🆘 <strong>{category}</strong>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        else:
            st.info("No assistance need was detected above the threshold.")

    # ------------------------------------------------
    # RECOMMENDED ACTIONS
    # ------------------------------------------------

    st.markdown(
        "<div class='ck-section-title'>Suggested preparedness actions</div>",
        unsafe_allow_html=True
    )

    all_detected = hazards + needs

    if all_detected:
        for category in all_detected:
            advice = LABEL_ADVICE.get(
                category,
                "Follow official local instructions and seek help when necessary."
            )

            st.markdown(
                f"<div class='ck-action'>"
                f"<strong>{category}</strong><br>"
                f"<span>{advice}</span>"
                f"</div>",
                unsafe_allow_html=True
            )
    else:
        st.warning(
            "No category exceeded the selected threshold. "
            "This does not mean that the situation is safe."
        )

    # ------------------------------------------------
    # MODEL SCORES
    # ------------------------------------------------

    with st.expander("View all AI prediction scores"):
        if scores_data:
            score_table = pd.DataFrame(
                scores_data,
                columns=["Category", "Score"]
            ).sort_values("Score", ascending=False)

            score_table["Score"] = score_table["Score"].map(
                lambda value: f"{value:.1%}"
            )

            st.dataframe(
                score_table,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.caption("No prediction scores are available.")

    # ------------------------------------------------
    # SAFETY NOTICE
    # ------------------------------------------------

    st.markdown("""
    <div class="ck-callout">
        <strong>Important safety notice:</strong>
        These results are predictions from an experimental NLP model.
        They are not confirmed hazards, medical assessments or emergency
        priorities. The model can make mistakes or miss important needs.
        In immediate danger, contact emergency services and follow
        official instructions.
    </div>
    """, unsafe_allow_html=True)

    # ------------------------------------------------
    # HISTORY
    # ------------------------------------------------

    with st.expander("Recent analysis history"):
        history = get_history()

        if history.empty:
            st.caption("No previous analyses.")
        else:
            st.dataframe(
                history.head(20),
                use_container_width=True,
                hide_index=True
            )

def render_guides():
    st.markdown("<div class='ck-panel'><h2 style='margin:0 0 5px'>Offline survival guide</h2><p class='ck-muted'>Practical information available locally in this application. Select a topic to review actions before, during, and after an emergency.</p></div>", unsafe_allow_html=True)
    st.write("")
    search = st.text_input("Search guide topics", placeholder="Search: flood, earthquake, power outage…")
    for guide in GUIDES:
        blob = " ".join([guide["title"], guide["summary"]] + guide["before"] + guide["during"] + guide["after"] + guide["reminders"])
        if search and search.casefold() not in blob.casefold():
            continue
        with st.expander(f"{guide['icon']}  {guide['title']} — {guide['summary']}"):
            a, b = st.columns(2, gap="large")
            with a:
                st.markdown("**BEFORE THE EMERGENCY**")
                for tip in guide["before"]: st.markdown(f"<div class='ck-tip'>{tip}</div>", unsafe_allow_html=True)
                st.markdown("**DURING THE EMERGENCY**")
                for tip in guide["during"]: st.markdown(f"<div class='ck-tip'>{tip}</div>", unsafe_allow_html=True)
            with b:
                st.markdown("**AFTER THE EMERGENCY**")
                for tip in guide["after"]: st.markdown(f"<div class='ck-tip'>{tip}</div>", unsafe_allow_html=True)
                st.markdown("**IMPORTANT REMINDERS**")
                for tip in guide["reminders"]: st.markdown(f"<div class='ck-tip'>{tip}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ck-callout'>Always follow current instructions from local authorities. These general guides do not replace official evacuation orders or professional advice.</div>", unsafe_allow_html=True)


def render_kit():
    st.markdown("<div class='ck-panel'><h2 style='margin:0 0 5px'>Build your emergency kit</h2><p class='ck-muted'>Check the supplies you already have. Your progress is saved in a local SQLite database and remains after restarting the application.</p></div>", unsafe_allow_html=True)
    items = get_checklist()
    done = sum(1 for x in items if x["checked"])
    total = len(items)
    pct = int(done / total * 100) if total else 0
    st.write("")
    st.markdown(f"<div class='ck-panel'><div style='display:flex;justify-content:space-between;align-items:center'><strong>Kit completion</strong><strong style='color:#e86a17;font-size:22px'>{pct}%</strong></div><div class='ck-progress' style='margin:12px 0'><div style='width:{pct}%'></div></div><div class='ck-muted'>{done} of {total} items ready</div></div>", unsafe_allow_html=True)
    st.write("")
    for category in KIT_CATEGORIES:
        group = [x for x in items if x["category"] == category]
        if not group: continue
        with st.expander(f"{next((c['icon'] for c in KIT_ITEMS if c['category']==category), '📦')}  {category}  ·  {sum(x['checked'] for x in group)}/{len(group)} ready", expanded=True):
            for item in group:
                new_value = st.checkbox(item["label"], value=item["checked"], key=f"kit_{item['id']}")
                if new_value != item["checked"]:
                    set_checklist_item(item["id"], new_value)
                    st.rerun()
    with st.expander("Add a custom item"):
        with st.form("custom_item_form"):
            custom_label = st.text_input("Item name", max_chars=120, placeholder="Example: spare glasses")
            custom_category = st.selectbox("Category", KIT_CATEGORIES)
            add = st.form_submit_button("Add item", type="primary")
            if add:
                if custom_label.strip():
                    add_custom_item(custom_label.strip(), custom_category)
                    st.success("Item added.")
                    st.rerun()
                else: st.error("Enter an item name.")
    if st.button("Reset checklist", type="secondary"):
        reset_checklist()
        st.rerun()

if page == "Dashboard": render_dashboard()
elif page == "AI Assistant": render_assistant()
elif page == "Survival Guide": render_guides()
else: render_kit()
