import base64
import hashlib
import hmac
import html
import json
import math
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.config import DISEASES, MODEL_DIR
from src.data_prep import load_clean
from src.explain import explain, make_explainer, top_factors
from src.train import models_ready, train_all

st.set_page_config(page_title="Multi-Disease Risk Prediction", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------- light / dark mode
THEMES = {
    "light": {
        "scheme": "light", "page": "#F3F8FC", "panel": "#E5F0F8", "card": "#FFFFFF", "soft": "#EAF3F9",
        "select": "#DDEFF2", "line": "#D3E2EC", "field-line": "#BFD3E1",
        "text": "#24384B", "heading": "#173B5E", "muted": "#52687C",
        "accent": "#087E8B", "accent-hover": "#06636D", "accent-text": "#087E8B", "on-accent": "#FFFFFF",
        "hero": "#173B5E", "hero-sub": "#D5E6F2",
        "low-bg": "#DDF3E4", "low": "#17633A", "moderate-bg": "#FDEBCF", "moderate": "#7F4A00",
        "high-bg": "#FBDFDF", "high": "#9B1C1C", "raises": "#C8403A", "lowers": "#2A78C2",
    },
    "dark": {
        "scheme": "dark", "page": "#0E1A26", "panel": "#132433", "card": "#182C3D", "soft": "#21394D",
        "select": "#1D4A55", "line": "#2A4357", "field-line": "#3D5A70",
        "text": "#DCE7F0", "heading": "#F0F6FA", "muted": "#A3B7C7",
        "accent": "#087E8B", "accent-hover": "#0A6873", "accent-text": "#5CCBD6", "on-accent": "#FFFFFF",
        "hero": "#17486B", "hero-sub": "#D5E6F2",
        "low-bg": "#17442C", "low": "#A6E9C0", "moderate-bg": "#573A0B", "moderate": "#FFD894",
        "high-bg": "#5A2020", "high": "#FFC4C4", "raises": "#E0645D", "lowers": "#4A93D9",
    },
}

# The first visit follows the browser's theme; after that this switch decides.
if "dark_mode" not in st.session_state:
    browser_theme = getattr(getattr(st.context, "theme", None), "type", None)
    st.session_state["dark_mode"] = browser_theme == "dark"
st.toggle("🌙 Dark mode", key="dark_mode")
theme = THEMES["dark" if st.session_state["dark_mode"] else "light"]
theme_vars = " ".join(f"--{name}: {value};" for name, value in theme.items())

# ---------------------------------------------------------------- design
st.markdown("<style>:root { " + theme_vars + " }</style>", unsafe_allow_html=True)
st.markdown("""
<style>
:root, .stApp { color-scheme: var(--scheme) !important; }

/* page */
.stApp, [data-testid="stAppViewContainer"] { background: var(--page) !important; color: var(--text) !important; }
[data-testid="stHeader"] { background: var(--page) !important; }
[data-testid="stHeader"] button, [data-testid="stHeader"] span,
[data-testid="stExpandSidebarButton"] * { color: var(--heading) !important; }
.block-container { padding-top: 3.5rem; max-width: 1200px; }

/* text */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--heading) !important; }
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stWidgetLabel"] p { color: var(--text) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stImageCaption"], .stApp [data-testid="stImageCaption"] p { color: var(--muted) !important; }
.stApp [data-testid="stMarkdownContainer"] code { background: var(--panel) !important; color: var(--accent-text) !important; }

/* sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: var(--panel) !important; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line) !important; }
[data-testid="stSidebarResizeHandle"] { background-image: none !important; }
[data-testid="stSidebar"] hr { border-color: var(--line) !important; }
[data-testid="stSidebarCollapseButton"] * { color: var(--heading) !important; }

/* input boxes */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"],
.stApp [data-baseweb="select"] > div, .stApp [data-testid="stNumberInputContainer"] {
    background: var(--card) !important; border-color: var(--field-line) !important; color: var(--text) !important;
}
.stApp input { background: var(--card) !important; color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important; caret-color: var(--text) !important; }
.stApp input::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; }
.stApp [data-baseweb="select"] * { color: var(--text) !important; }
.stApp [data-testid="stNumberInputContainer"] button,
.stApp [data-baseweb="input"] button { background: var(--soft) !important; color: var(--heading) !important; }
.stApp [data-testid="InputInstructions"] { color: var(--muted) !important; }

/* dropdown list and tooltips (drawn outside .stApp) */
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="popover"] [role="listbox"] { background: var(--card) !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"],
[data-baseweb="popover"] [role="option"] * { color: var(--text) !important; }
[data-baseweb="popover"] [role="option"] { background: var(--card) !important; }
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] { background: var(--select) !important; }
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] * {
    background: var(--card) !important; color: var(--text) !important; }

/* the same parts in newer Streamlit versions, which use different HTML */
.stApp [data-testid="stTextInputRootElement"],
.stApp [data-testid="stSelectbox"] [role="group"] {
    background: var(--card) !important; border-color: var(--field-line) !important; }
.stApp [data-testid="stTextInputRootElement"]:focus-within,
.stApp [data-testid="stSelectbox"] [role="group"]:focus-within,
.stApp [data-testid="stNumberInputContainer"]:focus-within { border-color: var(--accent-text) !important; }
.stApp [data-testid="stTextInputRootElement"] button,
.stApp [data-testid="stSelectbox"] [role="group"] button { background: var(--soft) !important; }
.stApp [data-testid="stTextInputRootElement"] button *,
.stApp [data-testid="stSelectbox"] [role="group"] button,
.stApp [data-testid="stSelectbox"] [role="group"] button * { color: var(--heading) !important; }
[data-testid="stSelectboxVirtualDropdown"] { background: var(--card) !important;
    border: 1px solid var(--field-line) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color: var(--text) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
    background: var(--select) !important; }
.stApp [role="tab"] > [data-rac] { background: var(--accent-text) !important; }
.stApp [role="tablist"], .stApp [role="tablist"]::before, .stApp [role="tablist"]::after {
    border-color: var(--line) !important; }
.stApp [role="tablist"]::before, .stApp [role="tablist"]::after { background-color: var(--line) !important; }
.stApp [data-testid="stText"], .stApp [data-testid="stText"] * { color: var(--text) !important; }
.stApp [data-testid="stCaptionContainer"] { opacity: 1 !important; }
.stApp [data-testid="stTooltipIcon"] svg { color: var(--muted) !important; stroke: var(--muted) !important; }
.stApp [data-testid="stAlertContainer"] { background: var(--high-bg) !important; }
.stApp [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] * { color: var(--high) !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { box-shadow: none !important; }
[data-testid="stSelectboxVirtualDropdown"] { box-shadow: 0 4px 14px rgba(23, 59, 94, 0.18) !important; }

.stApp [data-testid="stElementToolbar"], .stApp [data-testid="stElementToolbar"] div,
.stApp [data-testid="stElementToolbar"] button { background: var(--card) !important; }
.stApp [data-testid="stElementToolbar"] * { color: var(--heading) !important; }

/* buttons */
.stApp .stButton > button, .stApp [data-testid="stFormSubmitButton"] > button {
    background: var(--accent) !important; border: none !important; border-radius: 10px;
    padding: 10px 22px; font-weight: 600;
}
.stApp .stButton > button:hover, .stApp [data-testid="stFormSubmitButton"] > button:hover {
    background: var(--accent-hover) !important; }
.stApp .stButton > button *, .stApp [data-testid="stFormSubmitButton"] > button * { color: var(--on-accent) !important; }
.stApp button:focus-visible { outline: 3px solid #7CC4CC !important; outline-offset: 2px; }

/* tabs */
.stApp [data-baseweb="tab"] p, .stApp [role="tab"] p { color: var(--muted) !important; font-weight: 600; }
.stApp [role="tab"][aria-selected="true"] p { color: var(--accent-text) !important; }
.stApp [data-baseweb="tab-highlight"] { background: var(--accent-text) !important; }
.stApp [data-baseweb="tab-border"] { background: var(--line) !important; }

/* cards */
.stApp [data-testid="stForm"] { background: var(--card) !important; border: 1px solid var(--line) !important;
    border-radius: 14px; padding: 24px; }
.stApp [data-testid="stMetric"] { background: var(--card) !important; padding: 15px; border-radius: 12px;
    border: 1px solid var(--line); }
.stApp [data-testid="stMetric"] * { color: var(--heading) !important; }
.stApp [data-testid="stImage"] img { background: white; border-radius: 12px; }

.hero { background: var(--hero); border-radius: 16px; padding: 26px 30px; margin-bottom: 18px; }
.stApp .hero h1 { color: var(--on-accent) !important; font-size: 2rem; padding: 0; margin: 0; }
.stApp [data-testid="stMarkdownContainer"] .hero p { color: var(--hero-sub) !important; margin: 6px 0 0; }
.intro ul { padding-left: 1.2rem; }
.band { display: inline-block; padding: 8px 18px; border-radius: 999px; font-weight: 700;
    font-size: 1.1rem; margin: 12px 0; }
.band-low { background: var(--low-bg); color: var(--low); }
.band-moderate { background: var(--moderate-bg); color: var(--moderate); }
.band-high { background: var(--high-bg); color: var(--high); }

/* login page */
.brand { display: flex; align-items: center; gap: 14px; margin: 0 0 18px; }
.brand img { width: 52px; height: 52px; }
.stApp .brand .name { color: var(--heading); font-size: 1.35rem; font-weight: 700; line-height: 1.2; }
.stApp .brand .sub { color: var(--muted); font-size: .92rem; }
.welcome { background: var(--hero); border-radius: 18px; padding: 32px; }
.welcome img { display: block; width: 100%; max-width: 400px; margin: 0 auto 18px; }
.stApp .welcome h1 { color: var(--on-accent) !important; font-size: 1.9rem; line-height: 1.25; padding: 0; margin: 0 0 8px; }
.stApp [data-testid="stMarkdownContainer"] .welcome p { color: var(--hero-sub) !important; margin: 0 0 18px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chips span { border: 1px solid rgba(255, 255, 255, .35); color: var(--on-accent); border-radius: 999px;
    padding: 5px 13px; font-size: .9rem; }

/* risk factor chart */
.factors { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 22px 24px; }
.factors .key { display: flex; flex-wrap: wrap; gap: 18px; color: var(--muted); font-size: .9rem; margin-bottom: 16px; }
.factors .key i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 7px; }
.factors .row { display: grid; grid-template-columns: minmax(130px, 30%) 1fr 150px; gap: 14px;
    align-items: center; padding: 8px 0; }
.factors .who { color: var(--text); font-weight: 600; line-height: 1.25; }
.factors .who small { display: block; color: var(--muted); font-weight: 400; font-size: .85rem; }
.factors .track { border-left: 1px solid var(--field-line); height: 20px; }
.factors .bar { height: 20px; min-width: 2px; border-radius: 0 4px 4px 0; }
.factors .raises { background: var(--raises); }
.factors .lowers { background: var(--lowers); }
.factors .num { color: var(--text); font-size: .92rem; white-space: nowrap; }
.mainfactor { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px 20px; }
.mainfactor .t { color: var(--muted); font-size: .9rem; }
.mainfactor .v { color: var(--heading); font-size: 1.5rem; font-weight: 700; line-height: 1.3; }
.mainfactor .d { color: var(--text); margin-top: 4px; }
@media (max-width: 640px) {
    .factors .row { grid-template-columns: 1fr auto; gap: 4px 12px; }
    .factors .track { grid-column: 1 / -1; grid-row: 2; }
}
.stApp [data-testid="stExpander"] details { background: var(--card) !important; border-color: var(--line) !important; }
.stApp [data-testid="stExpander"] summary { background: var(--card) !important; color: var(--text) !important; }
.stApp [data-testid="stExpander"] summary * { color: var(--text) !important; }

/* dark mode switch (Streamlit's own theme buttons are hidden, so there is one control) */
[data-testid="stThemeSwitcher"] { display: none !important; }
.stApp [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type { background: var(--accent) !important; }
.stApp [data-testid="stCheckbox"] p { white-space: nowrap; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- user accounts
DB_PATH = Path(__file__).resolve().parent / "users.db"
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
HASH_ROUNDS = 600_000
MIN_PASSWORD = 8
MAX_PASSWORD = 128
MAX_FAILED = 5
LOCK_SECONDS = 300


def connect():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("""CREATE TABLE IF NOT EXISTS users (
        email TEXT PRIMARY KEY,
        salt BLOB NOT NULL,
        password_hash BLOB NOT NULL,
        failed INTEGER NOT NULL DEFAULT 0,
        locked_until REAL NOT NULL DEFAULT 0)""")
    return con


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, HASH_ROUNDS)


def register_user(email, password, confirm):
    """Create an account. Returns an error message, or None on success."""
    email = email.strip().lower()
    if not EMAIL_RE.fullmatch(email):
        return "Enter a valid email address."
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        return f"Use a password of {MIN_PASSWORD} to {MAX_PASSWORD} characters."
    if password != confirm:
        return "The two passwords do not match."
    salt = secrets.token_bytes(16)
    try:
        with closing(connect()) as con, con:
            con.execute("INSERT INTO users (email, salt, password_hash) VALUES (?, ?, ?)",
                        (email, salt, hash_password(password, salt)))
    except sqlite3.IntegrityError:
        return "An account with this email already exists. Log in instead."
    return None


def login_user(email, password):
    """Check a login. Returns an error message, or None on success."""
    email = email.strip().lower()
    wrong = "Incorrect email or password."
    if len(password) > MAX_PASSWORD:
        return wrong
    with closing(connect()) as con, con:
        row = con.execute("SELECT salt, password_hash, failed, locked_until FROM users WHERE email = ?",
                          (email,)).fetchone()
        if row is None:
            return wrong
        salt, saved, failed, locked_until = row
        if time.time() < locked_until:
            return "Too many failed attempts. Try again in a few minutes."
        if hmac.compare_digest(hash_password(password, salt), saved):
            con.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE email = ?", (email,))
            return None
        if failed + 1 >= MAX_FAILED:
            con.execute("UPDATE users SET failed = 0, locked_until = ? WHERE email = ?",
                        (time.time() + LOCK_SECONDS, email))
        else:
            con.execute("UPDATE users SET failed = failed + 1 WHERE email = ?", (email,))
        return wrong


def logout():
    dark = st.session_state["dark_mode"]
    st.session_state.clear()
    st.session_state["dark_mode"] = dark  # stay in the same light/dark mode


def svg_image(svg, alt):
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{data}">'


LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<path d="M32 3 57 12v19c0 15-10 25-25 30C17 56 7 46 7 31V12z" fill="#087E8B"/>
<path d="M27 16h10v10h10v10H37v10H27V36H17V26h10z" fill="#FFFFFF"/></svg>"""

# Original drawing: a health report with a heartbeat line, a stethoscope and a medical cross.
ILLUSTRATION = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 250">
<ellipse cx="220" cy="226" rx="180" ry="12" fill="#000000" opacity=".16"/>
<rect x="112" y="24" width="168" height="200" rx="14" fill="#FFFFFF"/>
<rect x="162" y="12" width="68" height="26" rx="8" fill="#7CC4CC"/>
<rect x="132" y="56" width="128" height="66" rx="8" fill="#E5F0F8"/>
<path d="M138 92h26l8-16 13 34 12-46 11 36 6-8h40" fill="none" stroke="#C8403A" stroke-width="4"
 stroke-linecap="round" stroke-linejoin="round"/>
<g fill="#BFD3E1"><rect x="158" y="138" width="100" height="8" rx="4"/><rect x="158" y="162" width="80" height="8" rx="4"/>
<rect x="158" y="186" width="92" height="8" rx="4"/></g>
<g fill="none" stroke="#087E8B" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">
<path d="m134 142 5 5 9-10M134 166l5 5 9-10M134 190l5 5 9-10"/></g>
<g fill="none" stroke="#9FD8DE" stroke-width="8" stroke-linecap="round">
<path d="M308 44c-8 46 4 70 28 70s36-24 28-70"/><path d="M336 114v46c0 36 54 36 54 2v-8"/></g>
<circle cx="390" cy="142" r="15" fill="#FFFFFF"/><circle cx="390" cy="142" r="7" fill="#087E8B"/>
<circle cx="308" cy="42" r="6" fill="#FFFFFF"/><circle cx="364" cy="42" r="6" fill="#FFFFFF"/>
<circle cx="66" cy="172" r="40" fill="#087E8B"/><path d="M58 148h16v16h16v16H74v16H58v-16H42v-16h16z" fill="#FFFFFF"/>
</svg>"""


def auth_page():
    st.markdown(f'<div class="brand">{svg_image(LOGO, "Medical shield logo")}<div>'
                '<div class="name">Multi-Disease Risk Prediction</div>'
                '<div class="sub">Health risk screening</div></div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        names = "".join(f"<span>{html.escape(cfg['title'])}</span>" for cfg in DISEASES.values())
        picture = svg_image(ILLUSTRATION, "Health report, stethoscope and medical cross")
        st.markdown(f'<div class="welcome">{picture}<h1>Know your health risks early</h1>'
                    '<p>Enter a few health details to see your risk level and the factors behind it.</p>'
                    f'<div class="chips">{names}</div></div>', unsafe_allow_html=True)
        st.caption("Academic project. Predictions are experimental and are not a medical diagnosis.")
    with right:
        tab_login, tab_register = st.tabs(["Login", "Register"])
        with tab_login:
            with st.form("login"):
                email = st.text_input("Email", key="login_email", autocomplete="email")
                password = st.text_input("Password", type="password", key="login_password",
                                         autocomplete="current-password")
                if st.form_submit_button("Log in", type="primary"):
                    error = login_user(email, password)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = email.strip().lower()
                        st.rerun()
        with tab_register:
            with st.form("register"):
                email = st.text_input("Email", key="reg_email", autocomplete="email")
                password = st.text_input(f"Password (at least {MIN_PASSWORD} characters)",
                                         type="password", key="reg_password",
                                         autocomplete="new-password")
                confirm = st.text_input("Confirm password", type="password", key="reg_confirm",
                                        autocomplete="new-password")
                if st.form_submit_button("Create account", type="primary"):
                    error = register_user(email, password, confirm)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = email.strip().lower()
                        st.rerun()


# Nothing below this point runs until the user has logged in.
if "user" not in st.session_state:
    auth_page()
    st.stop()


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Preparing the models for this computer. This runs only once...")
def prepare_models():
    """Train again if the saved models came from other library versions."""
    if not models_ready():
        train_all()


prepare_models()


@st.cache_resource
def load_bundle(disease, model_name):
    slug = model_name.lower().replace(" ", "_")
    path = MODEL_DIR / f"{disease}__{slug}.joblib"
    if not path.exists():
        return None, None
    bundle = joblib.load(path)
    return bundle, make_explainer(bundle)


@st.cache_data
def load_best():
    p = MODEL_DIR / "best_models.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def presets(disease):
    """Typical (median) input values for healthy people and for people with the disease."""
    X, y = load_clean(disease)
    out = {}
    for label, mask in [("Typical healthy person", y == 0), ("Typical person with the disease", y == 1)]:
        med = X[mask].median()
        vals = {}
        for name, f in DISEASES[disease]["features"].items():
            v = med[name]
            if f["type"] == "choice":  # snap to the nearest allowed option
                v = min(f["options"], key=lambda c: abs(c - v))
            else:  # round to the precision shown in the form
                v = float(number_format(f["step"]) % v)
            vals[name] = v
        out[label] = vals
    return out


def number_format(step):
    decimals = max(0, -math.floor(math.log10(step)))
    return f"%.{decimals}f"


def risk_band(p):
    if p < 0.3:
        return "Low"
    if p < 0.6:
        return "Moderate"
    return "High"


def heading_case(text):
    """Capitalise each word and leave abbreviations such as CKD alone."""
    return " ".join(w[:1].upper() + w[1:] for w in text.split())


def describe_factors(expl, features, values, k=6):
    """The k factors with the most influence on this result, strongest first."""
    total = float(abs(expl.values).sum()) or 1.0
    rows = []
    by_label = {spec["label"]: name for name, spec in features.items()}
    for f in top_factors(expl, k=k):
        name = by_label.get(f["feature"], f["feature"])
        spec = features.get(name)
        if spec is None:
            label, shown = str(f["feature"]), f"{f['value']:g}"
        elif spec["type"] == "choice":
            label, shown = spec["label"], str(spec["options"][values[name]])
        else:
            label, shown = spec["label"], number_format(spec["step"]) % values[name]
        rows.append({"label": label, "value": shown, "raises": f["shap"] > 0,
                     "share": 100 * abs(f["shap"]) / total})
    return sorted(rows, key=lambda r: r["share"], reverse=True)


def factor_chart(rows):
    longest = max(r["share"] for r in rows) or 1.0
    bars = ""
    for r in rows:
        kind = "raises" if r["raises"] else "lowers"
        label, value = html.escape(r["label"]), html.escape(r["value"])
        bars += (f'<div class="row" title="{label}: {value}, {r["share"]:.1f}% of influence, {kind} risk">'
                 f'<div class="who">{label}<small>Entered: {value}</small></div>'
                 f'<div class="track"><div class="bar {kind}" style="width:{100 * r["share"] / longest:.1f}%"></div></div>'
                 f'<div class="num"><b>{r["share"]:.0f}%</b> {kind} risk</div></div>')
    return ('<div class="factors"><div class="key"><span><i class="raises"></i>Raises risk</span>'
            f'<span><i class="lowers"></i>Lowers risk</span></div>{bars}</div>')


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Disease Risk Predictor")
disease = st.sidebar.selectbox("Choose a disease", list(DISEASES),
                               format_func=lambda d: DISEASES[d]["title"])
# The model with the best cross-validated ROC-AUC for this disease is used automatically.
model_name = load_best().get(disease, "XGBoost")
st.sidebar.markdown("---")
st.sidebar.caption("Logged in as")
st.sidebar.text(st.session_state["user"])
st.sidebar.button("Log out", on_click=logout, key="logout")
st.sidebar.markdown("---")
st.sidebar.caption("Academic Project | Experimental Predictions")

cfg = DISEASES[disease]
bundle, explainer = load_bundle(disease, model_name)
if bundle is None:
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

st.markdown(f'<div class="hero"><h1>{html.escape(heading_case(cfg["title"]))} Risk Prediction</h1></div>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- predict
st.subheader("Enter patient details")
preset_name = list(presets(disease))[0]
start = presets(disease)[preset_name]
values = {}
with st.form("patient"):
    for i, (name, f) in enumerate(cfg["features"].items()):
        if i % 3 == 0:  # a new row of three, with the boxes lined up at the bottom
            cols = st.columns(3, vertical_alignment="bottom")
        col = cols[i % 3]
        if f["type"] == "number":
            values[name] = col.number_input(
                f["label"], min_value=float(f["min"]), max_value=float(f["max"]),
                value=float(start[name]), step=float(f["step"]),
                format=number_format(f["step"]), help=f.get("help"),
                key=f"{disease}_{preset_name}_{name}")
        else:
            codes = list(f["options"].keys())
            values[name] = col.selectbox(
                f["label"], codes, index=codes.index(start[name]),
                format_func=lambda c, o=f["options"]: o[c], key=f"{disease}_{preset_name}_{name}")
    submitted = st.form_submit_button("Predict risk", type="primary")

if submitted:
    st.session_state["predicted"] = (disease, model_name)
# Keep the result on screen when only the light/dark mode changes.
if st.session_state.get("predicted") == (disease, model_name):
    X = pd.DataFrame([values], columns=bundle["features"]).astype(float)
    prob = float(bundle["pipeline"].predict_proba(X)[0, 1])
    band = risk_band(prob)

    expl = explain(bundle, X, explainer)[0]
    rows = describe_factors(expl, cfg["features"], values)
    raising = [r for r in rows if r["raises"]]

    st.subheader("Result")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Risk score", f"{prob*100:.1f}%")
    with c2:
        if raising:
            main = raising[0]
            st.markdown('<div class="mainfactor"><div class="t">Main factor raising the risk</div>'
                        f'<div class="v">{html.escape(main["label"])}: {html.escape(main["value"])}</div>'
                        f'<div class="d">{main["share"]:.0f}% of the total influence on this result</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="mainfactor"><div class="t">Main factor raising the risk</div>'
                        '<div class="v">None</div><div class="d">Every factor shown lowers the risk for '
                        'these details.</div></div>', unsafe_allow_html=True)
    st.markdown(f'<span class="band band-{band.lower()}">{band} risk</span>', unsafe_allow_html=True)
    st.caption("Low: below 30%. Moderate: 30% to 60%. High: 60% or more. "
               "Read this as a relative risk score, not an exact probability.")

    st.subheader("Which factors affect this result most")
    st.markdown(factor_chart(rows), unsafe_allow_html=True)
    st.caption("Each percentage is that factor's share of the total influence on this patient's score. "
               "It shows what drove the prediction, not a medical cause.")

    with st.expander("Detailed SHAP explanation"):
        st.caption("Starts from the average prediction (bottom) and shows how each feature pushed "
                   "this patient's score up (red) or down (blue) to reach the final value (top).")
        fig = plt.figure()
        shap.plots.waterfall(expl, max_display=12, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        plt.close("all")
