"""Modern UEFA Champions League Streamlit predictor UI."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.badges import get_badge_url
from src.predict import load_artifacts, predict_fixture
from src.team_names import normalize

st.set_page_config(
    page_title="UCL Predictor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("models/model.joblib")
STATE_PATH = Path("models/league_state.joblib")
FIXTURES_PATH = Path("data/fixtures_2026_27_remaining.csv")

# ----------------------------- translations -----------------------------
T = {
    "en": {
        "app": "UCL Predictor", "subtitle": "Champions League outcome intelligence",
        "predictor": "MATCH PREDICTOR", "home": "HOME", "away": "AWAY",
        "select_home": "Select home team", "select_away": "Select away team",
        "predict": "🔮 Predict outcome", "home_win": "HOME WIN", "draw": "DRAW",
        "away_win": "AWAY WIN", "confidence": "Model probability",
        "form": "RECENT FORM", "rating": "ELO RATING", "points": "points",
        "details": "Model details", "remaining": "Remaining fixtures",
        "single": "Single match", "season": "2026/27 fixtures",
        "matchday": "Matchday", "fixtures": "fixtures", "vs": "VS",
        "different": "Please select two different teams.",
        "most_likely": "Highest model probability",
        "no_model": "No trained model found. Run the training commands first.",
        "no_fixtures": "Remaining fixtures file not found.",
        "dark": "Dark mode", "light": "Light mode", "language": "Language",
        "about": "ABOUT THE MODEL", "data": "710 Champions League matches",
        "features": "Elo • form • head-to-head • rolling match statistics",
        "disclaimer": "Predictions are statistical estimates, not guarantees.",
        "home_form": "Home form", "away_form": "Away form",
        "h2h": "HEAD-TO-HEAD", "h2h_record": "meetings",
        "elo_diff": "Elo advantage", "stats": "TEAM SNAPSHOT",
        "no_history": "No recent history available",
    },
    "fr": {
        "app": "Prédicteur UCL", "subtitle": "Prédiction des résultats de la Ligue des Champions",
        "predictor": "PRÉDICTEUR DE MATCH", "home": "DOMICILE", "away": "EXTÉRIEUR",
        "select_home": "Équipe à domicile", "select_away": "Équipe à l'extérieur",
        "predict": "🔮 Prédire le résultat", "home_win": "VICTOIRE DOMICILE", "draw": "NUL",
        "away_win": "VICTOIRE EXTÉRIEUR", "confidence": "Probabilité du modèle",
        "form": "FORME RÉCENTE", "rating": "CLASSEMENT ELO", "points": "points",
        "details": "Détails du modèle", "remaining": "Matchs restants",
        "single": "Match", "season": "Matchs 2026/27", "matchday": "Journée",
        "fixtures": "matchs", "vs": "VS", "different": "Sélectionnez deux équipes différentes.",
        "most_likely": "Probabilité la plus élevée", "no_model": "Modèle entraîné introuvable.",
        "no_fixtures": "Fichier des matchs restants introuvable.", "dark": "Mode sombre",
        "light": "Mode clair", "language": "Langue", "about": "À PROPOS DU MODÈLE",
        "data": "710 matchs de Ligue des Champions",
        "features": "Elo • forme • face-à-face • statistiques glissantes",
        "disclaimer": "Les prédictions sont des estimations statistiques.",
        "home_form": "Forme domicile", "away_form": "Forme extérieur",
        "h2h": "FACE-À-FACE", "h2h_record": "confrontations",
        "elo_diff": "Avantage Elo", "stats": "APERÇU DES ÉQUIPES",
        "no_history": "Pas d'historique récent",
    },
    "es": {
        "app": "Predictor UCL", "subtitle": "Inteligencia para resultados de Champions League",
        "predictor": "PREDICTOR DEL PARTIDO", "home": "LOCAL", "away": "VISITANTE",
        "select_home": "Equipo local", "select_away": "Equipo visitante",
        "predict": "🔮 Predecir resultado", "home_win": "VICTORIA LOCAL", "draw": "EMPATE",
        "away_win": "VICTORIA VISITANTE", "confidence": "Probabilidad del modelo",
        "form": "FORMA RECIENTE", "rating": "RATING ELO", "points": "puntos",
        "details": "Detalles del modelo", "remaining": "Partidos restantes",
        "single": "Partido", "season": "Partidos 2026/27", "matchday": "Jornada",
        "fixtures": "partidos", "vs": "VS", "different": "Selecciona dos equipos diferentes.",
        "most_likely": "Mayor probabilidad", "no_model": "No se encontró el modelo entrenado.",
        "no_fixtures": "No se encontró el archivo de partidos.", "dark": "Modo oscuro",
        "light": "Modo claro", "language": "Idioma", "about": "SOBRE EL MODELO",
        "data": "710 partidos de Champions League",
        "features": "Elo • forma • enfrentamientos • estadísticas móviles",
        "disclaimer": "Las predicciones son estimaciones estadísticas.",
        "home_form": "Forma local", "away_form": "Forma visitante",
        "h2h": "CARA A CARA", "h2h_record": "enfrentamientos",
        "elo_diff": "Ventaja Elo", "stats": "RESUMEN DE EQUIPOS",
        "no_history": "Sin historial reciente",
    },
    "it": {
        "app": "Pronostico UCL", "subtitle": "Intelligenza per i risultati della Champions League",
        "predictor": "PRONOSTICO PARTITA", "home": "CASA", "away": "TRASFERTA",
        "select_home": "Squadra di casa", "select_away": "Squadra ospite",
        "predict": "🔮 Prevedi risultato", "home_win": "VITTORIA CASA", "draw": "PAREGGIO",
        "away_win": "VITTORIA TRASFERTA", "confidence": "Probabilità del modello",
        "form": "FORMA RECENTE", "rating": "RATING ELO", "points": "punti",
        "details": "Dettagli modello", "remaining": "Partite rimanenti",
        "single": "Partita", "season": "Partite 2026/27", "matchday": "Giornata",
        "fixtures": "partite", "vs": "VS", "different": "Seleziona due squadre diverse.",
        "most_likely": "Probabilità più alta", "no_model": "Modello addestrato non trovato.",
        "no_fixtures": "File delle partite rimanenti non trovato.", "dark": "Modalità scura",
        "light": "Modalità chiara", "language": "Lingua", "about": "SUL MODELLO",
        "data": "710 partite di Champions League",
        "features": "Elo • forma • testa a testa • statistiche mobili",
        "disclaimer": "Le previsioni sono stime statistiche.",
        "home_form": "Forma casa", "away_form": "Forma trasferta",
        "h2h": "TESTA A TESTA", "h2h_record": "confronti",
        "elo_diff": "Vantaggio Elo", "stats": "SINTESI SQUADRE",
        "no_history": "Nessuno storico recente",
    },
    "pt": {
        "app": "Previsor UCL", "subtitle": "Inteligência para resultados da Liga dos Campeões",
        "predictor": "PREVISOR DE JOGO", "home": "CASA", "away": "FORA",
        "select_home": "Equipa da casa", "select_away": "Equipa visitante",
        "predict": "🔮 Prever resultado", "home_win": "VITÓRIA CASA", "draw": "EMPATE",
        "away_win": "VITÓRIA FORA", "confidence": "Probabilidade do modelo",
        "form": "FORMA RECENTE", "rating": "RATING ELO", "points": "pontos",
        "details": "Detalhes do modelo", "remaining": "Jogos restantes",
        "single": "Jogo", "season": "Jogos 2026/27", "matchday": "Jornada",
        "fixtures": "jogos", "vs": "VS", "different": "Escolhe duas equipas diferentes.",
        "most_likely": "Maior probabilidade", "no_model": "Modelo treinado não encontrado.",
        "no_fixtures": "Ficheiro de jogos restantes não encontrado.", "dark": "Modo escuro",
        "light": "Modo claro", "language": "Idioma", "about": "SOBRE O MODELO",
        "data": "710 jogos da Liga dos Campeões",
        "features": "Elo • forma • confronto direto • estatísticas móveis",
        "disclaimer": "As previsões são estimativas estatísticas.",
        "home_form": "Forma casa", "away_form": "Forma fora",
        "h2h": "CONFRONTO DIRETO", "h2h_record": "confrontos",
        "elo_diff": "Vantagem Elo", "stats": "RESUMO DAS EQUIPAS",
        "no_history": "Sem histórico recente",
    },
}

LANGS = {"🇬🇧 English": "en", "🇫🇷 Français": "fr", "🇪🇸 Español": "es",
         "🇮🇹 Italiano": "it", "🇵🇹 Português": "pt"}

if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "dark" not in st.session_state:
    st.session_state.dark = True

# ------------------------------- styling -------------------------------
dark = st.session_state.dark
bg = "#070D1F" if dark else "#F5F7FC"
surface = "#0D1730" if dark else "#FFFFFF"
surface2 = "#111F3F" if dark else "#EEF2FA"
text = "#F7F9FF" if dark else "#10172A"
muted = "#9BA8C7" if dark else "#68738A"
border = "#1D2B4D" if dark else "#DCE3F0"
blue = "#1769FF"
blue2 = "#4C8DFF"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
.stApp {{ background: {bg}; color: {text}; font-family: Inter, sans-serif; }}
/* Streamlit's own theme CSS variables - several native widgets (select
   boxes, inputs, buttons) read colors from these instead of inheriting
   from .stApp, which is why the dark/light toggle above didn't reach them
   without this. */
:root, .stApp {{
    --primary-color: {blue};
    --background-color: {bg};
    --secondary-background-color: {surface2};
    --text-color: {text};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {surface}; border-right: 1px solid {border}; }}
[data-testid="stSidebar"] * {{ color: {text}; }}
/* Widget labels, e.g. "Select home team" / "Select away team" / the
   language dropdown's own label - these are rendered by Streamlit with
   their own color, not inherited from .stApp. */
[data-testid="stWidgetLabel"] p {{ color: {text} !important; }}
/* The select box: background on EVERY nested div, not just the direct
   child - BaseWeb renders a different, deeper DOM structure once you
   click into the box to type/search than it does when closed, and a
   shallow `> div` selector only caught the closed state. That's why team
   dropdowns looked fine (shown closed) but the language box looked broken
   (shown mid-click, still showing its unstyled white background with
   near-white text on top of it - invisible, not just low contrast). */
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] div {{
    background: {surface2} !important;
    border-color: {border} !important;
}}
div[data-baseweb="select"] input {{
    color: {text} !important;
    background: transparent !important;
}}
div[data-baseweb="select"] * {{ color: {text} !important; }}
/* The dropdown menu that pops open - BaseWeb renders this as a portal, so
   it needs its own explicit theming or it stays stuck in a plain
   light/white style no matter what .stApp says (this is the stray "light
   mode banner" that flashes open). */
div[data-baseweb="popover"] div[data-baseweb="menu"] {{
    background: {surface} !important;
    border: 1px solid {border} !important;
}}
li[role="option"] {{ background: {surface} !important; color: {text} !important; }}
li[role="option"]:hover, li[aria-selected="true"] {{ background: {surface2} !important; }}
/* Buttons: the dark/light toggle is a default (non-"primary") button,
   which wasn't covered before - it inherited Streamlit's default white
   button chrome with our forced-white text on top, i.e. invisible text on
   a white button. */
div.stButton > button {{
    background: {surface2} !important;
    color: {text} !important;
    border: 1px solid {border} !important;
}}
div.stButton > button[kind="primary"] {{
    background: {blue} !important;
    color: #FFFFFF !important;
    border: 0;
}}
.block-container {{ max-width: 1400px; padding-top: 2rem; padding-bottom: 3rem; }}
h1,h2,h3,p,span,label {{ font-family: Inter, sans-serif; }}
h1 {{ letter-spacing: -1.5px; }}
.hero {{ background: linear-gradient(135deg, {surface} 0%, {surface2} 100%);
         border:1px solid {border}; border-radius:24px; padding:26px 30px;
         margin-bottom:22px; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; width:260px; height:260px; right:-80px; top:-110px;
               border-radius:50%; background:rgba(23,105,255,.16); }}
.eyebrow {{ color:{blue2}; font-size:12px; font-weight:800; letter-spacing:2px; }}
.hero-title {{ color:{text}; font-size:40px; font-weight:900; margin:3px 0; }}
.hero-sub {{ color:{muted}; font-size:15px; }}
.card {{ background:{surface}; border:1px solid {border}; border-radius:20px; padding:20px; }}
.team-card {{ background:{surface}; border:1px solid {border}; border-radius:22px; padding:26px 18px;
              text-align:center; min-height:210px; display:flex; flex-direction:column;
              justify-content:center; }}
.team-role {{ color:{blue2}; font-size:11px; font-weight:800; letter-spacing:1.5px; }}
.team-name {{ color:{text}; font-size:22px; font-weight:800; margin-top:10px; }}
.vs {{ text-align:center; color:{muted}; font-size:13px; font-weight:800; padding-top:85px; }}
.result-card {{ background:{surface}; border:1px solid {border}; border-radius:20px;
                padding:22px; text-align:center; }}
.prob {{ font-size:34px; font-weight:900; color:{text}; }}
.prob-label {{ font-size:11px; font-weight:800; letter-spacing:1px; color:{muted}; }}
.progress {{ height:7px; background:{surface2}; border-radius:99px; overflow:hidden; margin-top:12px; }}
.progress > div {{ height:100%; background:linear-gradient(90deg,{blue},{blue2}); border-radius:99px; }}
.section-title {{ color:{text}; font-size:13px; font-weight:900; letter-spacing:1.5px; margin:20px 0 10px; }}
.form-pill {{ display:inline-flex; width:29px; height:29px; border-radius:50%; align-items:center;
              justify-content:center; margin-right:5px; font-size:11px; font-weight:900; }}
.win {{ background:#173F2A; color:#58D68D; }} .draw {{ background:#3A3319; color:#F2C94C; }}
.loss {{ background:#401E27; color:#FF758F; }}
.metric-box {{ background:{surface2}; border-radius:14px; padding:14px; }}
.metric-value {{ font-size:22px; font-weight:900; color:{text}; }}
.metric-label {{ font-size:10px; color:{muted}; font-weight:800; letter-spacing:1px; }}
.fixture {{ background:{surface}; border:1px solid {border}; border-radius:15px; padding:14px 18px; margin:8px 0; }}
div.stButton > button[kind="primary"] {{ background:{blue}; border:0; border-radius:13px; height:48px;
                                         font-weight:800; }}
button {{ border-radius:12px !important; }}
[data-testid="stMetric"] {{ background:{surface}; border:1px solid {border}; padding:14px; border-radius:14px; }}
hr {{ border-color:{border}; }}
.small {{ color:{muted}; font-size:12px; }}
</style>
""", unsafe_allow_html=True)

# ------------------------------- helpers -------------------------------
@st.cache_resource
def load_model():
    return load_artifacts()

@st.cache_data(show_spinner=False)
def cached_badge(team):
    return get_badge_url(team)

def tr(key):
    return T[st.session_state.lang].get(key, T["en"].get(key, key))

def form_html(team, state):
    vals = list(state.form[team])
    if not vals:
        return f'<span class="small">{tr("no_history")}</span>'
    out = ""
    for pts in vals[-5:]:
        if pts == 3:
            out += '<span class="form-pill win">W</span>'
        elif pts == 1:
            out += '<span class="form-pill draw">D</span>'
        else:
            out += '<span class="form-pill loss">L</span>'
    return out

def team_card(team, role, state):
    url = cached_badge(team)
    img = f'<img src="{url}" style="width:78px;height:78px;object-fit:contain;">' if url else '<div style="font-size:58px">⚽</div>'
    st.markdown(
        f'<div class="team-card"><div class="team-role">{role}</div>{img}'
        f'<div class="team-name">{team}</div></div>',
        unsafe_allow_html=True,
    )

def probability_card(label, emoji, value):
    pct = value * 100
    st.markdown(
        f'<div class="result-card"><div style="font-size:22px">{emoji}</div>'
        f'<div class="prob">{pct:.0f}%</div><div class="prob-label">{label}</div>'
        f'<div class="progress"><div style="width:{pct:.1f}%"></div></div></div>',
        unsafe_allow_html=True,
    )

# ------------------------------- sidebar -------------------------------
with st.sidebar:
    st.markdown("## 🏆 UCL")
    st.caption("MATCH INTELLIGENCE")
    # A plain radio instead of a selectbox: no searchable/typeable text box
    # to accidentally click into (the thing that was disliked), and its
    # DOM is much simpler so it doesn't hit the same BaseWeb
    # dark-mode-contrast issue as the select dropdown does.
    # key is fixed (not derived from the translated label) on purpose: the
    # label itself changes text every time the language changes (tr("language")
    # is "Language"/"Langue"/"Idioma"/...). Without a stable key, Streamlit
    # treats a relabeled widget as a brand-new one on each rerun and resets
    # its selection - which is what caused the "select twice" bug.
    #
    # on_change (rather than reading the return value and assigning after)
    # matters here specifically: tr("language") - the widget's own label -
    # is evaluated using st.session_state.lang the instant st.radio() is
    # called, i.e. BEFORE whatever this click just selected is saved. An
    # on_change callback runs first, ahead of that line, so by the time the
    # label is computed it already reflects the new language. Without this,
    # the label is always one click behind the actual selection (you select
    # French and it still briefly reads "Idioma", left over from Spanish).
    def _on_lang_change():
        st.session_state.lang = LANGS[st.session_state.lang_radio]

    st.radio(tr("language"), list(LANGS.keys()),
             index=list(LANGS.values()).index(st.session_state.lang),
             key="lang_radio", on_change=_on_lang_change)

    # Label/icon describe the mode you'll SWITCH TO (not the current one):
    # while in dark mode, the button should read "Light mode" with a sun
    # (click this to go light), not "Dark mode" with a sun (confusing -
    # looked like it was announcing the current mode with the wrong icon).
    mode_label = tr("light") if dark else tr("dark")
    icon = "☀️" if dark else "🌙"
    if st.button(f"{icon} {mode_label}", use_container_width=True):
        st.session_state.dark = not st.session_state.dark
        st.rerun()

    st.divider()
    st.markdown(f"**{tr('about')}**")
    st.caption(tr("data"))
    st.caption(tr("features"))
    st.caption(tr("disclaimer"))

# ------------------------------- artifacts -------------------------------
if not MODEL_PATH.exists() or not STATE_PATH.exists():
    st.error(tr("no_model"))
    st.stop()

model, state = load_model()
teams = sorted(state.elo.ratings.keys())

# -------------------------------- hero ---------------------------------
st.markdown(
    f'<div class="hero"><div class="eyebrow">UEFA CHAMPIONS LEAGUE • 2026/27</div>'
    f'<div class="hero-title">🏆 {tr("app")}</div>'
    f'<div class="hero-sub">{tr("subtitle")}</div></div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs([f"🔮 {tr('single')}", f"📅 {tr('season')}"])

# ================================ single ================================
with tab1:
    st.markdown(f'<div class="section-title">{tr("predictor")}</div>', unsafe_allow_html=True)

    c1, cv, c2 = st.columns([5, 1, 5])
    with c1:
        home_team = st.selectbox(
            tr("select_home"), teams,
            index=teams.index("Real Madrid") if "Real Madrid" in teams else 0,
            key="home",
        )
        team_card(home_team, f"🏠 {tr('home')}", state)
    with cv:
        st.markdown(f'<div class="vs">{tr("vs")}</div>', unsafe_allow_html=True)
    with c2:
        away_team = st.selectbox(
            tr("select_away"), teams,
            index=teams.index("Arsenal") if "Arsenal" in teams else min(1, len(teams)-1),
            key="away",
        )
        team_card(away_team, f"✈️ {tr('away')}", state)

    st.write("")
    if st.button(tr("predict"), type="primary", use_container_width=True):
        if home_team == away_team:
            st.error(tr("different"))
        else:
            probs = predict_fixture(home_team, away_team, model, state)
            ph, pd_, pa = probs.get("H", 0), probs.get("D", 0), probs.get("A", 0)

            st.markdown(f'<div class="section-title">{tr("most_likely").upper()}</div>', unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            with r1: probability_card(tr("home_win"), "🏠", ph)
            with r2: probability_card(tr("draw"), "🤝", pd_)
            with r3: probability_card(tr("away_win"), "✈️", pa)

            best = max({"H": ph, "D": pd_, "A": pa}, key={"H": ph, "D": pd_, "A": pa}.get)
            labels = {"H": tr("home_win"), "D": tr("draw"), "A": tr("away_win")}
            icons = {"H": "🏠", "D": "🤝", "A": "✈️"}
            st.markdown(
                f'<div class="card" style="margin-top:16px;text-align:center">'
                f'<div class="small">{tr("most_likely")}</div>'
                f'<div style="font-size:25px;font-weight:900;margin-top:5px">'
                f'{icons[best]} {labels[best]} · {max(ph,pd_,pa):.0%}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown(f'<div class="section-title">{tr("form")}</div>', unsafe_allow_html=True)
            f1, f2 = st.columns(2)
            with f1:
                st.markdown(f'<div class="card"><b>🏠 {home_team}</b><br>{form_html(home_team,state)}'
                            f'<div class="small" style="margin-top:10px">{tr("rating")}: '
                            f'{state.elo.get_rating(home_team):.0f}</div></div>', unsafe_allow_html=True)
            with f2:
                st.markdown(f'<div class="card"><b>✈️ {away_team}</b><br>{form_html(away_team,state)}'
                            f'<div class="small" style="margin-top:10px">{tr("rating")}: '
                            f'{state.elo.get_rating(away_team):.0f}</div></div>', unsafe_allow_html=True)

            with st.expander(f"⚙️ {tr('details')}"):
                st.write(f"**{home_team}** — Elo {state.elo.get_rating(home_team):.0f}, "
                         f"{sum(state.form[home_team])} {tr('points')}")
                st.write(f"**{away_team}** — Elo {state.elo.get_rating(away_team):.0f}, "
                         f"{sum(state.form[away_team])} {tr('points')}")

# =============================== season =================================
with tab2:
    if not FIXTURES_PATH.exists():
        st.info(tr("no_fixtures"))
    else:
        fixtures = pd.read_csv(FIXTURES_PATH)
        matchdays = sorted(fixtures["matchday"].unique())
        md_tabs = st.tabs([f"MD {int(md)}" for md in matchdays])

        for md, md_tab in zip(matchdays, md_tabs):
            with md_tab:
                day = fixtures[fixtures["matchday"] == md]
                date_text = str(day.iloc[0]["date"])
                st.markdown(
                    f'<div class="small">{date_text} · {len(day)} {tr("fixtures")}</div>',
                    unsafe_allow_html=True,
                )
                for _, fx in day.iterrows():
                    home = normalize(fx["home_team"])
                    away = normalize(fx["away_team"])
                    probs = predict_fixture(home, away, model, state)
                    ph, pd_, pa = probs.get("H",0), probs.get("D",0), probs.get("A",0)
                    best = max({"H":ph,"D":pd_,"A":pa}, key={"H":ph,"D":pd_,"A":pa}.get)
                    icon = {"H":"🏠","D":"🤝","A":"✈️"}[best]
                    label = {"H":tr("home_win"),"D":tr("draw"),"A":tr("away_win")}[best]
                    bh, ba = cached_badge(home), cached_badge(away)
                    ih = f'<img src="{bh}" width="30">' if bh else "⚽"
                    ia = f'<img src="{ba}" width="30">' if ba else "⚽"
                    st.markdown(
                        f'<div class="fixture"><div style="display:flex;align-items:center;gap:12px">'
                        f'<div style="width:30px">{ih}</div><b style="flex:1">{home}</b>'
                        f'<span style="color:{muted};font-weight:800">VS</span>'
                        f'<b style="flex:1;text-align:right">{away}</b><div style="width:30px">{ia}</div>'
                        f'<div style="width:145px;text-align:right"><b>{icon} {label}</b>'
                        f'<br><span class="small">H {ph:.0%} · D {pd_:.0%} · A {pa:.0%}</span></div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )

st.divider()
st.caption("🏆 UCL Predictor · Python · scikit-learn · Streamlit · " + tr("disclaimer"))
