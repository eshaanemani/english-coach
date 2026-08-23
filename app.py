"""
Daily English Coach — an adaptive AI agent that gives you a fresh English
exercise every day (grammar, tenses, vocabulary, idioms, speaking, reading,
and a few fun ones) and adjusts difficulty based on how you do.

Runs on Streamlit + Google Gemini's free API tier.
"""

import json
import os
import random
import re
import sqlite3
from datetime import date, datetime

import streamlit as st
from google import genai
from google.genai import types

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------

DB_PATH = os.path.join(os.path.dirname(__file__), "progress.db")
MODEL = "gemini-3.6-flash"  # free tier model (Google retired 2.5-flash for new keys)

LEVELS = [
    "A1 (Beginner)",
    "A2 (Elementary)",
    "B1 (Intermediate)",
    "B2 (Upper Intermediate)",
    "C1 (Advanced)",
]

# type_key: (label, weight, needs_options_grading)
EXERCISE_TYPES = {
    # --- grammar & tenses (core focus) ---
    "verb_tense_challenge": {"label": "⏳ Verb Tense Challenge", "weight": 3},
    "fill_in_the_blank": {"label": "✏️ Fill in the Blank", "weight": 3},
    "sentence_correction": {"label": "🛠️ Fix the Grammar", "weight": 2.5},
    "error_spotting": {"label": "🔍 Spot the Error", "weight": 2},
    # --- vocabulary (core focus) ---
    "synonym_match": {"label": "🔁 Synonyms", "weight": 2},
    "antonym_match": {"label": "↔️ Antonyms", "weight": 2},
    "topic_vocabulary": {"label": "🗂️ Topic Vocabulary", "weight": 2},
    "collocation_challenge": {"label": "🧩 Word Pairs (Collocations)", "weight": 1.5},
    # --- idioms & phrasal verbs (core focus) ---
    "idiom_challenge": {"label": "💬 Idiom of the Day", "weight": 2},
    "phrasal_verb_challenge": {"label": "🚀 Phrasal Verbs", "weight": 1.5},
    # --- fun ---
    "word_scramble": {"label": "🔤 Word Scramble", "weight": 1.5},
    "vocab_riddle": {"label": "🧠 Word Riddle", "weight": 1.5},
    "story_continue": {"label": "📖 Continue the Story", "weight": 1},
    # --- reading & speaking ---
    "reading_comprehension": {"label": "📚 Reading Comprehension", "weight": 1.2},
    "speaking_prompt": {"label": "🎤 Speaking Practice", "weight": 1.2},
}

# --------------------------------------------------------------------------
# DATABASE  (local SQLite file — keeps your level & history between visits)
# --------------------------------------------------------------------------

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS state (
            username TEXT PRIMARY KEY,
            level_index INTEGER NOT NULL DEFAULT 1,
            streak_correct INTEGER NOT NULL DEFAULT 0,
            streak_wrong INTEGER NOT NULL DEFAULT 0,
            total_done INTEGER NOT NULL DEFAULT 0,
            total_correct INTEGER NOT NULL DEFAULT 0,
            last_practice_date TEXT,
            day_streak INTEGER NOT NULL DEFAULT 0
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT, ts TEXT, exercise_type TEXT, level TEXT,
            correct INTEGER, prompt TEXT, user_answer TEXT
        )"""
    )
    conn.commit()
    return conn


def load_state(username):
    conn = get_conn()
    conn.execute("INSERT OR IGNORE INTO state (username) VALUES (?)", (username,))
    conn.commit()
    row = conn.execute("SELECT * FROM state WHERE username = ?", (username,)).fetchone()
    cols = [d[0] for d in conn.execute("SELECT * FROM state").description]
    return dict(zip(cols, row))


def save_state(username, **kwargs):
    conn = get_conn()
    fields = ", ".join(f"{k} = ?" for k in kwargs)
    conn.execute(
        f"UPDATE state SET {fields} WHERE username = ?", list(kwargs.values()) + [username]
    )
    conn.commit()


def log_history(username, exercise_type, level, correct, prompt, user_answer):
    conn = get_conn()
    conn.execute(
        "INSERT INTO history (username, ts, exercise_type, level, correct, prompt, user_answer) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (username, datetime.now().isoformat(), exercise_type, level, int(correct), prompt, user_answer),
    )
    conn.commit()


def bump_daily_streak(username, state):
    today = date.today().isoformat()
    last = state.get("last_practice_date")
    if last == today:
        return state["day_streak"]
    new_streak = state["day_streak"] + 1 if last == _yesterday() else 1
    save_state(username, last_practice_date=today, day_streak=new_streak)
    return new_streak


def _yesterday():
    from datetime import timedelta
    return (date.today() - timedelta(days=1)).isoformat()


def pick_exercise_type(recent_types):
    """Weighted random pick, favoring grammar/vocab/idioms, but avoiding
    repeating the last exercise type twice in a row."""
    keys = [k for k in EXERCISE_TYPES if k not in recent_types[-1:]]
    if not keys:
        keys = list(EXERCISE_TYPES.keys())
    weights = [EXERCISE_TYPES[k]["weight"] for k in keys]
    return random.choices(keys, weights=weights, k=1)[0]


# --------------------------------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------------------------------

@st.cache_resource
def get_client():
    api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY"))
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def extract_json(text):
    """Gemini sometimes wraps JSON in ```json fences — strip those and parse."""
    text = text.strip()
    text = re.sub(r"^```json\s*|^```\s*|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


TYPE_INSTRUCTIONS = {
    "fill_in_the_blank": (
        "Write ONE sentence with a single blank shown as ____ testing a useful "
        "word (grammar or vocabulary appropriate to the level). "
        'Return keys: "prompt" (the sentence with blank), "answer" (the correct word), '
        '"options" (4 short choices including the answer, shuffled), "explanation".'
    ),
    "verb_tense_challenge": (
        "Write ONE sentence with a verb given in brackets in its base form that must be "
        "conjugated into the correct tense for the sentence, e.g. 'She ____ (go) to the "
        "market yesterday.'. Pick a tense appropriate to the level (present simple for A1, "
        "up to perfect/conditional tenses for C1). "
        'Return keys: "prompt" (the sentence with the base verb shown in brackets), '
        '"answer" (the correctly conjugated verb form), "options" (4 possible verb forms, '
        'one correct, shuffled), "explanation" (name the tense and briefly why).'
    ),
    "sentence_correction": (
        "Write ONE sentence containing a grammar mistake appropriate to the level "
        "(tense, subject-verb agreement, articles, prepositions, word order, etc). "
        'Return keys: "prompt" (the incorrect sentence, ask user to correct it), "answer" '
        '(the corrected sentence), "options" (empty list), "explanation" (what was wrong).'
    ),
    "error_spotting": (
        "Write ONE sentence containing exactly one grammar mistake, and label it in four "
        "consecutive chunks like: (A) chunk one (B) chunk two (C) chunk three (D) chunk four "
        "— only one chunk contains the mistake. "
        'Return keys: "prompt" (the full labeled sentence followed by "Which part has the '
        'mistake?"), "answer" (the correct label, just the letter e.g. "B"), "options" '
        '(["A", "B", "C", "D"]), "explanation" (what the mistake is and the correction).'
    ),
    "synonym_match": (
        "Pick ONE word appropriate to the level. "
        'Return keys: "prompt" (e.g. Choose the synonym of \'X\'), "answer" (the correct synonym), '
        '"options" (4 words, one is a correct synonym, others are not), "explanation".'
    ),
    "antonym_match": (
        "Pick ONE word appropriate to the level. "
        'Return keys: "prompt" (e.g. Choose the antonym of \'X\'), "answer" (the correct antonym), '
        '"options" (4 words, one is a correct antonym, others are not), "explanation".'
    ),
    "topic_vocabulary": (
        "Pick a random everyday topic (travel, food, work, weather, emotions, technology, etc). "
        'Return keys: "prompt" (ask the user to name/use words related to that topic, e.g. '
        '"List or use 3 words related to \'cooking\' in a sentence each"), "answer" (leave empty string, '
        'this is open-ended), "options" (empty list), "explanation" (3-5 example words related to the topic '
        'for reference, with brief meanings).'
    ),
    "collocation_challenge": (
        "Pick ONE common English collocation (words that naturally go together, e.g. "
        "'make a decision', 'heavy rain', 'strong coffee') appropriate to the level. Turn it "
        "into a fill-in-the-blank testing the correct partner word. "
        'Return keys: "prompt" (sentence with blank, e.g. "Please ____ a decision soon."), '
        '"answer" (the correct word), "options" (4 words, one correct), "explanation" '
        "(explain the collocation)."
    ),
    "idiom_challenge": (
        "Pick ONE common English idiom appropriate to the level. "
        'Return keys: "prompt" (e.g. "What does the idiom \'break the ice\' mean?"), '
        '"answer" (the correct meaning in plain English), "options" (4 possible meanings, '
        'one correct, shuffled), "explanation" (an example sentence using the idiom naturally).'
    ),
    "phrasal_verb_challenge": (
        "Pick ONE common English phrasal verb appropriate to the level (e.g. 'give up', "
        "'look into', 'run out of'). "
        'Return keys: "prompt" (a sentence with a blank where the phrasal verb should go, plus '
        'its meaning in brackets, e.g. "I need to ____ (find information about) this topic."), '
        '"answer" (the correct phrasal verb), "options" (4 phrasal verbs, one correct), '
        '"explanation" (example sentence).'
    ),
    "word_scramble": (
        "Pick ONE vocabulary word appropriate to the level, ideally something everyday and fun. "
        'Return keys: "prompt" (give the letters of the word SCRAMBLED in capitals plus a short '
        'one-line clue/definition, e.g. "Unscramble: PPYHA — feeling joyful"), "answer" (the '
        'correct unscrambled word), "options" (empty list, open-ended), "explanation" (the word '
        "used in an example sentence)."
    ),
    "vocab_riddle": (
        "Write a short, playful riddle (2-3 sentences) whose answer is a single English "
        "vocabulary word appropriate to the level. "
        'Return keys: "prompt" (the riddle, ending with "What word am I?"), "answer" (the word), '
        '"options" (empty list, open-ended), "explanation" (the definition of the word).'
    ),
    "story_continue": (
        "Give an interesting one-sentence story opener plus 3 vocabulary words appropriate to "
        "the level that the learner must try to use. "
        'Return keys: "prompt" (the opener sentence, then "Continue the story in 2-3 sentences '
        'using these words: word1, word2, word3"), "answer" (leave empty string, open-ended), '
        '"options" (empty list), "explanation" (one example continuation for reference).'
    ),
    "reading_comprehension": (
        "Write a SHORT passage (3-5 sentences, difficulty matching the level) followed by one "
        'comprehension question. Return keys: "prompt" (passage + question combined, passage first then '
        'question on a new line), "answer" (the correct answer in a few words), "options" (empty list, this '
        'is open-ended), "explanation".'
    ),
    "speaking_prompt": (
        "Give the user a short topic to speak about out loud for 30-60 seconds, appropriate to "
        'the level. Return keys: "prompt" (the speaking topic/question), "answer" (leave empty '
        'string, open-ended), "options" (empty list), "explanation" (2-3 useful phrases or '
        "vocabulary they could use in their answer)."
    ),
}


def generate_exercise(client, level, exercise_type):
    system_prompt = (
        "You are an English tutor generating ONE practice exercise for a language learner. "
        f"Target CEFR level: {level}. Exercise type: {exercise_type}. "
        f"{TYPE_INSTRUCTIONS[exercise_type]} "
        "Respond with ONLY a valid JSON object, no markdown, no extra text, with keys: "
        'prompt, answer, options, explanation.'
    )
    response = client.models.generate_content(model=MODEL, contents=system_prompt)
    return extract_json(response.text)


def evaluate_open_answer(client, level, exercise_prompt, correct_reference, user_answer):
    """Used for open-ended text types where we can't just string-match.
    Gemini judges correctness and gives feedback."""
    judge_prompt = (
        "You are an encouraging English tutor. A learner at level "
        f"{level} was given this task:\n\"{exercise_prompt}\"\n\n"
        f"Reference/expected answer or ideal content: \"{correct_reference}\"\n\n"
        f"The learner's response was:\n\"{user_answer}\"\n\n"
        "Judge whether the response is acceptable (be lenient — focus on whether they "
        "communicated the idea, used relevant vocabulary, or attempted the task reasonably; "
        "minor grammar slips are OK for lower levels). "
        "Respond with ONLY a valid JSON object with keys: "
        '"correct" (true or false), "feedback" (2-3 sentences, encouraging, point out '
        "one specific thing to improve and one thing done well)."
    )
    response = client.models.generate_content(model=MODEL, contents=judge_prompt)
    return extract_json(response.text)


def evaluate_speaking_audio(client, level, exercise_prompt, reference_phrases, audio_bytes, mime_type):
    """Sends the recorded audio directly to Gemini (multimodal) — it listens,
    transcribes, and judges the response."""
    judge_prompt = (
        "You are an encouraging English speaking coach. A learner at level "
        f"{level} was given this speaking topic:\n\"{exercise_prompt}\"\n\n"
        f"Useful phrases they could have used: {reference_phrases}\n\n"
        "Listen to the attached audio recording of their spoken answer. "
        "Judge it leniently on communication, vocabulary use, and fluency (not perfect "
        "pronunciation — this is a beginner-friendly practice tool). "
        "Respond with ONLY a valid JSON object with keys: "
        '"transcript" (a rough transcript of what they said), '
        '"correct" (true if they made a reasonable attempt that communicates something '
        'relevant, false if silent/off-topic/unintelligible), '
        '"feedback" (2-3 encouraging sentences: one thing they did well, one thing to improve).'
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            judge_prompt,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
    )
    return extract_json(response.text)


# --------------------------------------------------------------------------
# DIFFICULTY ADJUSTMENT
# --------------------------------------------------------------------------

def record_result(username, correct: bool):
    state = load_state(username)
    level_index = state["level_index"]
    streak_correct = state["streak_correct"] + 1 if correct else 0
    streak_wrong = 0 if correct else state["streak_wrong"] + 1
    total_done = state["total_done"] + 1
    total_correct = state["total_correct"] + (1 if correct else 0)

    leveled_up = leveled_down = False
    if streak_correct >= 3 and level_index < len(LEVELS) - 1:
        level_index += 1
        streak_correct = 0
        leveled_up = True
    elif streak_wrong >= 2 and level_index > 0:
        level_index -= 1
        streak_wrong = 0
        leveled_down = True

    save_state(
        username,
        level_index=level_index,
        streak_correct=streak_correct,
        streak_wrong=streak_wrong,
        total_done=total_done,
        total_correct=total_correct,
    )
    return level_index, leveled_up, leveled_down


# --------------------------------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------------------------------

st.set_page_config(page_title="Daily English Coach", page_icon="📘", layout="centered")
st.title("📘 Daily English Coach")

client = get_client()
if client is None:
    st.error(
        "No Gemini API key found. Add `GEMINI_API_KEY` to your Streamlit "
        "secrets (or as an environment variable) and reload the app."
    )
    st.stop()

# --- who's practicing? (simple name-based profile, not a real login —
# lets multiple people share one deployed app without mixing up progress) ---
if "username" not in st.session_state:
    st.session_state.username = ""

if not st.session_state.username:
    st.subheader("Who's practicing today?")
    name_input = st.text_input("Enter your name to start (or continue) your streak:")
    st.caption("This just keeps everyone's level and progress separate — no password needed.")
    if st.button("Start practicing", type="primary") and name_input.strip():
        st.session_state.username = name_input.strip().lower()
        st.rerun()
    st.stop()

username = st.session_state.username

state = load_state(username)
day_streak = bump_daily_streak(username, state)
state = load_state(username)
current_level = LEVELS[state["level_index"]]

if "recent_types" not in st.session_state:
    st.session_state.recent_types = []

# --- sidebar: progress ---
with st.sidebar:
    st.subheader(f"👋 {username.title()}'s progress")
    if st.button("Switch user"):
        st.session_state.username = ""
        st.session_state.pop("exercise", None)
        st.rerun()
    st.metric("Level", current_level)
    st.metric("Day streak", f"{day_streak} 🔥")
    acc = (state["total_correct"] / state["total_done"] * 100) if state["total_done"] else 0
    st.metric("Exercises done", state["total_done"])
    st.metric("Accuracy", f"{acc:.0f}%")
    if st.button("Reset progress"):
        save_state(username, level_index=1, streak_correct=0, streak_wrong=0, total_done=0, total_correct=0)
        st.session_state.pop("exercise", None)
        st.rerun()

st.caption(f"Current level: **{current_level}**  ·  every exercise adapts to how you're doing.")

# --- generate today's exercise (once per session unless user asks for a new one) ---
if "exercise" not in st.session_state:
    ex_type = pick_exercise_type(st.session_state.recent_types)
    with st.spinner("Preparing your exercise..."):
        st.session_state.exercise = generate_exercise(client, current_level, ex_type)
        st.session_state.exercise_type = ex_type
        st.session_state.answered = False
    st.session_state.recent_types.append(ex_type)
    st.session_state.recent_types = st.session_state.recent_types[-3:]

exercise = st.session_state.exercise
ex_type = st.session_state.exercise_type
type_info = EXERCISE_TYPES[ex_type]

st.subheader(type_info["label"])
st.write(exercise["prompt"])

user_answer = None
audio_value = None

if ex_type == "speaking_prompt":
    audio_value = st.audio_input("🎤 Record your spoken answer")
    with st.expander("Prefer to type instead? (e.g. no microphone available)"):
        user_answer = st.text_area("Type what you would say:", key="text_answer", height=100)
elif exercise.get("options"):
    user_answer = st.radio("Choose your answer:", exercise["options"], index=None, key="mc_answer")
else:
    user_answer = st.text_area("Your answer:", key="text_answer", height=100)

has_answer = bool(audio_value) or bool(user_answer)

col1, col2 = st.columns(2)
submit = col1.button("Submit answer", type="primary", disabled=st.session_state.get("answered", False))
next_ex = col2.button("Skip / Next exercise")

if next_ex:
    st.session_state.pop("exercise", None)
    st.rerun()

if submit and has_answer:
    with st.spinner("Checking..."):
        if ex_type == "speaking_prompt" and audio_value is not None:
            verdict = evaluate_speaking_audio(
                client, current_level, exercise["prompt"], exercise.get("explanation", ""),
                audio_value.getvalue(), audio_value.type or "audio/wav",
            )
            is_correct = bool(verdict.get("correct"))
            feedback = verdict.get("feedback", "")
            if verdict.get("transcript"):
                st.caption(f"🗒️ What I heard: \"{verdict['transcript']}\"")
            logged_answer = verdict.get("transcript", "[audio response]")
        elif exercise.get("options"):
            is_correct = str(user_answer).strip().lower() == str(exercise["answer"]).strip().lower()
            feedback = exercise.get("explanation", "")
            logged_answer = user_answer
        else:
            verdict = evaluate_open_answer(
                client, current_level, exercise["prompt"],
                exercise.get("answer") or exercise.get("explanation", ""), user_answer,
            )
            is_correct = bool(verdict.get("correct"))
            feedback = verdict.get("feedback", "")
            logged_answer = user_answer

    level_index, up, down = record_result(username, is_correct)
    log_history(username, ex_type, current_level, is_correct, exercise["prompt"], logged_answer)
    st.session_state.answered = True

    if is_correct:
        st.success("✅ Correct!")
    else:
        st.warning("Not quite — here's the idea:")
        if exercise.get("answer"):
            st.write(f"**Expected / model answer:** {exercise['answer']}")

    st.info(feedback)

    if up:
        st.balloons()
        st.success(f"🎉 Level up! You're now at **{LEVELS[level_index]}**.")
    elif down:
        st.info(f"Let's dial it back a bit — now at **{LEVELS[level_index]}**. That's how learning works!")

elif submit and not has_answer:
    st.warning("Please record, write, or select an answer first.")

if st.session_state.get("answered"):
    if st.button("Next exercise ➜"):
        st.session_state.pop("exercise", None)
        st.rerun()
