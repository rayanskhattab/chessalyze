import hashlib
import json
import math
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import chess
import chess.engine
import chess.pgn
import requests
from flask import Flask, jsonify, redirect, render_template, request, session
from google import genai
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from pydantic import BaseModel

app = Flask(__name__)

# Vercel's /var/task filesystem is read-only; /tmp is writable on serverless functions
if os.environ.get("VERCEL"):
    CACHE_DIR = "/tmp/analysis_cache"
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CACHE_DIR = os.path.join(BASE_DIR, "analysis_cache")

USER_DATA_DIR = os.path.join(CACHE_DIR, "users")
AI_CACHE_DIR = os.path.join(CACHE_DIR, "ai_responses")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(AI_CACHE_DIR, exist_ok=True)

app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "chessalyze-fallback-secret-key-9823749823"

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

CHESS_COM_HEADERS = {
    "User-Agent": "Chessalyze/1.0 (contact: support@chessalyze.app)"
}

stockfish_path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "/usr/games/stockfish"
engine = None
if os.path.exists(stockfish_path):
    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Hash": 16, "Threads": 1})
    except Exception as e:
        print("Local Stockfish unavailable, using cloud engine:", repr(e))
        engine = None

LICHESS_CLOUD_EVAL_URL = "https://lichess.org/api/cloud-eval"
eval_session = requests.Session()

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_GAMES_CACHE = {}

CURATED_PUZZLES = [
    {
        "id": "cur_1",
        "title": "Back Rank Mate",
        "subtitle": "White to move · Exploit the trapped king",
        "theme": "Back Rank",
        "source": "Verified Tactics",
        "rating": 950,
        "orientation": "white",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "solution_uci": ["d1d8"],
        "hint": "Look at Black's back rank—none of the f7, g7, h7 pawns have moved."
    },
    {
        "id": "cur_2",
        "title": "Royal Knight Fork",
        "subtitle": "White to move · Fork king and queen",
        "theme": "Knight Fork",
        "source": "Verified Tactics",
        "rating": 1050,
        "orientation": "white",
        "fen": "4k3/8/3q4/8/4N3/8/8/4K3 w - - 0 1",
        "solution_uci": ["e4d6"],
        "hint": "Check which square attacks both e8 and d6 at the same time."
    },
    {
        "id": "cur_3",
        "title": "Pin to Win the Queen",
        "subtitle": "White to move · Pin the queen to the king",
        "theme": "Pin",
        "source": "Verified Tactics",
        "rating": 1150,
        "orientation": "white",
        "fen": "3k4/4q3/8/8/8/8/1B6/4K3 w - - 0 1",
        "solution_uci": ["b2f6"],
        "hint": "Align your bishop on the long diagonal through e7 and d8."
    },
    {
        "id": "cur_4",
        "title": "Smothered Mate Pattern",
        "subtitle": "White to move · Deliver mate with the knight",
        "theme": "Smothered Mate",
        "source": "Verified Tactics",
        "rating": 1250,
        "orientation": "white",
        "fen": "6rk/6pp/7N/8/8/8/8/6K1 w - - 0 1",
        "solution_uci": ["h6f7"],
        "hint": "Black's king is boxed in by its own rook and pawns."
    },
    {
        "id": "cur_5",
        "title": "Skewer on the File",
        "subtitle": "White to move · Attack king and win the rook behind it",
        "theme": "Skewer",
        "source": "Verified Tactics",
        "rating": 1300,
        "orientation": "white",
        "fen": "4k3/8/8/8/8/8/4R3/4r1K1 w - - 0 1",
        "solution_uci": ["e2e1"],
        "hint": "Capture or check along the open e-file."
    },
    {
        "id": "cur_6",
        "title": "Discovered Check Tactics",
        "subtitle": "White to move · Uncover an attack on the king",
        "theme": "Discovered Check",
        "source": "Verified Tactics",
        "rating": 1350,
        "orientation": "white",
        "fen": "4k3/4n3/8/8/4B3/8/8/4R1K1 w - - 0 1",
        "solution_uci": ["e4c6"],
        "hint": "Moving your bishop reveals a check from the rook on e1."
    }
]


class CoachReport(BaseModel):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    training_recommendations: list[str]
    move_explanations: list[str]


class ScoutStep(BaseModel):
    category: str
    title: str
    game_number: int
    move_number: int
    color: str
    opponent: str
    result: str
    move_san: str
    why_it_matters: str
    how_to_improve: str


# 1. Add drill_prompt to CurriculumLesson:
class CurriculumLesson(BaseModel):
    order: int
    phase: str
    title: str
    habit_key: str
    habit_goal: str
    game_number: int
    move_number: int
    color: str
    opponent: str
    move_san: str
    drill_prompt: str
    core_concept: str
    lesson_explanation: str
    action_checklist: list[str]
    elo_impact: str

class ScoutingReport(BaseModel):
    stage: int
    overall_summary: str
    record_summary: str
    current_rating: int
    suggested_target_elo: int
    lessons: list[CurriculumLesson]
    steps: list[ScoutStep]
    opening_notes: list[str]
    recommended_themes: list[str]


# --- Account Storage & AI Token-Saving Cache Helpers ---

def _user_file_path(google_sub):
    safe_id = hashlib.sha256(str(google_sub).encode("utf-8")).hexdigest()[:24]
    return os.path.join(USER_DATA_DIR, f"{safe_id}.json")


def load_account_data(google_sub):
    if not google_sub:
        return {}
    path = _user_file_path(google_sub)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_account_data(google_sub, data):
    if not google_sub:
        return
    path = _user_file_path(google_sub)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        print("Account save warning:", repr(e))


def get_cached_ai_json(cache_key):
    path = os.path.join(AI_CACHE_DIR, f"{cache_key}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def set_cached_ai_json(cache_key, payload):
    path = os.path.join(AI_CACHE_DIR, f"{cache_key}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception:
        pass


@app.route("/favicon.ico")
def favicon():
    return redirect("/static/chessalyzelogo.png")


@app.context_processor
def inject_google_client_id():
    return dict(google_client_id=GOOGLE_CLIENT_ID)


# 2. Update /auth/google in app.py so it supports both Google OAuth AND instant account login if GOOGLE_CLIENT_ID is empty:
@app.route("/auth/google", methods=["POST"])
def auth_google():
    payload = request.json or {}
    token = payload.get("credential")
    demo_email = (payload.get("email") or "").strip().lower()
    demo_name = (payload.get("name") or "").strip()

    try:
        if token and GOOGLE_CLIENT_ID:
            idinfo = id_token.verify_oauth2_token(
                token,
                google_requests.Request(),
                GOOGLE_CLIENT_ID
            )
            google_sub = idinfo["sub"]
            user_obj = {
                "id": google_sub,
                "name": idinfo.get("name"),
                "email": idinfo.get("email"),
                "picture": idinfo.get("picture")
            }
        elif demo_email:
            google_sub = "local_" + hashlib.sha256(demo_email.encode("utf-8")).hexdigest()[:16]
            user_obj = {
                "id": google_sub,
                "name": demo_name or demo_email.split("@")[0],
                "email": demo_email,
                "picture": "/static/chessalyzelogo.png"
            }
        else:
            return jsonify({"status": "error", "message": "Missing credential or email"}), 400

        session["user"] = user_obj
        account = load_account_data(google_sub)
        if account.get("chess_username") and not session.get("chess_username"):
            session["chess_username"] = account["chess_username"]
        elif session.get("chess_username"):
            account["chess_username"] = session["chess_username"]
            save_account_data(google_sub, account)

        return jsonify({
            "status": "ok",
            "user": session["user"],
            "chess_username": session.get("chess_username"),
            "progress": account.get("progress", {})
        })
    except ValueError:
        return jsonify({"status": "error"}), 401

@app.route("/api/account/progress", methods=["GET", "POST"])
def account_progress():
    user = session.get("user")
    if not user:
        return jsonify({"signed_in": False, "progress": {}})

    google_sub = user["id"]
    account = load_account_data(google_sub)

    if request.method == "POST":
        incoming = (request.json or {}).get("progress", {})
        progress = account.get("progress", {})
        progress.update(incoming)
        account["progress"] = progress
        if session.get("chess_username"):
            account["chess_username"] = session["chess_username"]
        save_account_data(google_sub, account)

    return jsonify({
        "signed_in": True,
        "user": user,
        "chess_username": account.get("chess_username") or session.get("chess_username"),
        "progress": account.get("progress", {})
    })


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


def get_player_profile(username):
    url = "https://api.chess.com/pub/player/" + username.lower()
    res = requests.get(url, headers=CHESS_COM_HEADERS, timeout=10)
    if res.status_code != 200:
        return None
    return res.json()


def get_recent_games(username):
    key = username.lower()
    now = time.time()
    if key in _GAMES_CACHE and (now - _GAMES_CACHE[key][0]) < 300:
        return _GAMES_CACHE[key][1]

    gamesurl = "https://api.chess.com/pub/player/" + key + "/games/archives"
    gamesresponse = requests.get(gamesurl, headers=CHESS_COM_HEADERS, timeout=10)
    if gamesresponse.status_code != 200:
        return None

    gamesdata = gamesresponse.json()
    archives = gamesdata.get("archives", [])
    reverse_archives = archives[::-1]
    allgames = []

    for archive in reverse_archives:
        archiveresponse = requests.get(archive, headers=CHESS_COM_HEADERS, timeout=10)
        if archiveresponse.status_code != 200:
            continue
        archivedata = archiveresponse.json()
        monthlygames = archivedata.get("games", [])[::-1]
        allgames.extend(monthlygames)
        if len(allgames) >= 30:
            break

    formatted_games = []
    for g in allgames[:30]:
        if not g.get("pgn"):
            continue
        is_white = g.get("white", {}).get("username", "").lower() == key
        player_side = g.get("white", {}) if is_white else g.get("black", {})
        opponent_side = g.get("black", {}) if is_white else g.get("white", {})

        formatted_games.append({
            "uuid": g.get("uuid", ""),
            "url": g.get("url", ""),
            "time_class": g.get("time_class", "rapid"),
            "result": player_side.get("result", "unknown"),
            "opponent": opponent_side.get("username", "Unknown"),
            "opponent_rating": opponent_side.get("rating", "?"),
            "pgn": g.get("pgn", "")
        })

    _GAMES_CACHE[key] = (now, formatted_games)
    return formatted_games


def classify_move(cp_loss):
    if cp_loss == 0:
        return "Best"
    elif cp_loss <= 20:
        return "Excellent"
    elif cp_loss <= 50:
        return "Good"
    elif cp_loss <= 100:
        return "Inaccuracy"
    elif cp_loss <= 300:
        return "Mistake"
    else:
        return "Blunder"


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        if username:
            session["chess_username"] = username
            if session.get("user"):
                acc = load_account_data(session["user"]["id"])
                acc["chess_username"] = username
                save_account_data(session["user"]["id"], acc)
            return redirect("/")

    username = session.get("chess_username")
    if not username and session.get("user"):
        acc = load_account_data(session["user"]["id"])
        username = acc.get("chess_username")
        if username:
            session["chess_username"] = username

    if not username:
        return render_template("index.html", username=None)

    profile = get_player_profile(username)
    games = get_recent_games(username)

    if profile is None or games is None:
        session.pop("chess_username", None)
        return render_template("index.html", username=None)

    return render_template(
        "index.html",
        username=username,
        avatar=profile.get("avatar", "/static/chessalyzelogo.png"),
        title=profile.get("title"),
        location=profile.get("location", "Location not listed"),
        followers=profile.get("followers", 0),
        games=games
    )


@app.route("/games", methods=["GET", "POST"])
def games_list():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        if username:
            session["chess_username"] = username
            if session.get("user"):
                acc = load_account_data(session["user"]["id"])
                acc["chess_username"] = username
                save_account_data(session["user"]["id"], acc)
            return redirect("/games")

    username = session.get("chess_username")
    if not username:
        return render_template("games.html", username=None, games=[])

    games = get_recent_games(username)
    if games is None:
        session.pop("chess_username", None)
        return render_template("games.html", username=None, games=[])

    return render_template("games.html", username=username, games=games)


@app.route("/switch-player", methods=["POST"])
def switch_player():
    session.pop("chess_username", None)
    return redirect(request.referrer or "/")


def quick_static_eval_white_cp(board):
    if board.is_checkmate():
        return -1000 if board.turn == chess.WHITE else 1000
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES.get(piece.piece_type, 0)
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        center_bonus = 10 if (2 <= file_idx <= 5 and 2 <= rank_idx <= 5) else 0
        if piece.color == chess.WHITE:
            score += val + center_bonus
        else:
            score -= val + center_bonus
    return score


def fetch_fast_cloud_eval(fen):
    board = chess.Board(fen)
    try:
        res = eval_session.get(
            LICHESS_CLOUD_EVAL_URL,
            params={"fen": fen, "multiPv": 1},
            headers={"Accept": "application/json"},
            timeout=1.5
        )
        if res.status_code == 200:
            data = res.json()
            pvs = data.get("pvs", [])
            if pvs:
                top_pv = pvs[0]
                if "mate" in top_pv:
                    mate_val = top_pv["mate"]
                    white_cp = 1000 if mate_val > 0 else -1000
                else:
                    white_cp = int(top_pv.get("cp", 0))
                moves_uci = top_pv.get("moves", "").split()[:4]
                return {
                    "white_cp": white_cp,
                    "continuationArr": moves_uci,
                    "move": moves_uci[0] if moves_uci else None,
                }
    except Exception:
        pass

    best_move = None
    best_white_cp = -99999 if board.turn == chess.WHITE else 99999

    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            best_move = move
            best_white_cp = 1000 if board.turn == chess.WHITE else -1000
            break
        cp = quick_static_eval_white_cp(board)
        if board.is_attacked_by(board.turn, move.to_square):
            moved_piece = board.piece_at(move.to_square)
            if moved_piece:
                penalty = PIECE_VALUES.get(moved_piece.piece_type, 0) // 2
                cp += penalty if board.turn == chess.WHITE else -penalty
        board.pop()

        if board.turn == chess.WHITE and cp > best_white_cp:
            best_white_cp = cp
            best_move = move
        elif board.turn == chess.BLACK and cp < best_white_cp:
            best_white_cp = cp
            best_move = move

    if best_move is None:
        best_white_cp = quick_static_eval_white_cp(board)

    return {
        "white_cp": best_white_cp,
        "continuationArr": [best_move.uci()] if best_move else [],
        "move": best_move.uci() if best_move else None,
    }


def analyze_game(pgn):
    game = chess.pgn.read_game(StringIO(pgn))
    if not game:
        return []
    board = game.board()
    moves = list(game.mainline_moves())

    if engine is not None:
        positions = []
        for move in moves:
            info = engine.analyse(board, chess.engine.Limit(time=0.015))
            pv_moves = info.get("pv", [])
            best_move = pv_moves[0] if pv_moves else move

            pv_board = board.copy()
            best_line = []
            for pv_m in pv_moves[:4]:
                pv_san = pv_board.san(pv_m)
                pv_from = chess.square_name(pv_m.from_square)
                pv_to = chess.square_name(pv_m.to_square)
                pv_color = "White" if pv_board.turn == chess.WHITE else "Black"
                pv_num = pv_board.fullmove_number
                pv_board.push(pv_m)
                best_line.append({
                    "move_number": pv_num,
                    "color": pv_color,
                    "move": pv_san,
                    "fen": pv_board.fen(),
                    "from": pv_from,
                    "to": pv_to,
                })

            positions.append({
                "fen": board.fen(),
                "turn": board.turn,
                "san": board.san(move),
                "best_san": board.san(best_move),
                "best_line": best_line,
                "best_score": info["score"].pov(board.turn).score(mate_score=1000),
                "white_score": info["score"].white().score(mate_score=1000),
                "from": chess.square_name(move.from_square),
                "to": chess.square_name(move.to_square),
            })
            board.push(move)

        final_info = engine.analyse(board, chess.engine.Limit(time=0.015))
        final_white_score = final_info["score"].white().score(mate_score=1000)

        analysis = []
        for i, pos in enumerate(positions):
            move_number = i // 2 + 1
            color = "White" if pos["turn"] == chess.WHITE else "Black"
            after_white_score = (
                positions[i + 1]["white_score"]
                if i + 1 < len(positions)
                else final_white_score
            )
            played_score = after_white_score if pos["turn"] == chess.WHITE else -after_white_score
            cp_loss = max(pos["best_score"] - played_score, 0)
            after_fen = positions[i + 1]["fen"] if i + 1 < len(positions) else board.fen()

            analysis.append({
                "move_number": move_number,
                "color": color,
                "move": pos["san"],
                "best_move": pos["best_san"],
                "best_line": pos["best_line"],
                "best_score": pos["best_score"],
                "played_score": played_score,
                "cp_loss": cp_loss,
                "classification": classify_move(cp_loss),
                "fen": after_fen,
                "evaluation": after_white_score / 100.0,
                "from": pos["from"],
                "to": pos["to"],
            })
        return analysis

    fens = [board.fen()]
    step_meta = []
    for move in moves:
        step_meta.append({
            "fen": board.fen(),
            "turn": board.turn,
            "san": board.san(move),
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
        })
        board.push(move)
        fens.append(board.fen())

    with ThreadPoolExecutor(max_workers=6) as pool:
        eval_results = list(pool.map(fetch_fast_cloud_eval, fens))

    analysis = []
    for i, pos in enumerate(step_meta):
        before_data = eval_results[i]
        after_data = eval_results[i + 1]

        before_white_cp = before_data["white_cp"]
        after_white_cp = after_data["white_cp"]

        best_score = before_white_cp if pos["turn"] == chess.WHITE else -before_white_cp
        played_score = after_white_cp if pos["turn"] == chess.WHITE else -after_white_cp
        cp_loss = max(best_score - played_score, 0)

        pv_uci = before_data.get("continuationArr", [])[:4]
        pv_board = chess.Board(pos["fen"])
        best_line = []
        for uci_str in pv_uci:
            try:
                pv_m = chess.Move.from_uci(uci_str)
                if pv_m not in pv_board.legal_moves:
                    break
                pv_san = pv_board.san(pv_m)
                pv_color = "White" if pv_board.turn == chess.WHITE else "Black"
                pv_num = pv_board.fullmove_number
                pv_board.push(pv_m)
                best_line.append({
                    "move_number": pv_num,
                    "color": pv_color,
                    "move": pv_san,
                    "fen": pv_board.fen(),
                    "from": uci_str[:2],
                    "to": uci_str[2:4],
                })
            except Exception:
                break

        best_san = best_line[0]["move"] if best_line else pos["san"]

        analysis.append({
            "move_number": i // 2 + 1,
            "color": "White" if pos["turn"] == chess.WHITE else "Black",
            "move": pos["san"],
            "best_move": best_san,
            "best_line": best_line,
            "best_score": best_score,
            "played_score": played_score,
            "cp_loss": cp_loss,
            "classification": classify_move(cp_loss),
            "fen": fens[i + 1],
            "evaluation": after_white_cp / 100.0,
            "from": pos["from"],
            "to": pos["to"],
        })

    return analysis


def cp_to_win_percent(cp):
    clamped = max(-1000, min(1000, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * clamped)) - 1.0)


def move_win_accuracy(win_before, win_after):
    win_loss = max(0.0, win_before - win_after)
    if win_loss == 0:
        return 100.0
    raw = 103.1668 * math.exp(-0.04354 * win_loss) - 3.1669
    return max(0.0, min(100.0, raw))


def compute_player_accuracy(player_moves):
    if not player_moves:
        return 0.0

    move_scores = []
    for m in player_moves:
        win_before = cp_to_win_percent(m["best_score"])
        win_after = cp_to_win_percent(m["played_score"])
        move_scores.append(move_win_accuracy(win_before, win_after))

    arithmetic_mean = sum(move_scores) / len(move_scores)
    harmonic_mean = len(move_scores) / sum(1.0 / max(s, 1.0) for s in move_scores)
    blended = (arithmetic_mean + harmonic_mean) / 2.0
    return round(max(0.0, min(100.0, blended)), 1)


def extract_pgn_context(pgn, username):
    game = chess.pgn.read_game(StringIO(pgn))
    headers = game.headers if game else {}

    white_name = headers.get("White", "White")
    black_name = headers.get("Black", "Black")
    result = headers.get("Result", "*")
    termination = headers.get("Termination", "")

    if username and black_name.lower() == username.lower():
        player_color = "Black"
        opponent_name = white_name
    else:
        player_color = "White"
        opponent_name = black_name

    if result == "1-0":
        winner_text = "White (" + white_name + ") won"
    elif result == "0-1":
        winner_text = "Black (" + black_name + ") won"
    elif result == "1/2-1/2":
        winner_text = "Game ended in a draw"
    else:
        winner_text = "Result unknown"

    if termination:
        winner_text += " (" + termination + ")"

    return {
        "player_color": player_color,
        "player_name": username or (white_name if player_color == "White" else black_name),
        "opponent_name": opponent_name,
        "white_name": white_name,
        "black_name": black_name,
        "result": result,
        "winner_text": winner_text,
    }


def generate_coach_report(analysis, stats, accuracy, game_meta):
    sig_raw = (
        f"{game_meta.get('player_name')}|{game_meta.get('player_color')}|{len(analysis)}|"
        + "".join(m["move"] for m in analysis)
    )
    cache_key = "coach_" + hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:24]
    cached = get_cached_ai_json(cache_key)
    if cached and cached.get("ai_available"):
        return cached

    if not client:
        return {
            "ai_available": False,
            "summary": "Engine evaluation loaded below. Add GEMINI_API_KEY to enable AI coaching notes.",
            "strengths": [],
            "weaknesses": [],
            "training_recommendations": [],
            "move_explanations": []
        }

    compact_moves = []
    for i, m in enumerate(analysis):
        entry = (
            str(i + 1) + "." + m["move"]
            + "(" + m["classification"]
            + ",best:" + m["best_move"]
            + ",eval:" + f"{m['evaluation']:+.1f}" + ")"
        )
        compact_moves.append(entry)

    prompt = (
        "You are a sharp chess coach reviewing a game for "
        + game_meta["player_name"] + " (playing as " + game_meta["player_color"] + ").\n"
        + "Opponent: " + game_meta["opponent_name"] + ".\n"
        + "Outcome: " + game_meta["winner_text"] + ".\n"
        + game_meta["player_color"] + " Accuracy: " + str(accuracy) + "%. "
        + game_meta["player_color"] + " Move Stats: " + str(stats) + ".\n"
        + "Moves (" + str(len(analysis)) + " total): " + " ".join(compact_moves) + "\n\n"
        + "Address the coaching report directly to " + game_meta["player_name"]
        + " (" + game_meta["player_color"] + "), keeping the actual game outcome in mind.\n"
        + "Return JSON:\n"
        + "- summary: 2-sentence game overview mentioning who won and how " + game_meta["player_color"] + " played.\n"
        + "- strengths: 3 short bullet points for " + game_meta["player_color"] + ".\n"
        + "- weaknesses: 3 short bullet points for " + game_meta["player_color"] + ".\n"
        + "- training_recommendations: 3 short drills.\n"
        + "- move_explanations: EXACTLY " + str(len(analysis))
        + " ultra-concise coaching notes (max 12 words each) in exact order for both sides' moves."
    )

    fallback_models = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ]

    for model_name in fallback_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": CoachReport,
                },
            )
            data = json.loads(response.text)
            data["ai_available"] = True
            set_cached_ai_json(cache_key, data)
            return data
        except Exception as e:
            print("GEMINI ERROR (" + model_name + "):", repr(e))

    return {
        "ai_available": False,
        "summary": "The AI coach is temporarily busy. Engine analysis is loaded below.",
        "strengths": [],
        "weaknesses": [],
        "training_recommendations": [],
        "move_explanations": []
    }


@app.route("/analysis", methods=["GET", "POST"])
@app.route("/analysis/<int:game_index>", methods=["GET", "POST"])
def analysis(game_index=None):
    username = session.get("chess_username", "")
    games = get_recent_games(username) if username else []

    if game_index is None:
        raw_idx = request.form.get("game_index") or request.args.get("game_index")
        if raw_idx is not None and str(raw_idx).isdigit():
            game_index = int(raw_idx)

    selected_game = games[game_index] if (games and game_index is not None and 0 <= game_index < len(games)) else {}
    pgn_text = request.form.get("pgn") or selected_game.get("pgn", "")
    opponent = request.form.get("opponent") or selected_game.get("opponent", "Opponent")
    opponent_rating = request.form.get("opponent_rating") or selected_game.get("opponent_rating", 1000)
    result = request.form.get("result") or selected_game.get("result", "")

    if not pgn_text:
        return redirect("/games")

    analysis_moves = analyze_game(pgn_text)
    game_meta = extract_pgn_context(pgn_text, username)
    player_moves = [m for m in analysis_moves if m["color"] == game_meta["player_color"]]
    accuracy = compute_player_accuracy(player_moves)

    stats = {}
    for m in player_moves:
        cls = m["classification"]
        stats[cls] = stats.get(cls, 0) + 1

    coach = generate_coach_report(analysis_moves, stats, accuracy, game_meta)

    return render_template(
        "analysis.html",
        username=username,
        analysis=analysis_moves,
        accuracy=accuracy,
        coach=coach,
        stats=stats,
        game_meta=game_meta,
        opponent=opponent,
        opponent_rating=opponent_rating,
        result=result,
        game_index=game_index,
        game_url=selected_game.get("url", "")
    )


def build_25_game_digest(games, username):
    digest_lines = []
    wins = losses = draws = 0

    for idx, g in enumerate(games[:25], start=1):
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))
        headers = game.headers if game else {}

        white_name = headers.get("White", "White")
        black_name = headers.get("Black", "Black")
        is_white = white_name.lower() == username.lower()
        color = "White" if is_white else "Black"
        opponent = black_name if is_white else white_name
        opp_rating = headers.get("BlackElo" if is_white else "WhiteElo", g.get("opponent_rating", "?"))
        result_code = headers.get("Result", "*")
        termination = headers.get("Termination", g.get("result", ""))
        eco = headers.get("ECO", "")
        opening_url = headers.get("ECOUrl", "")
        opening_name = opening_url.split("/")[-1].replace("-", " ") if opening_url else eco

        if (is_white and result_code == "1-0") or (not is_white and result_code == "0-1"):
            outcome = "WIN"
            wins += 1
        elif result_code == "1/2-1/2":
            outcome = "DRAW"
            draws += 1
        else:
            outcome = "LOSS"
            losses += 1

        move_tokens = []
        if game:
            board = game.board()
            for ply, m in enumerate(game.mainline_moves()):
                if ply >= 60:
                    move_tokens.append("...")
                    break
                if ply % 2 == 0:
                    move_tokens.append(str(ply // 2 + 1) + "." + board.san(m))
                else:
                    move_tokens.append(board.san(m))
                board.push(m)

        line = (
            "Game #" + str(idx) + ": " + username + " (" + color + ") vs "
            + opponent + " (" + str(opp_rating) + ") | " + outcome
            + " (" + termination + ") | Opening: " + opening_name
            + "\nMoves: " + " ".join(move_tokens)
        )
        digest_lines.append(line)

    record_str = f"{wins}W - {losses}L - {draws}D across {len(digest_lines)} games"
    return "\n\n".join(digest_lines), record_str


def enrich_scout_steps_with_boards(steps, games, username):
    enriched = []
    for step in steps:
        idx = step.get("game_number", 1) - 1
        if idx < 0 or idx >= len(games):
            idx = 0

        g = games[idx]
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))

        before_fen = chess.STARTING_FEN
        after_fen = chess.STARTING_FEN
        from_sq = ""
        to_sq = ""
        orientation = "white"
        played_uci = ""
        best_uci = ""
        best_san = ""

        if game:
            headers = game.headers
            black_name = headers.get("Black", "")
            if username and black_name.lower() == username.lower():
                orientation = "black"

            target_move_num = max(1, step.get("move_number", 1))
            target_color = chess.WHITE if step.get("color", "White").lower() == "white" else chess.BLACK

            board = game.board()
            for m in game.mainline_moves():
                cur_num = board.fullmove_number
                cur_turn = board.turn
                pre_fen = board.fen()
                f_sq = chess.square_name(m.from_square)
                t_sq = chess.square_name(m.to_square)
                p_uci = m.uci()
                board.push(m)
                after_fen = board.fen()
                before_fen = pre_fen
                from_sq = f_sq
                to_sq = t_sq
                played_uci = p_uci
                if cur_num == target_move_num and cur_turn == target_color:
                    break

            pre_board = chess.Board(before_fen)
            if engine is not None:
                try:
                    info = engine.analyse(pre_board, chess.engine.Limit(time=0.02))
                    pv = info.get("pv", [])
                    if pv:
                        best_uci = pv[0].uci()
                        best_san = pre_board.san(pv[0])
                except Exception:
                    pass

            if not best_uci:
                eval_data = fetch_fast_cloud_eval(before_fen)
                best_uci = eval_data.get("move") or played_uci
                try:
                    bm = chess.Move.from_uci(best_uci)
                    best_san = pre_board.san(bm) if bm in pre_board.legal_moves else step.get("move_san", "")
                except Exception:
                    best_san = step.get("move_san", "")

        step_copy = dict(step)
        step_copy["before_fen"] = before_fen
        step_copy["fen"] = after_fen
        step_copy["from"] = from_sq
        step_copy["to"] = to_sq
        step_copy["played_uci"] = played_uci
        step_copy["best_uci"] = best_uci
        step_copy["best_san"] = best_san
        step_copy["orientation"] = orientation
        enriched.append(step_copy)

    return enriched


def extract_latest_rating(games, username):
    for g in games:
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))
        if not game:
            continue
        is_white = game.headers.get("White", "").lower() == username.lower()
        elo_str = game.headers.get("WhiteElo" if is_white else "BlackElo", "")
        if elo_str.isdigit():
            return int(elo_str)
    return 1000


# 3. Update build_fallback_scouting_report and generate_scouting_report so each of the 4 drills has distinct instructions & distinct positions:
def build_fallback_scouting_report(username, games, stage, current_rating, suggested_target, record_str):
    phases = [
        (
            "Opening",
            "Develop Minor Pieces & Claim the Center",
            "Develop at least 3 minor pieces and castle within 10 moves",
            "Bring a knight or bishop into active central control instead of moving the same piece twice.",
            "Develop knights and bishops toward central squares before launching flank attacks.",
            "Rapid piece development prevents early tactical traps and keeps your king safe."
        ),
        (
            "Tactics",
            "Spot Forcing Checks, Captures & Forks",
            "Scan all opponent checks and captures before every move",
            "Find the forcing tactical move that attacks an undefended piece or threatens check.",
            "Before moving a piece, verify every square it leaves undefended.",
            "Eliminating one-move blunders immediately adds 100+ rating points."
        ),
        (
            "Middlegame",
            "Activate Rooks & Improve Your Worst Piece",
            "Place rooks on open or half-open central files",
            "Centralize your rook or improve your least active piece to pressure the opponent's camp.",
            "Connected rooks on open files dominate the middlegame and create passed pawns.",
            "Centralized rooks double your attacking pressure without risking your king."
        ),
        (
            "Endgame",
            "Centralize Your King & Push Passed Pawns",
            "Activate your king toward the center once queens are traded",
            "Bring your king toward the center or advance your passed pawn to create a promotion threat.",
            "In the endgame, the king becomes a fighting piece worth nearly 4 pawns.",
            "King activity decides close pawn and rook endgames."
        )
    ]

    lessons = []
    for i, (phase, title, habit_goal, drill_prompt, core_concept, explanation) in enumerate(phases, start=1):
        g_idx = min(i - 1, max(0, len(games) - 1))
        g_item = games[g_idx] if games else {}
        opp = g_item.get("opponent", "Opponent")
        lessons.append({
            "order": i,
            "phase": phase,
            "title": title,
            "habit_key": "central_control",
            "habit_goal": habit_goal,
            "habit_progress": {"count": 0, "total": 10, "target": 6, "completed": False},
            "game_number": g_idx + 1,
            "move_number": 5 + i * 4,
            "color": "White",
            "opponent": opp,
            "move_san": "Nf3",
            "drill_prompt": drill_prompt,
            "core_concept": core_concept,
            "lesson_explanation": explanation,
            "action_checklist": [
                "Pause 5 seconds to check opponent threats",
                "Identify your least active piece",
                "Verify king safety before opening lines"
            ],
            "elo_impact": "+25–45 Elo Impact"
        })

    return {
        "stage": stage,
        "overall_summary": f"Ordered Stage {stage} roadmap built from {username}'s recent games.",
        "record_summary": record_str,
        "current_rating": current_rating,
        "suggested_target_elo": suggested_target,
        "lessons": enrich_scout_steps_with_boards(lessons, games, username),
        "steps": [],
        "opening_notes": [],
        "recommended_themes": ["Tactics", "Development", "King Safety"]
    }

def generate_scouting_report(username, games, stage=1, target_elo=None, previous_titles=None, force_refresh=False):
    digest_text, record_str = build_25_game_digest(games, username)
    current_rating = extract_latest_rating(games, username)
    suggested_target = target_elo if target_elo else (((current_rating // 100) + 1) * 100)

    latest_uuids = ",".join(g.get("uuid", "") for g in games[:10])
    prev_sig = ",".join(sorted(previous_titles or []))
    scout_raw = f"{username.lower()}|s{stage}|t{suggested_target}|{latest_uuids}|{prev_sig}"
    scout_key = "scout_" + hashlib.sha256(scout_raw.encode("utf-8")).hexdigest()[:24]

    if not force_refresh:
        cached_scout = get_cached_ai_json(scout_key)
        if cached_scout and cached_scout.get("lessons"):
            return cached_scout

    if not client:
        return build_fallback_scouting_report(username, games, stage, current_rating, suggested_target, record_str)

    stage_focus = {
        1: "Stage 1 (Foundations): Eliminate early opening blunders, develop pieces rapidly, castle safely, and convert winning endgames.",
        2: "Stage 2 (Intermediate Mastery): Build pawn breaks, seize open files with rooks, punish passive opponents, and master king-and-pawn opposition.",
        3: "Stage 3 (Advanced Climbing): Deeper calculation, prophylactic moves, piece coordination, and clinical endgame technique."
    }.get(stage, f"Stage {stage} (High-Rating Refinement): Deeper strategic planning, prophylaxis, and razor-sharp tactical conversion.")

    avoid_note = ""
    if previous_titles:
        avoid_note = (
            "IMPORTANT: The player ALREADY completed these prior lessons: "
            + ", ".join(previous_titles)
            + ". Generate 4 BRAND-NEW, deeper lessons with different concepts and different game examples!\n"
        )

    prompt = (
        "You are an elite chess coach building Stage " + str(stage) + " of an ordered, step-by-step Elo-climbing curriculum for "
        + username + " (Current Rating: " + str(current_rating)
        + ", Target Elo Goal: " + str(suggested_target) + ").\n"
        + "Stage Focus: " + stage_focus + "\n"
        + avoid_note
        + "Overall Record: " + record_str + ".\n\n"
        + "Review the 25 games below and create:\n"
        + "1) 'lessons': EXACTLY 4 ORDERED lessons in strict progression order:\n"
        + "   - order=1, phase='Opening'\n"
        + "   - order=2, phase='Tactics'\n"
        + "   - order=3, phase='Middlegame'\n"
        + "   - order=4, phase='Endgame'\n"
        + "   Each lesson MUST:\n"
        + "   - Point to a real Game # (1 to " + str(len(games)) + "), exact move_number, color, opponent, and move_san from the games below.\n"
        + "   - Pick the matching habit_key from ['early_castling', 'develop_minors', 'central_control', 'rook_activity', 'endgame_king_activity', 'low_blunders'].\n"
        + "   - State a measurable 'habit_goal' (e.g., 'Castle before move 10 in at least 6 of your next 10 games').\n"
        + "   - Give a concise 'core_concept' (1 sentence rule to memorize), a rich 3-sentence 'lesson_explanation' teaching WHY the move/plan works, 3 concrete 'action_checklist' rules, and an 'elo_impact' estimate.\n"
        + "2) 'steps': 4 pivotal game highlights (2 Strengths, 2 Weaknesses) with exact Game #, move_number, color, and move_san.\n"
        + "3) 'opening_notes': 3 short takeaways about " + username + "'s White and Black openings.\n"
        + "4) 'recommended_themes': 3 tactical themes to practice.\n\n"
        + "GAMES:\n" + digest_text
    )

    fallback_models = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    for model_name in fallback_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ScoutingReport,
                },
            )
            data = json.loads(response.text)
            data["stage"] = stage
            data["current_rating"] = current_rating
            data["suggested_target_elo"] = suggested_target
            data["record_summary"] = record_str

            enriched_lessons = enrich_scout_steps_with_boards(data.get("lessons", []), games, username)
            for lesson in enriched_lessons:
                lesson["habit_progress"] = {"count": 0, "total": 10, "target": 6, "completed": False}
            data["lessons"] = enriched_lessons
            data["steps"] = enrich_scout_steps_with_boards(data.get("steps", []), games, username)

            set_cached_ai_json(scout_key, data)
            return data
        except Exception as e:
            print("SCOUT GEMINI ERROR (" + model_name + "):", repr(e))

    return build_fallback_scouting_report(username, games, stage, current_rating, suggested_target, record_str)


@app.route("/scout")
def scout():
    username = session.get("chess_username")
    if not username:
        return redirect("/")

    games = get_recent_games(username)
    if not games:
        return redirect("/")

    stage = request.args.get("stage", default=1, type=int)
    target_elo = request.args.get("target_elo", type=int)
    force_refresh = request.args.get("refresh") == "1"
    live_rating = extract_latest_rating(games, username)

    report = generate_scouting_report(
        username=username,
        games=games,
        stage=stage,
        target_elo=target_elo,
        force_refresh=force_refresh
    )

    return render_template(
        "scout.html",
        username=username,
        report=report,
        stage=stage,
        live_rating=live_rating
    )


@app.route("/api/scout/next-stage", methods=["POST"])
def scout_next_stage():
    username = session.get("chess_username")
    if not username:
        return jsonify({"error": "Not logged in"}), 401

    games = get_recent_games(username)
    if not games:
        return jsonify({"error": "No games found"}), 404

    payload = request.get_json(silent=True) or {}
    next_stage = int(payload.get("next_stage", 2))
    target_elo = payload.get("target_elo")
    previous_titles = payload.get("previous_titles", [])
    live_rating = extract_latest_rating(games, username)

    report = generate_scouting_report(
        username=username,
        games=games,
        stage=next_stage,
        target_elo=target_elo,
        previous_titles=previous_titles
    )

    return jsonify({
        "stage": next_stage,
        "live_rating": live_rating,
        "report": report
    })


def build_game_puzzles(games, username):
    game_puzzles = []
    if not games or not username:
        return game_puzzles

    for g_idx, g in enumerate(games[:6]):
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))
        if not game:
            continue
        is_white = game.headers.get("White", "").lower() == username.lower()
        player_color = chess.WHITE if is_white else chess.BLACK
        board = game.board()

        for ply, move in enumerate(game.mainline_moves()):
            if ply >= 40:
                break
            if board.turn == player_color and ply >= 8:
                fen_before = board.fen()
                eval_data = fetch_fast_cloud_eval(fen_before)
                best_uci = eval_data.get("move")
                if best_uci and best_uci != move.uci():
                    try:
                        bm = chess.Move.from_uci(best_uci)
                        if bm in board.legal_moves:
                            game_puzzles.append({
                                "id": f"game_{g_idx}_{ply}",
                                "title": f"Missed Tactic vs {g.get('opponent', 'Opponent')}",
                                "subtitle": f"Game #{g_idx + 1} · Move {board.fullmove_number} ({'White' if is_white else 'Black'} to move)",
                                "theme": "From Your Games",
                                "source": "From Your Games",
                                "rating": g.get("opponent_rating") if isinstance(g.get("opponent_rating"), int) else 1200,
                                "orientation": "white" if is_white else "black",
                                "fen": fen_before,
                                "solution_uci": [best_uci],
                                "hint": f"In your game you played {board.san(move)}. Look for a stronger forcing move."
                            })
                            break
                    except Exception:
                        pass
            board.push(move)
        if len(game_puzzles) >= 4:
            break

    return game_puzzles


@app.route("/puzzles")
def puzzles():
    username = session.get("chess_username")
    games = get_recent_games(username) if username else []
    recommended = build_game_puzzles(games, username)
    all_puzzles = recommended + CURATED_PUZZLES

    return render_template(
        "puzzles.html",
        username=username,
        puzzles=all_puzzles,
        recommended_count=len(recommended)
    )


def fetch_lichess_puzzles(count=6):
    fetched = []
    for i in range(count):
        try:
            endpoint = "https://lichess.org/api/puzzle/daily" if i == 0 else "https://lichess.org/api/puzzle/next"
            res = requests.get(endpoint, headers={"Accept": "application/json"}, timeout=3)
            if res.status_code != 200:
                continue
            data = res.json()
            puz = data.get("puzzle", {})
            game_data = data.get("game", {})
            pgn_str = game_data.get("pgn", "")
            initial_ply = puz.get("initialPly", 0)
            sol_uci = puz.get("solution", [])

            if not pgn_str or not sol_uci:
                continue

            g = chess.pgn.read_game(StringIO(pgn_str))
            if not g:
                continue

            board = g.board()
            for ply, mv in enumerate(g.mainline_moves()):
                board.push(mv)
                if ply >= initial_ply:
                    break

            themes = puz.get("themes", ["Tactics"])
            primary_theme = themes[0].replace("_", " ").title() if themes else "Tactics"
            side_to_move = "White" if board.turn == chess.WHITE else "Black"

            fetched.append({
                "id": f"lichess_{puz.get('id', int(time.time() * 1000))}_{i}",
                "title": f"{primary_theme} Tactic",
                "subtitle": f"{side_to_move} to move · Lichess Rated {puz.get('rating', 1500)}",
                "theme": primary_theme,
                "source": "Lichess Tactics",
                "rating": puz.get("rating", 1500),
                "orientation": "white" if board.turn == chess.WHITE else "black",
                "fen": board.fen(),
                "solution_uci": sol_uci,
                "hint": f"Look for a {primary_theme.lower()} motif for {side_to_move}."
            })
        except Exception:
            continue
    return fetched


@app.route("/api/puzzles/more")
def more_puzzles():
    batch = fetch_lichess_puzzles(6)
    if len(batch) < 6:
        needed = 6 - len(batch)
        for i in range(needed):
            base = dict(random.choice(CURATED_PUZZLES))
            base["id"] = f"{base['id']}_{int(time.time() * 1000)}_{i}"
            batch.append(base)
    return jsonify({"puzzles": batch})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
