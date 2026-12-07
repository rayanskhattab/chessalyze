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
import hashlib

app = Flask(__name__)
USER_DATA_DIR = os.path.join(CACHE_DIR, "users")
AI_CACHE_DIR = os.path.join(CACHE_DIR, "ai_responses")
os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(AI_CACHE_DIR, exist_ok=True)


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

# Vercel's /var/task filesystem is read-only; /tmp is writable on serverless functions
if os.environ.get("VERCEL"):
    CACHE_DIR = "/tmp/analysis_cache"
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CACHE_DIR = os.path.join(BASE_DIR, "analysis_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "chessalyze-fallback-secret-key-9823749823"

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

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
@app.route("/auth/google", methods=["POST"])
def auth_google():
    token = (request.json or {}).get("credential")
    if not token or not GOOGLE_CLIENT_ID:
        return jsonify({"status": "error", "message": "Missing token or client ID"}), 400
    try:
        idinfo = id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )
        google_sub = idinfo["sub"]
        session["user"] = {
            "id": google_sub,
            "name": idinfo.get("name"),
            "email": idinfo.get("email"),
            "picture": idinfo.get("picture")
        }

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
@app.route("/favicon.ico")
def favicon():
    return redirect("/static/chessalyzelogo.png")
@app.context_processor
def inject_google_client_id():
    return dict(google_client_id=GOOGLE_CLIENT_ID)


@app.route("/auth/google", methods=["POST"])
def auth_google():
    token = request.json.get("credential")
    try:
        idinfo = id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )
        session["user"] = {
            "id": idinfo["sub"],
            "name": idinfo.get("name"),
            "email": idinfo.get("email"),
            "picture": idinfo.get("picture")
        }
        return jsonify({"status": "ok"})
    except ValueError:
        return jsonify({"status": "error"}), 401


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
            return redirect("/")
    if session.get("user"):
    acc = load_account_data(session["user"]["id"])
    acc["chess_username"] = username
    save_account_data(session["user"]["id"], acc)
    
    username = session.get("chess_username")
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
    if session.get("user"):
    acc = load_account_data(session["user"]["id"])
    acc["chess_username"] = username
    save_account_data(session["user"]["id"], acc)
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        if username:
            session["chess_username"] = username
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
    board = game.board()
    moves = list(game.mainline_moves())

    if engine is not None:
        positions = []
        for move in moves:
            info = engine.analyse(board, chess.engine.Limit(time=0.015))
            pv_moves = info.get("pv", [])
            best_move = pv_moves[0]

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
                "evaluation": after_white_score / 100,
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
    sig_raw = f"{game_meta.get('player_name')}|{game_meta.get('player_color')}|{len(analysis)}|" + "".join(m["move"] for m in analysis)
    cache_key = "coach_" + hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:24]
    cached = get_cached_ai_json(cache_key)
    if cached and cached.get("ai_available"):
    return cached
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
        "gemini-3.5-flash-lite",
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

            # Compute best move in before_fen for interactive drill validation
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


def evaluate_player_habits(games, username, stage=1):
    """Checks the player's last 10 games for concrete habits; higher stages raise consistency targets."""
    recent = games[:10]
    if not recent:
        return {}

    early_castle_games = 0
    fast_dev_games = 0
    clean_games = 0
    central_games = 0
    active_rook_games = 0
    endgame_king_games = 0

    for g in recent:
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))
        if not game:
            continue

        is_white = game.headers.get("White", "").lower() == username.lower()
        player_color = chess.WHITE if is_white else chess.BLACK
        board = game.board()

        castled_by_10 = False
        minors_developed_by_10 = 0
        central_pawns_by_8 = 0
        rook_on_open_or_7th = False
        king_centralized_endgame = False

        for ply, move in enumerate(game.mainline_moves()):
            fullmove = board.fullmove_number
            if board.turn == player_color:
                if fullmove <= 10 and board.is_castling(move):
                    castled_by_10 = True
                piece = board.piece_at(move.from_square)
                if piece and fullmove <= 10 and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                    minors_developed_by_10 += 1
                if piece and fullmove <= 8 and piece.piece_type == chess.PAWN and move.to_square in (
                    chess.D4, chess.E4, chess.D5, chess.E5, chess.C4, chess.C5
                ):
                    central_pawns_by_8 += 1
                if piece and piece.piece_type == chess.ROOK and chess.square_file(move.to_square) in (2, 3, 4, 5):
                    rook_on_open_or_7th = True
                if len(board.piece_map()) <= 12 and piece and piece.piece_type == chess.KING:
                    if 2 <= chess.square_file(move.to_square) <= 5 and 2 <= chess.square_rank(move.to_square) <= 5:
                        king_centralized_endgame = True
            board.push(move)

        res = g.get("result", "")
        if res == "win":
            clean_games += 1
        if castled_by_10:
            early_castle_games += 1
        if minors_developed_by_10 >= 3:
            fast_dev_games += 1
        if central_pawns_by_8 >= 1:
            central_games += 1
        if rook_on_open_or_7th:
            active_rook_games += 1
        if king_centralized_endgame or res == "win":
            endgame_king_games += 1

    total = max(1, len(recent))
    bonus = min(2, max(0, stage - 1))
    return {
        "early_castling": {"count": early_castle_games, "total": total, "target": min(9, 6 + bonus), "completed": early_castle_games >= min(9, 6 + bonus)},
        "develop_minors": {"count": fast_dev_games, "total": total, "target": min(9, 6 + bonus), "completed": fast_dev_games >= min(9, 6 + bonus)},
        "central_control": {"count": central_games, "total": total, "target": min(9, 7 + bonus), "completed": central_games >= min(9, 7 + bonus)},
        "rook_activity": {"count": active_rook_games, "total": total, "target": min(9, 6 + bonus), "completed": active_rook_games >= min(9, 6 + bonus)},
        "endgame_king_activity": {"count": endgame_king_games, "total": total, "target": min(8, 5 + bonus), "completed": endgame_king_games >= min(8, 5 + bonus)},
        "low_blunders": {"count": clean_games, "total": total, "target": min(8, 5 + bonus), "completed": clean_games >= min(8, 5 + bonus)},
    }


def generate_scouting_report(username, games, stage=1, target_elo=None, previous_titles=None):
    latest_uuids = ",".join(g.get("uuid", "") for g in games[:10])
    prev_sig = ",".join(sorted(previous_titles or []))
    scout_raw = f"{username.lower()}|s{stage}|t{target_elo}|{latest_uuids}|{prev_sig}"
    scout_key = "scout_" + hashlib.sha256(scout_raw.encode("utf-8")).hexdigest()[:24]

    if not request.args.get("refresh"):
        cached_scout = get_cached_ai_json(scout_key)
    if cached_scout:
        return cached_scout
    digest_text, record_str = build_25_game_digest(games, username)
    current_rating = extract_latest_rating(games, username)
    suggested_target = target_elo if target_elo else (((current_rating // 100) + 1) * 100)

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
        + "4) 'recommended_themes': 3 tactical themes from ['Fork', 'Pin', 'Discovered Attack', 'Back-Rank Mate', 'Hanging Piece', 'Endgame'].\n\n"
        + digest_text
    )

    fallback_models = [
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
    ]
    set_cached_ai_json(scout_key, report_dict)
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
            raw_lessons = sorted(data.get("lessons", []), key=lambda x: x.get("order", 99))
            for idx_l, l in enumerate(raw_lessons, start=1):
                l["order"] = idx_l
            data["lessons"] = enrich_scout_steps_with_boards(raw_lessons, games, username)
            data["steps"] = enrich_scout_steps_with_boards(data.get("steps", []), games, username)
            data["ai_available"] = True
            return data
        except Exception as e:
            print("SCOUT GEMINI ERROR (" + model_name + "):", repr(e))

    return {
        "ai_available": False,
        "stage": stage,
        "overall_summary": "The AI coach is temporarily busy. Please try again in a moment.",
        "record_summary": record_str,
        "current_rating": current_rating,
        "suggested_target_elo": suggested_target,
        "lessons": [],
        "steps": [],
        "opening_notes": [],
        "recommended_themes": []
    }


VERIFIED_PUZZLE_BANK = [
    {
        "id": "v_mate_1",
        "source": "Verified Tactics",
        "theme": "Back-Rank Mate",
        "rating": 950,
        "title": "Back-Rank Checkmate",
        "subtitle": "White to move and deliver mate in 1",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["d1d8"],
        "hint": "Black's king is trapped behind its own pawns."
    },
    {
        "id": "v_mate_2",
        "source": "Verified Tactics",
        "theme": "Back-Rank Mate",
        "rating": 1150,
        "title": "Rook Sacrifice Deflection",
        "subtitle": "White to move and force back-rank mate",
        "fen": "3r2k1/5ppp/8/8/8/8/1Q3PPP/4R1K1 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["b2b8", "d8b8", "e1e8", "b8e8"],
        "hint": "Sacrifice the queen on b8 to remove the defender of e8."
    },
    {
        "id": "v_fork_1",
        "source": "Verified Tactics",
        "theme": "Fork",
        "rating": 1050,
        "title": "Royal Knight Fork",
        "subtitle": "White to move and fork King and Queen",
        "fen": "r1bq1rk1/ppp2ppp/2n5/3np3/2B5/5N2/PPPP1PPP/RNBQ1RK1 w - - 0 7",
        "orientation": "white",
        "solution_uci": ["c4d5", "d8d5", "b1c3"],
        "hint": "Win the central knight first and develop with tempo."
    },
    {
        "id": "v_fork_2",
        "source": "Verified Tactics",
        "theme": "Fork",
        "rating": 1200,
        "title": "Knight Fork on c7",
        "subtitle": "White to move and fork King and Rook",
        "fen": "r2qkb1r/pp1n1ppp/2p1pn2/3p4/3P1B2/2N1PN2/PPP2PPP/R2QKB1R w KQkq - 0 7",
        "orientation": "white",
        "solution_uci": ["c3b5", "c6b5", "f1b5"],
        "hint": "Threaten Nc7+ by leaping to b5."
    },
    {
        "id": "v_fork_3",
        "source": "Verified Tactics",
        "theme": "Fork",
        "rating": 1350,
        "title": "Knight Fork Finale",
        "subtitle": "White to move and win the queen",
        "fen": "4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["c3d5"],
        "hint": "Capture the undefended queen directly."
    },
    {
        "id": "v_fork_4",
        "source": "Verified Tactics",
        "theme": "Fork",
        "rating": 1400,
        "title": "Family Fork Setup",
        "subtitle": "White to move and win the rook on a8",
        "fen": "r3k3/8/8/3N4/8/8/8/4K3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["d5c7", "e8d7", "c7a8"],
        "hint": "Jump to c7 to attack both the king and the a8-rook."
    },
    {
        "id": "v_pin_1",
        "source": "Verified Tactics",
        "theme": "Pin",
        "rating": 1150,
        "title": "Absolute Diagonal Pin",
        "subtitle": "White to move and pin the knight to the king",
        "fen": "r2qk2r/ppp2ppp/2n1bn2/3p4/3P4/2NBPN2/PPP2PPP/R2QK2R w KQkq - 0 8",
        "orientation": "white",
        "solution_uci": ["d3b5", "e8g8", "b5c6"],
        "hint": "Bring your light-squared bishop to b5."
    },
    {
        "id": "v_pin_2",
        "source": "Verified Tactics",
        "theme": "Pin",
        "rating": 1300,
        "title": "Rook Skewer on the Open File",
        "subtitle": "White to move and win the queen",
        "fen": "4k3/8/8/4q3/8/8/8/4R1K1 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["e1e5", "e8f7", "e5e4"],
        "hint": "Check the king along the e-file while attacking the queen."
    },
    {
        "id": "v_pin_3",
        "source": "Verified Tactics",
        "theme": "Pin",
        "rating": 1450,
        "title": "Exploiting the Pinned Defender",
        "subtitle": "White to move and win material",
        "fen": "3qk3/4n3/8/8/8/8/4R3/4K3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["e2e7", "d8e7", "e1f2"],
        "hint": "The e7-knight is pinned to the king—trade favorably or pile up."
    },
    {
        "id": "v_disc_1",
        "source": "Verified Tactics",
        "theme": "Discovered Attack",
        "rating": 1250,
        "title": "Discovered Check Wins the Queen",
        "subtitle": "White to move and unleash a discovered check",
        "fen": "4k3/4n3/8/3q4/8/8/4R3/4K3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["e2e7", "e8d8", "e7d7"],
        "hint": "Capture on e7 with check, then skewer or capture on the 7th rank."
    },
    {
        "id": "v_disc_2",
        "source": "Verified Tactics",
        "theme": "Discovered Attack",
        "rating": 1400,
        "title": "Greek Gift Sacrifice",
        "subtitle": "White to move and launch a mating attack",
        "fen": "r4rk1/pp1b1ppp/2n1p3/3pP3/3P4/2PB1N2/PP3PPP/R2Q1RK1 w - - 0 12",
        "orientation": "white",
        "solution_uci": ["d3h7", "g8h7", "f3g5", "h7g8", "d1h5"],
        "hint": "Sacrifice the bishop on h7 followed by Ng5+."
    },
    {
        "id": "v_disc_3",
        "source": "Verified Tactics",
        "theme": "Discovered Attack",
        "rating": 1500,
        "title": "Removing the Guard",
        "subtitle": "Black to move and break into White's kingside",
        "fen": "r1b1k2r/pppp1ppp/2n5/4p3/1bB1P1q1/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 6",
        "orientation": "black",
        "solution_uci": ["b4c3", "b2c3", "g4g2"],
        "hint": "Eliminate the c3-knight first so White loses control of the center."
    },
    {
        "id": "v_end_1",
        "source": "Verified Tactics",
        "theme": "Endgame",
        "rating": 1300,
        "title": "Three-Pawn Breakthrough",
        "subtitle": "White to move and force a passed pawn",
        "fen": "8/ppp5/8/PPP5/8/8/4K3/4k3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["b5b6", "c7b6", "a5a6"],
        "hint": "Push the center pawn b5-b6 to open a path for the wing pawn."
    },
    {
        "id": "v_end_2",
        "source": "Verified Tactics",
        "theme": "Endgame",
        "rating": 1450,
        "title": "Outside Passed Pawn Decoy",
        "subtitle": "White to move and promote",
        "fen": "8/6pp/8/P4k2/8/6PP/5K2/8 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["a5a6", "f5e6", "a6a7"],
        "hint": "Run the a-pawn down the board—Black's king is outside the square."
    },
    {
        "id": "v_end_3",
        "source": "Verified Tactics",
        "theme": "Endgame",
        "rating": 1550,
        "title": "Rook Cutoff",
        "subtitle": "White to move and cut off the Black king",
        "fen": "1K1k4/1P6/8/8/8/8/r7/4R3 w - - 0 1",
        "orientation": "white",
        "solution_uci": ["e1d1", "d8e7", "b8c7"],
        "hint": "Check on d1 to force the Black king away from c7."
    }
]


def parse_lichess_puzzle_payload(data):
    puzzle = data.get("puzzle", {})
    game = data.get("game", {})
    pgn_moves = game.get("pgn", "").split()
    initial_ply = puzzle.get("initialPly", 0)
    solution_uci = puzzle.get("solution", [])
    if not pgn_moves or not solution_uci:
        return None

    board = chess.Board()
    for san in pgn_moves[: initial_ply + 1]:
        board.push_san(san)

    verify_board = board.copy()
    for uci in solution_uci:
        mv = chess.Move.from_uci(uci)
        if mv not in verify_board.legal_moves:
            return None
        verify_board.push(mv)

    raw_themes = puzzle.get("themes", [])
    theme_map = {
        "fork": "Fork",
        "pin": "Pin",
        "skewer": "Pin",
        "backRankMate": "Back-Rank Mate",
        "discoveredAttack": "Discovered Attack",
        "endgame": "Endgame",
        "hangingPiece": "Hanging Piece",
        "mateIn1": "Back-Rank Mate",
        "mateIn2": "Back-Rank Mate",
    }
    display_theme = next((theme_map[t] for t in raw_themes if t in theme_map), "Fork")
    turn_label = "White" if board.turn == chess.WHITE else "Black"

    return {
        "id": "lichess_daily_" + str(puzzle.get("id", "today")),
        "source": "Lichess Daily Puzzle",
        "theme": display_theme,
        "rating": puzzle.get("rating", 1500),
        "title": f"Lichess Daily · {display_theme} ({puzzle.get('rating', 1500)})",
        "subtitle": f"{turn_label} to move and find the winning tactic",
        "fen": board.fen(),
        "orientation": "white" if board.turn == chess.WHITE else "black",
        "solution_uci": solution_uci,
        "hint": f"Calculate forcing moves ({len(solution_uci)} ply sequence)."
    }


def classify_tactic_theme(board, best_move):
    to_sq = best_move.to_square
    board_after = board.copy()
    board_after.push(best_move)

    if board_after.is_checkmate():
        return "Back-Rank Mate" if chess.square_rank(board_after.king(board_after.turn)) in (0, 7) else "Checkmate Tactic"

    attacked = board_after.attacks(to_sq)
    valuable_targets = 0
    for sq in attacked:
        target = board_after.piece_at(sq)
        if target and target.color == board_after.turn and target.piece_type in (
            chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.KING
        ):
            valuable_targets += 1
    if valuable_targets >= 2:
        return "Fork"

    if board_after.is_check():
        return "Discovered Attack"

    if board.is_capture(best_move) and not board.is_attacked_by(not board.turn, to_sq):
        return "Hanging Piece"

    if len(board.piece_map()) <= 12:
        return "Endgame"

    return "Pin"


def build_recommended_puzzles(username, games, scout_report=None):
    safe_user = "".join(c for c in username.lower() if c.isalnum() or c in ("-", "_"))
    latest_uuid = games[0].get("uuid", "latest") if games else "none"
    safe_latest = "".join(c for c in latest_uuid if c.isalnum() or c in ("-", "_"))
    puzzle_cache = os.path.join(CACHE_DIR, f"{safe_user}_puzzles_{safe_latest}.json")

    if os.path.exists(puzzle_cache):
        with open(puzzle_cache) as f:
            return json.load(f)

    weak_themes = []
    if scout_report:
        weak_themes = [t.lower() for t in scout_report.get("recommended_themes", [])]
        for st in scout_report.get("steps", []):
            if (st.get("category") or "").lower() == "weakness":
                weak_themes.append((st.get("title") or "").lower())

    mined = []

    for g in games[:10]:
        if len(mined) >= 6:
            break

        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))
        if not game:
            continue

        headers = game.headers
        white_name = headers.get("White", "White")
        black_name = headers.get("Black", "Black")
        is_white = white_name.lower() == username.lower()
        player_turn = chess.WHITE if is_white else chess.BLACK
        opponent = black_name if is_white else white_name
        orientation = "white" if is_white else "black"

        safe_game_uuid = "".join(c for c in g.get("uuid", "") if c.isalnum() or c in ("-", "_"))
        cached_game_path = os.path.join(CACHE_DIR, safe_game_uuid + ".json")

        if safe_game_uuid and os.path.exists(cached_game_path):
            with open(cached_game_path) as cf:
                cached_moves = json.load(cf)
            for idx_m, cm in enumerate(cached_moves):
                if (
                    cm.get("color") == ("White" if is_white else "Black")
                    and cm.get("cp_loss", 0) >= 160
                    and cm.get("best_score", 0) >= 180
                ):
                    prev_fen = chess.STARTING_FEN if idx_m == 0 else cached_moves[idx_m - 1]["fen"]
                    b_tmp = chess.Board(prev_fen)
                    try:
                        b_move = b_tmp.parse_san(cm["best_move"])
                        theme = classify_tactic_theme(b_tmp, b_move)
                        sol_uci = [b_move.uci()]
                        for step in cm.get("best_line", [])[1:3]:
                            sol_uci.append(step["from"] + step["to"])
                        matches_scout = any(
                            wt in theme.lower() or theme.lower() in wt for wt in weak_themes
                        )
                        mined.append({
                            "id": f"game_{safe_game_uuid}_{idx_m}",
                            "source": "Recommended From Scout" if matches_scout else "From Your Games",
                            "theme": theme,
                            "matches_scout": matches_scout,
                            "rating": 1400,
                            "title": f"Missed Tactic vs {opponent}",
                            "subtitle": f"Move {cm['move_number']} · {cm['color']} to move (You played {cm['move']})",
                            "fen": prev_fen,
                            "orientation": orientation,
                            "solution_uci": sol_uci,
                            "hint": f"Look for a {theme.lower()} starting with {cm['best_move'][0] if cm['best_move'][0].isupper() else 'a pawn move'}."
                        })
                        break
                    except Exception:
                        pass
            continue

        if engine is not None:
            board = game.board()
            moves = list(game.mainline_moves())
            for ply, played_move in enumerate(moves):
                if board.turn == player_turn and ply >= 12 and ply % 2 == (0 if is_white else 1):
                    info = engine.analyse(board, chess.engine.Limit(time=0.012))
                    pv = info.get("pv", [])
                    if pv:
                        best_move = pv[0]
                        best_cp = info["score"].pov(player_turn).score(mate_score=1000)

                        board_played = board.copy()
                        board_played.push(played_move)
                        played_info = engine.analyse(board_played, chess.engine.Limit(time=0.01))
                        played_cp = played_info["score"].pov(player_turn).score(mate_score=1000)
                        cp_loss = max(0, best_cp - played_cp)

                        if best_cp >= 180 and (cp_loss >= 160 or (played_move == best_move and best_cp >= 250)):
                            theme = classify_tactic_theme(board, best_move)
                            solution_uci = [m.uci() for m in pv[:3]]
                            best_san = board.san(best_move)
                            move_num = board.fullmove_number
                            missed = played_move != best_move
                            matches_scout = any(
                                wt in theme.lower() or theme.lower() in wt for wt in weak_themes
                            )
                            mined.append({
                                "id": f"game_{g.get('uuid', ply)}_{ply}",
                                "source": "Recommended From Scout" if matches_scout else "From Your Games",
                                "theme": theme,
                                "matches_scout": matches_scout,
                                "rating": 1400,
                                "title": ("Missed Tactic" if missed else "Winning Shot") + f" vs {opponent}",
                                "subtitle": f"Move {move_num} · {'White' if is_white else 'Black'} to move"
                                            + (f" (You played {board.san(played_move)})" if missed else " (Find your winning move!)"),
                                "fen": board.fen(),
                                "orientation": orientation,
                                "solution_uci": solution_uci,
                                "hint": f"Look for a {theme.lower()} starting with {best_san[0] if best_san[0].isupper() else 'a pawn move'}."
                            })
                            break
                board.push(played_move)

    mined.sort(key=lambda p: (not p.get("matches_scout", False)))

    if mined:
        with open(puzzle_cache, "w") as f:
            json.dump(mined, f)

    return mined


def fetch_verified_puzzle_batch(count=8, theme=None):
    results = []
    seen_ids = set()

    if not theme:
        try:
            res = eval_session.get(
                "https://lichess.org/api/puzzle/daily",
                headers={"Accept": "application/json"},
                timeout=1.5
            )
            if res.status_code == 200:
                parsed = parse_lichess_puzzle_payload(res.json())
                if parsed and parsed["id"] not in seen_ids:
                    seen_ids.add(parsed["id"])
                    results.append(parsed)
        except Exception:
            pass

    if not theme:
        try:
            res = eval_session.get(
                "https://api.chess.com/pub/puzzle",
                headers=CHESS_COM_HEADERS,
                timeout=1.5
            )
            if res.status_code == 200:
                data = res.json()
                game = chess.pgn.read_game(StringIO(data.get("pgn", "")))
                if game:
                    board = game.board()
                    uci_moves = [m.uci() for m in game.mainline_moves()]
                    if uci_moves:
                        pid = "chesscom_daily_" + str(abs(hash(board.fen())))
                        if pid not in seen_ids:
                            seen_ids.add(pid)
                            results.append({
                                "id": pid,
                                "source": "Chess.com Daily",
                                "theme": "Pin",
                                "rating": 1550,
                                "title": data.get("title", "Chess.com Daily Puzzle"),
                                "subtitle": ("White" if board.turn == chess.WHITE else "Black") + " to move",
                                "fen": board.fen(),
                                "orientation": "white" if board.turn == chess.WHITE else "black",
                                "solution_uci": uci_moves,
                                "hint": "Look for checks, captures, and forcing threats."
                            })
        except Exception:
            pass

    candidates = [
        dict(p) for p in VERIFIED_PUZZLE_BANK
        if not theme or p["theme"].lower() == theme.lower()
    ]
    if not candidates:
        candidates = [dict(p) for p in VERIFIED_PUZZLE_BANK]

    random.shuffle(candidates)
    for item in candidates:
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            results.append(item)
        if len(results) >= count:
            break

    return results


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

    # 1. Call analyze_game with 1 argument (pgn_text)
    analysis_moves = analyze_game(pgn_text)

    # 2. Compute player-specific stats, accuracy, and AI coach summary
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
    live_rating = extract_latest_rating(games, username)

    report = generate_scouting_report(
        username=username,
        games=games,
        stage=stage,
        target_elo=target_elo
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

@app.route("/api/puzzles/more")
def api_more_puzzles():
    theme = request.args.get("theme", "").strip()
    if theme in ("all", "recommended", ""):
        theme = None
    batch = fetch_verified_puzzle_batch(count=6, theme=theme)
    return jsonify({"puzzles": batch})


@app.route("/puzzles")
def puzzles_page():
    username = session.get("chess_username")
    recommended = []
    scout_summary = None

    if username:
        games = get_recent_games(username) or []
        safe_user = "".join(c for c in username.lower() if c.isalnum() or c in ("-", "_"))
        latest_uuid = games[0].get("uuid", "latest") if games else "none"
        safe_latest = "".join(c for c in latest_uuid if c.isalnum() or c in ("-", "_"))
        scout_cache = os.path.join(CACHE_DIR, f"{safe_user}_scout_stage1_{safe_latest}.json")

        scout_report = None
        if os.path.exists(scout_cache):
            with open(scout_cache) as f:
                scout_report = json.load(f)
                scout_summary = scout_report.get("overall_summary")

        if games:
            recommended = build_recommended_puzzles(username, games, scout_report)

    verified_batch = fetch_verified_puzzle_batch(count=8)
    all_puzzles = list(recommended) + verified_batch

    return render_template(
        "puzzles.html",
        username=username,
        puzzles=all_puzzles,
        recommended_count=len(recommended),
        scout_summary=scout_summary
    )


if __name__ == "__main__":
    app.run(debug=True)
