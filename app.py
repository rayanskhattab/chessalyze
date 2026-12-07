import json
import math
import os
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
import time
app = Flask(__name__)


_GAMES_CACHE = {}  # {username: (timestamp, games_list)}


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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = "/tmp/analysis_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "chessalyze-fallback-secret-key-9823749823"

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID") or ""
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

from concurrent.futures import ThreadPoolExecutor

CHESS_API_URL = "https://chess-api.com/v1"
chess_api_session = requests.Session()


def fetch_chess_api_eval(fen, depth=10):
    try:
        res = chess_api_session.post(
            CHESS_API_URL,
            json={"fen": fen, "depth": depth},
            timeout=4
        )
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        print("CHESS-API ERROR:", repr(e))
    return None


CHESS_COM_HEADERS = {
    "User-Agent": "Chessalyze/1.0 (contact: support@chessalyze.app)"
}


class CoachReport(BaseModel):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    training_recommendations: list[str]
    move_explanations: list[str]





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

        # Extract mainline moves with move numbers so Gemini can cite exact moves
        move_tokens = []
        if game:
            board = game.board()
            for ply, m in enumerate(game.mainline_moves()):
                if ply >= 80:  # Cap at 40 full moves per game to keep prompt fast & compact
                    move_tokens.append("...")
                    break
                if ply % 2 == 0:
                    move_tokens.append(str(ply // 2 + 1) + "." + board.san(m))
                else:
                    move_tokens.append(board.san(m))
                board.push(m)

        # Include cached Stockfish blunders/mistakes if this game was already analyzed
        cached_notes = ""
        safe_uuid = "".join(c for c in g.get("uuid", "") if c.isalnum() or c in ("-", "_"))
        cached_path = os.path.join(CACHE_DIR, safe_uuid + ".json")
        if safe_uuid and os.path.exists(cached_path):
            try:
                with open(cached_path) as cf:
                    cached_moves = json.load(cf)
                key_moments = [
                    str(m["move_number"]) + ("." if m["color"] == "White" else "...") + m["move"]
                    + "(" + m["classification"] + ", best " + m["best_move"] + ")"
                    for m in cached_moves
                    if m["color"] == color and m["classification"] in ("Blunder", "Mistake", "Best")
                ][:5]
                if key_moments:
                    cached_notes = " | Stockfish highlights: " + ", ".join(key_moments)
            except Exception:
                pass

        line = (
            "Game #" + str(idx) + ": " + username + " (" + color + ") vs "
            + opponent + " (" + str(opp_rating) + ") | " + outcome
            + " (" + termination + ") | Opening: " + opening_name
            + cached_notes + "\nMoves: " + " ".join(move_tokens)
        )
        digest_lines.append(line)

    record_str = f"{wins}W - {losses}L - {draws}D across {len(digest_lines)} games"
    return "\n\n".join(digest_lines), record_str


def generate_scouting_report(username, games):
    digest_text, record_str = build_25_game_digest(games, username)

    prompt = (
        "You are an elite chess coach creating an interactive 6-step visual walkthrough of "
        + username + "'s last " + str(len(games)) + " games.\n"
        + "Overall Record: " + record_str + ".\n\n"
        + "Review the games below and pick 6 pivotal moments (3 Strengths and 3 Weaknesses) from specific games.\n"
        + "CRITICAL: Use the exact Game # (1 to " + str(len(games)) + "), exact move_number, color ('White' or 'Black'), "
        + "and move_san from the move list so our board viewer jumps to that exact position.\n\n"
        + digest_text + "\n\n"
        + "Return JSON matching the schema:\n"
        + "- overall_summary: 2-sentence overview of " + username + "'s tendencies.\n"
        + "- record_summary: '" + record_str + "'\n"
        + "- steps: 6 steps alternating or grouped (3 with category='Strength', 3 with category='Weakness'). "
        + "For each step, write a punchy title, a concise 2-sentence 'why_it_matters' explanation, "
        + "and a concrete 1-2 sentence 'how_to_improve' action tip.\n"
        + "- opening_notes: 3 short takeaways about " + username + "'s White and Black openings."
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
                    "response_schema": ScoutingReport,
                },
            )
            data = json.loads(response.text)
            data["steps"] = enrich_scout_steps_with_boards(data.get("steps", []), games, username)
            data["ai_available"] = True
            return data
        except Exception as e:
            print("SCOUT GEMINI ERROR (" + model_name + "):", repr(e))

    return {
        "ai_available": False,
        "overall_summary": "The AI coach is temporarily busy. Please try again in a moment.",
        "record_summary": record_str,
        "steps": [],
        "opening_notes": []
    }
    
class PatternExample(BaseModel):
    opponent: str
    color: str
    result: str
    move_reference: str
    note: str


class PatternInsight(BaseModel):
    title: str
    description: str
    examples: list[PatternExample]


class ScoutingReport(BaseModel):
    overall_summary: str
    record_summary: str
    strengths: list[PatternInsight]
    weaknesses: list[PatternInsight]
    improvements: list[str]
    opening_notes: list[str]
class ScoutStep(BaseModel):
    category: str  # "Strength" or "Weakness"
    title: str
    game_number: int
    move_number: int
    color: str  # "White" or "Black"
    opponent: str
    result: str
    move_san: str
    why_it_matters: str
    how_to_improve: str

def enrich_scout_steps_with_boards(steps, games, username):
    enriched = []
    for step in steps:
        idx = step.get("game_number", 1) - 1
        if idx < 0 or idx >= len(games):
            idx = 0

        g = games[idx]
        pgn = g.get("pgn", "")
        game = chess.pgn.read_game(StringIO(pgn))

        fen = chess.STARTING_FEN
        from_sq = ""
        to_sq = ""
        orientation = "white"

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
                f_sq = chess.square_name(m.from_square)
                t_sq = chess.square_name(m.to_square)
                board.push(m)
                fen = board.fen()
                from_sq = f_sq
                to_sq = t_sq
                if cur_num == target_move_num and cur_turn == target_color:
                    break

        step_copy = dict(step)
        step_copy["fen"] = fen
        step_copy["from"] = from_sq
        step_copy["to"] = to_sq
        step_copy["orientation"] = orientation
        enriched.append(step_copy)

    return enriched

class ScoutingReport(BaseModel):
    overall_summary: str
    record_summary: str
    steps: list[ScoutStep]
    opening_notes: list[str]



def get_recent_games(username):
    gamesurl = "https://api.chess.com/pub/player/" + username.lower() + "/games/archives"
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
        if len(allgames) >= 50:
            break

    formatted_games = []
    for g in allgames[:50]:
        if not g.get("pgn"):
            continue
        is_white = g.get("white", {}).get("username", "").lower() == username.lower()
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


def analyze_game(pgn):
    game = chess.pgn.read_game(StringIO(pgn))
    board = game.board()
    moves = list(game.mainline_moves())

    # Collect all FENs (before each move + final position)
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

    # Query chess-api.com concurrently (8 workers keeps it fast without rate-limiting)
    with ThreadPoolExecutor(max_workers=4) as pool:
        eval_results = list(pool.map(fetch_chess_api_eval, fens))

    def parse_white_cp(data):
        if not data:
            return 0
        mate = data.get("mate")
        if mate is not None:
            return 1000 if mate > 0 else -1000
        return int(round(float(data.get("eval", 0.0)) * 100))

    analysis = []
    for i, pos in enumerate(step_meta):
        before_data = eval_results[i] or {}
        after_data = eval_results[i + 1] or {}

        before_white_cp = parse_white_cp(before_data)
        after_white_cp = parse_white_cp(after_data)

        best_score = before_white_cp if pos["turn"] == chess.WHITE else -before_white_cp
        played_score = after_white_cp if pos["turn"] == chess.WHITE else -after_white_cp
        cp_loss = max(best_score - played_score, 0)

        # Convert UCI continuationArr from chess-api into SAN + FEN steps for "Show Best Line"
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

        best_san = before_data.get("san") or (best_line[0]["move"] if best_line else pos["san"])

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
            return data
        except Exception as e:
            print("GEMINI ERROR (" + model_name + "):", repr(e))

    return {
        "ai_available": False,
        "summary": "The AI coach is temporarily busy. Stockfish analysis is loaded below.",
        "strengths": [],
        "weaknesses": [],
        "training_recommendations": [],
        "move_explanations": []
    }


@app.route("/analyze", methods=["POST", "GET"])
def analyze():
    if request.method == "POST":
        uuid = request.form.get("uuid", "").strip()
        pgn = request.form.get("pgn", "")
        if not uuid or not pgn:
            return redirect("/games")

        username = session.get("chess_username", "")
        game_meta = extract_pgn_context(pgn, username)
        player_color = game_meta["player_color"]

        safe_uuid = "".join(c for c in uuid if c.isalnum() or c in ("-", "_"))
        filename = os.path.join(CACHE_DIR, safe_uuid + ".json")
        coach_filename = os.path.join(CACHE_DIR, safe_uuid + "_" + player_color.lower() + "_coach.json")

        if os.path.exists(filename):
            with open(filename) as f:
                analysis = json.load(f)
            if not analysis or "best_line" not in analysis[0]:
                analysis = analyze_game(pgn)
                with open(filename, "w") as f:
                    json.dump(analysis, f)
        else:
            analysis = analyze_game(pgn)
            with open(filename, "w") as f:
                json.dump(analysis, f)

        stats = {
            "Best": 0,
            "Excellent": 0,
            "Good": 0,
            "Inaccuracy": 0,
            "Mistake": 0,
            "Blunder": 0,
        }

        player_moves = [move for move in analysis if move["color"] == player_color]
        accuracy = compute_player_accuracy(player_moves)

        for move in player_moves:
            stats[move["classification"]] += 1

        if os.path.exists(coach_filename) and analysis and "explanation" in analysis[0]:
            with open(coach_filename) as f:
                coach = json.load(f)
        else:
            coach = generate_coach_report(analysis, stats, accuracy, game_meta)
            explanations = coach.get("move_explanations", [])

            for i, move in enumerate(analysis):
                if i < len(explanations) and explanations[i]:
                    move["explanation"] = explanations[i]
                else:
                    move["explanation"] = (
                        move["classification"] + " move (" + move["move"]
                        + "). Engine preferred " + move["best_move"] + "."
                    )

            if coach.get("ai_available"):
                with open(filename, "w") as f:
                    json.dump(analysis, f)
                with open(coach_filename, "w") as f:
                    json.dump(coach, f)

        return render_template(
            "analysis.html",
            analysis=analysis,
            stats=stats,
            accuracy=accuracy,
            coach=coach,
            player_color=player_color.lower(),
            game_meta=game_meta
        )

    return redirect("/games")


def generate_scouting_report(username, games):
    digest_text, record_str = build_25_game_digest(games, username)

    prompt = (
        "You are an elite chess coach creating an interactive 6-step visual walkthrough of "
        + username + "'s last " + str(len(games)) + " games.\n"
        + "Overall Record: " + record_str + ".\n\n"
        + "Review the games below and pick 6 pivotal moments (3 Strengths and 3 Weaknesses) from specific games.\n"
        + "CRITICAL: Use the exact Game # (1 to " + str(len(games)) + "), exact move_number, color ('White' or 'Black'), "
        + "and move_san from the move list so our board viewer jumps to that exact position.\n\n"
        + digest_text + "\n\n"
        + "Return JSON matching the schema:\n"
        + "- overall_summary: 2-sentence overview of " + username + "'s tendencies.\n"
        + "- record_summary: '" + record_str + "'\n"
        + "- steps: 6 steps alternating or grouped (3 with category='Strength', 3 with category='Weakness'). "
        + "For each step, write a punchy title, a concise 2-sentence 'why_it_matters' explanation, "
        + "and a concrete 1-2 sentence 'how_to_improve' action tip.\n"
        + "- opening_notes: 3 short takeaways about " + username + "'s White and Black openings."
    )

    fallback_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]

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
            data["steps"] = enrich_scout_steps_with_boards(data.get("steps", []), games, username)
            data["ai_available"] = True
            return data
        except Exception as e:
            print("SCOUT GEMINI ERROR (" + model_name + "):", repr(e))

    return {
        "ai_available": False,
        "overall_summary": "The AI coach is temporarily busy. Please try again in a moment.",
        "record_summary": record_str,
        "steps": [],
        "opening_notes": []
    }


@app.route("/scout", methods=["GET", "POST"])
def scout_games():
    username = session.get("chess_username")
    if not username:
        return redirect("/")

    games = get_recent_games(username)
    if not games:
        return redirect("/")

    sample = games[:25]
    latest_uuid = sample[0].get("uuid", "latest") if sample else "none"
    safe_user = "".join(c for c in username.lower() if c.isalnum() or c in ("-", "_"))
    safe_latest = "".join(c for c in latest_uuid if c.isalnum() or c in ("-", "_"))
    cache_path = os.path.join(CACHE_DIR, f"{safe_user}_scout_steps_{safe_latest}.json")

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            report = json.load(f)
    else:
        report = generate_scouting_report(username, sample)
        if report.get("ai_available"):
            with open(cache_path, "w") as f:
                json.dump(report, f)

    return render_template(
        "scout.html",
        username=username,
        game_count=len(sample),
        report=report
    )
if __name__ == "__main__":
    app.run(debug=True)
