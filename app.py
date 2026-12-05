import json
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

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "chessalyze-fallback-secret-key-9823749823"

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

stockfish_path = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")
engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

os.makedirs("analysis_cache", exist_ok=True)

CHESS_COM_HEADERS = {
    "User-Agent": "Chessalyze/1.0 (contact: support@chessalyze.app)"
}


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
    url = f"https://api.chess.com/pub/player/{username.lower()}"
    res = requests.get(url, headers=CHESS_COM_HEADERS, timeout=10)
    if res.status_code != 200:
        return None
    return res.json()


def get_recent_games(username):
    gamesurl = f"https://api.chess.com/pub/player/{username.lower()}/games/archives"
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
        monthlygames = archivedata.get("games", [])[::-1]  # Newest games first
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
    analysis = []

    for i, move in enumerate(game.mainline_moves()):
        move_number = i // 2 + 1
        info = engine.analyse(board, chess.engine.Limit(time=0.03))

        best_move = info["pv"][0]
        best_san_move = board.san(best_move)
        san_move = board.san(move)

        played_board = board.copy()
        played_board.push(move)
        played_info = engine.analyse(played_board, chess.engine.Limit(time=0.03))

        best_score = info["score"].pov(board.turn).score(mate_score=1000)
        played_score = played_info["score"].pov(board.turn).score(mate_score=1000)
        white_eval = played_info["score"].white().score(mate_score=1000)

        cp_loss = max(best_score - played_score, 0)
        classification = classify_move(cp_loss)
        color = "White" if board.turn == chess.WHITE else "Black"
        from_square = chess.square_name(move.from_square)
        to_square = chess.square_name(move.to_square)

        board.push(move)
        analysis.append({
            "move_number": move_number,
            "color": color,
            "move": san_move,
            "best_move": best_san_move,
            "best_score": best_score,
            "played_score": played_score,
            "cp_loss": cp_loss,
            "classification": classification,
            "fen": board.fen(),
            "evaluation": white_eval / 100,
            "from": from_square,
            "to": to_square
        })
    return analysis


from pydantic import BaseModel

class CoachReport(BaseModel):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    training_recommendations: list[str]


def generate_coach_report(analysis, stats, accuracy):
    critical_moves = [
        {
            "move_number": m["move_number"],
            "color": m["color"],
            "played": m["move"],
            "best": m["best_move"],
            "cp_loss": m["cp_loss"],
            "classification": m["classification"]
        }
        for m in analysis
        if m["classification"] in ("Blunder", "Mistake", "Inaccuracy")
    ][:12]

    prompt = f"""
You are a professional chess coach reviewing a game.
Game Accuracy: {accuracy}%
Move Stats: {stats}
Key Mistakes: {critical_moves}

Provide a concise summary, 3 specific strengths, 3 weaknesses, and 3 actionable training recommendations.
"""
    try:
        response = client.models.generate_content(
            model="models/gemini-3.5-flash-lite",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": CoachReport,
            },
        )
        return json.loads(response.text)
    except Exception as e:
        print("GEMINI ERROR:", repr(e))
        return {
            "summary": f"AI coach error: {type(e).__name__}. Check Render logs for details.",
            "strengths": [],
            "weaknesses": [],
            "training_recommendations": []
        }

@app.route("/analyze", methods=["POST", "GET"])
def analyze():
    if request.method == "POST":
        uuid = request.form["uuid"]
        pgn = request.form["pgn"]

        filename = f"analysis_cache/{uuid}.json"

        if os.path.exists(filename):
            with open(filename) as f:
                analysis = json.load(f)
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

        white_moves = [move for move in analysis if move["color"] == "White"]

        total_cp_loss = sum(move["cp_loss"] for move in white_moves)
        average_cp_loss = total_cp_loss / len(white_moves) if len(white_moves) > 0 else 0
        accuracy = max(0, round(100 - average_cp_loss / 2, 1))

        for move in white_moves:
            stats[move["classification"]] += 1

        coach = generate_coach_report(analysis, stats, accuracy)

        return render_template(
            "analysis.html",
            analysis=analysis,
            stats=stats,
            accuracy=accuracy,
            coach=coach
        )
    else:
        return redirect("/games")


if __name__ == "__main__":
    app.run(debug=True)
