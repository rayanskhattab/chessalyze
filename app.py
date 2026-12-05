import json
import os
from io import StringIO
import time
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
engine.configure({"Hash": 16, "Threads": 1})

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
    moves = list(game.mainline_moves())
    positions = []

    # Evaluate each position once
    for move in moves:
        info = engine.analyse(board, chess.engine.Limit(time=0.02))
        best_move = info["pv"][0]
        positions.append({
            "fen": board.fen(),
            "turn": board.turn,
            "san": board.san(move),
            "best_san": board.san(best_move),
            "best_score": info["score"].pov(board.turn).score(mate_score=1000),
            "white_score": info["score"].white().score(mate_score=1000),
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
        })
        board.push(move)

    # Evaluate final position once
    final_info = engine.analyse(board, chess.engine.Limit(time=0.02))
    final_white_score = final_info["score"].white().score(mate_score=1000)

    analysis = []
    for i, pos in enumerate(positions):
        move_number = i // 2 + 1
        color = "White" if pos["turn"] == chess.WHITE else "Black"

        # White score after this move is the next position's white_score
        after_white_score = (
            positions[i + 1]["white_score"]
            if i + 1 < len(positions)
            else final_white_score
        )
        played_score = after_white_score if pos["turn"] == chess.WHITE else -after_white_score
        cp_loss = max(pos["best_score"] - played_score, 0)

        # Board FEN after move is next position's FEN (or final board FEN)
        after_fen = positions[i + 1]["fen"] if i + 1 < len(positions) else board.fen()

        analysis.append({
            "move_number": move_number,
            "color": color,
            "move": pos["san"],
            "best_move": pos["best_san"],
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

from pydantic import BaseModel


class CoachReport(BaseModel):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    training_recommendations: list[str]
    move_explanations: list[str]

def generate_coach_report(analysis, stats, accuracy):
    compact_moves = [
        f"{i + 1}.{m['move']}({m['classification']},best:{m['best_move']},eval:{m['evaluation']:+.1f})"
        for i, m in enumerate(analysis)
    ]

    prompt = f"""
You are a sharp chess coach. Accuracy: {accuracy}%. Stats: {stats}.
Moves ({len(analysis)} total): {" ".join(compact_moves)}

Return JSON:
- summary: 2-sentence game overview.
- strengths: 3 short bullet points.
- weaknesses: 3 short bullet points.
- training_recommendations: 3 short drills.
- move_explanations: EXACTLY {len(analysis)} ultra-concise coaching notes (max 12 words each) in exact order.
"""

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
            print(f"GEMINI ERROR ({model_name}):", repr(e))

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

        os.makedirs("analysis_cache", exist_ok=True)
        with open(f"analysis_cache/{uuid}.pgn", "w") as f:
            f.write(pgn)

        session["pending_uuid"] = uuid
        return redirect("/analyze")

    uuid = session.get("pending_uuid")
    if not uuid or not os.path.exists(f"analysis_cache/{uuid}.pgn"):
        return redirect("/games")

    return render_template(
        "analysis.html",
        uuid=uuid,
        loading=True,
        analysis=[],
        stats={"Best": 0, "Excellent": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0},
        accuracy=0,
        coach={"summary": "", "strengths": [], "weaknesses": [], "training_recommendations": []}
    )
fetch("/api/analyze", { method: "POST" })
    .then(async res => {
        const text = await res.text();
        let data;
        try {
            data = JSON.parse(text);
        } catch {
            throw new Error(`Server returned HTML (${res.status}) instead of JSON. Check Render logs.`);
        }
        if (!res.ok) {
            throw new Error(data.error || `Server error (${res.status})`);
        }
        return data;
    })
    .then(data => {
        populateAnalysisUI(data);
        if (loader) loader.classList.add("hidden");
    })
    .catch(err => {
        if (statusText) {
            statusText.textContent = err.message;
            statusText.style.color = "#ff7b7b";
        }
        console.error("Analysis fetch failed:", err);
    });
if __name__ == "__main__":
    app.run(debug=True)
