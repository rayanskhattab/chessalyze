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
        f"{i + 1}. {m['move_number']}. {'...' if m['color'] == 'Black' else ''}{m['move']} "
        f"({m['classification']}, best: {m['best_move']}, eval: {m['evaluation']:+.2f})"
        for i, m in enumerate(analysis)
    ]

    prompt = f"""
You are a friendly, sharp chess coach reviewing a game.
Game Accuracy: {accuracy}%
Move Stats: {stats}

Full Move List ({len(analysis)} half-moves):
{chr(10).join(compact_moves)}

Return:
1. summary: A concise 2-3 sentence overview of the game.
2. strengths: 3 specific things played well.
3. weaknesses: 3 specific areas to improve.
4. training_recommendations: 3 actionable practice drills.
5. move_explanations: A list of EXACTLY {len(analysis)} strings—one brief, insightful 1-sentence coaching note for each half-move in exact order (index 0 = first half-move, etc.), explaining why the move worked or what the best move accomplished.
"""

    fallback_models = [
        "gemini-3.5-flash-lite",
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
            return data
        except Exception as e:
            print(f"GEMINI ERROR ({model_name}):", repr(e))
            time.sleep(1)

    return {
        "ai_available": False,
        "summary": "The AI coach is temporarily busy due to high server demand. Stockfish analysis is ready—try again in a minute for full AI commentary.",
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
        loading=True,
        analysis=[],
        stats={"Best": 0, "Excellent": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0},
        accuracy=0,
        coach={"summary": "", "strengths": [], "weaknesses": [], "training_recommendations": []}
    )

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    uuid = session.get("pending_uuid")
    pgn_path = f"analysis_cache/{uuid}.pgn" if uuid else ""

    if not uuid or not os.path.exists(pgn_path):
        return jsonify({"error": "No game selected. Please pick a game again."}), 400

    with open(pgn_path) as f:
        pgn = f.read()

    filename = f"analysis_cache/{uuid}.json"
    coach_filename = f"analysis_cache/{uuid}_coach.json"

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

    if analysis and "explanation" in analysis[0] and os.path.exists(coach_filename):
        with open(coach_filename) as f:
            coach = json.load(f)
    else:
        coach = generate_coach_report(analysis, stats, accuracy)
        explanations = coach.get("move_explanations", [])

        for i, move in enumerate(analysis):
            move["explanation"] = (
                explanations[i]
                if i < len(explanations) and explanations[i]
                else f"{move['classification']} move ({move['move']}). Engine preferred {move['best_move']}."
            )
        if analysis and "explanation" in analysis[0] and os.path.exists(coach_filename):
            with open(coach_filename) as f:
                coach = json.load(f)
        else:
            coach = generate_coach_report(analysis, stats, accuracy)
            explanations = coach.get("move_explanations", [])

        for i, move in enumerate(analysis):
            move["explanation"] = (
                explanations[i]
                if i < len(explanations) and explanations[i]
                else f"{move['classification']} move ({move['move']}). Engine preferred {move['best_move']}."
            )

        if coach.get("ai_available"):
            with open(filename, "w") as f:
                json.dump(analysis, f)
            with open(coach_filename, "w") as f:
                json.dump(coach, f)

        with open(filename, "w") as f:
            json.dump(analysis, f)
        with open(coach_filename, "w") as f:
            json.dump(coach, f)

    return jsonify({
        "analysis": analysis,
        "stats": stats,
        "accuracy": accuracy,
        "coach": coach
    })
    
if __name__ == "__main__":
    app.run(debug=True)
