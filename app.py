from fileinput import filename
from multiprocessing.util import info
from urllib import response
from uuid import uuid4
from flask import Flask, render_template, request 
import json
import os
import requests
import chess
import chess.pgn
import chess.engine
from io import StringIO
from google import genai
from flask import Flask, render_template, request, session, redirect, jsonify
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-in-prod")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID")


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
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

app = Flask(__name__)
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
stockfish_path = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")
engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

os.makedirs("analysis_cache", exist_ok=True)
def get_recent_games(username):
    headers = {
                "User-Agent": "ChessAnalyzerAI/1.0 (learning project)"
    }
    gamesurl = f"https://api.chess.com/pub/player/{username}/games/archives"
    gamesresponse = requests.get(gamesurl, headers=headers)
    gamesdata = gamesresponse.json()
    latest_archive = gamesdata["archives"][-1]
    latest_response = requests.get(latest_archive, headers=headers)
    latest_data = latest_response.json()
    games = latest_data["games"]
    archives = gamesdata["archives"]
    reverse_archives = archives[::-1]
    allgames = []
    for archive in reverse_archives:
        archiveresponse = requests.get(archive, headers=headers)
        archivedata = archiveresponse.json()
        monthlygames = archivedata["games"]
        allgames.extend(monthlygames)
        recent_games = allgames[:50]
        if len(allgames) >= 50:
                    break
    return recent_games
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
    username = None
    if request.method == "POST":
        headers = {
            "User-Agent": "ChessAnalyzerAI/1.0 (learning project)"
        }
        username = request.form["username"]
        username = request.form["username"]
        profileurl = f"https://api.chess.com/pub/player/{username}"
        profileresponse = requests.get(profileurl, headers=headers) 
        profiledata = profileresponse.json() 
        recent_games = get_recent_games(username)

        for game in recent_games:
            display_games = []
        for game in recent_games:
            if game["white"]["username"].lower() == username.lower():
                opponent = game["black"]["username"]
                opponent_rating = game["black"]["rating"]
                result = game["white"]["result"]
            else:
                opponent = game["white"]["username"]
                opponent_rating = game["white"]["rating"]
                result = game["black"]["result"]
            game_info = {
                "white": game["white"]["username"],
                "black": game["black"]["username"],
                "white_rating": game["white"]["rating"],
                "black_rating": game["black"]["rating"],
                "white_result": game["white"]["result"],
                "black_result": game["black"]["result"],
                "time_class": game["time_class"],
                "opponent": opponent,
                "opponent_rating": opponent_rating,
                "result": result,
                "time_class": game["time_class"],
                "uuid": game["uuid"],
                "pgn": game["pgn"]
            }
            display_games.append(game_info)
        

        return render_template("index.html", username=profiledata["username"], title=profiledata.get("title", ""), followers=profiledata["followers"], location=profiledata.get("location", "Unknown"), avatar=profiledata.get("avatar", "/static/default-avatar.png"),
        games=display_games)
    else:
        return render_template("index.html")
    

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
def generate_coach_report(analysis, stats, accuracy):
    
    critical_moves = [
    move for move in analysis
    if move["classification"] in ("Blunder", "Mistake", "Inaccuracy")
]
    prompt = f"""
You are a professional chess coach.

Game Accuracy:
{accuracy}

Statistics:
{stats}

Critical Moves:
{critical_moves}

Give:
- A short summary
- Three strengths
- Three weaknesses
- Three training recommendations

"""
    try:
        response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

        return {
        "summary": response.text,
        "strengths": [],
        "weaknesses": [],
        "training_recommendations": []
    }

    except Exception as e:
        print(e)

        return {"summary": "The AI coach is temporarily unavailable. Please try again in a few minutes.",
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
        analysis=analysis, stats=stats, accuracy=accuracy, coach=coach
    )    
    else:
        return render_template("analysis.html")


if __name__ == "__main__":
    app.run(debug=True)


