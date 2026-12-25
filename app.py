"""Kinship in the browser, on this machine only: python app.py

Type a thought, get the three quotes, keep one on a board with a line in your own words.
Everything you write is in notebook.db, next to this file. It is the only copy, and it is not in git.
"""
import datetime
import json
import pathlib
import sqlite3
import threading
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from search import Judge, Resorted, describe, three

ROOT = pathlib.Path(__file__).resolve().parent
DB = ROOT / "notebook.db"
PORT = 4310
SCHEMA = """
create table if not exists thoughts (id integer primary key, at text, text text, error text);
create table if not exists results (id integer primary key, thought int, job text, text text, who text, url text,
                                    claim text, verdict text, unique (thought, job));
create table if not exists kept (id integer primary key, at text, result int, line text, board text, removed int default 0);
create table if not exists opened (at text, board text);  -- does anyone come back to a board?
"""
ONE_KEPT = """select kept.id, kept.at, kept.line, kept.board, r.id result, r.job, r.text, r.who, r.url, t.id thought, t.text thought_text
              from kept join results r on r.id = kept.result join thoughts t on t.id = r.thought where not removed"""

pool = ThreadPoolExecutor()
engine = None  # a future: the models take about 10 seconds to load, and boards should not wait for them
one_at_a_time = threading.Lock()  # the models share one graphics chip
running = set()


def sql(query, *values):
    """Run one statement. Returns the rows as dicts, or the new row's id for an insert."""
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    try:
        with db:
            cursor = db.execute(query, values)
            return cursor.lastrowid if query.startswith("insert") else [dict(r) for r in cursor]
    finally:
        db.close()


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def ask(number, thought):
    """Find the three quotes, saving each as it is found. The page asks for them once a second, so closing the tab
    or reloading loses nothing."""
    def found(job, row, claim=None):
        text, who, url = (row["text"], describe(row), row["url"]) if row else (None, None, None)
        sql("insert into results (thought, job, text, who, url, claim) values (?, ?, ?, ?, ?, ?)",
            number, job, text, who, url, claim)

    close = []
    try:
        with one_at_a_time:
            search = engine.result()
            close = [row for row, _ in search.search(thought, 10)]
            for job, row, claim in three(search, Judge(), pool, thought, close):
                found(job, row, claim)
    except Exception as error:  # signed out, offline, out of credit: say so in the page, don't lose the thought
        traceback.print_exc()
        sql("update thoughts set error = ? where id = ?", str(error)[:300], number)
        if close and not sql("select 1 from results where thought = ?", number):
            found("closest", close[0])
    finally:
        running.discard(number)


def read(path):
    kind, _, name = path.partition("/")
    if kind == "home":
        return {"thoughts": sql("select id, at, text from thoughts order by id desc"),
                "boards": sql("""select board, count(*) count, max(at) at, line from kept
                                 where not removed group by board order by max(at) desc""")}
    if kind == "thought":
        thought = sql("select * from thoughts where id = ?", name)[0]
        return thought | {"running": thought["id"] in running,
                          "results": sql("select * from results where thought = ?", name),
                          "kept": sql(ONE_KEPT + " and t.id = ?", name)}
    if kind == "board":
        sql("insert into opened values (?, ?)", now(), name)
        return sql(ONE_KEPT + " and kept.board = ? order by kept.id desc", name)
    raise LookupError(path)


def write(path, body):
    if path == "ask":
        thought = body["thought"].strip()
        if not thought:
            raise ValueError("Type a thought first.")
        number = sql("insert into thoughts (at, text) values (?, ?)", now(), thought)
        running.add(number)
        threading.Thread(target=ask, args=(number, thought), daemon=True).start()
        return {"id": number}
    if path == "verdict":
        sql("update results set verdict = ? where id = ?", body["verdict"], body["result"])
    elif path == "remove":
        sql("update kept set removed = ? where id = ?", int(body["removed"]), body["id"])
    elif path == "keep":
        line, board = body["line"].strip(), " ".join(body["board"].split())
        if not line or not board:
            raise ValueError("A line of your own and a board are both needed.")
        if "id" in body:
            sql("update kept set line = ?, board = ? where id = ?", line, board, body["id"])
            return {"id": body["id"]}
        return {"id": sql("insert into kept (at, result, line, board) values (?, ?, ?, ?)", now(), body["result"], line, board)}
    else:
        raise LookupError(path)
    return {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def start(self, status, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def reply(self, action):
        # Other websites open in the same browser must not be able to read the notebook or spend money.
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.start(403)
        try:
            status, answer = 200, action()
        except ValueError as error:
            status, answer = 400, {"error": str(error)}
        except (LookupError, TypeError):
            status, answer = 404, {"error": "That isn't here."}
        self.start(status)
        self.wfile.write(json.dumps(answer).encode())

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self.reply(lambda: read(unquote(self.path[5:])))
        if self.path != "/":
            return self.start(404)
        self.start(200, "text/html")
        self.wfile.write((ROOT / "app.html").read_bytes())

    def do_POST(self):
        def action():
            if self.headers.get("Content-Type") != "application/json":  # another site's page can't send this
                raise ValueError("JSON only")
            return write(self.path[5:], json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.reply(action)


def main():
    global engine
    address = f"http://localhost:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:  # already open: just show it
        return webbrowser.open(address)
    for statement in SCHEMA.split(";\n"):
        sql(statement)
    engine = pool.submit(Resorted)
    print(f"Kinship is open at {address}\nClose this window to quit.")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
