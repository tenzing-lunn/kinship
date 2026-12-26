"""Kinship in the browser, on this machine only: python app.py

Type a thought, get the three quotes, save one to a board with a line in your own words.
Everything you write is in notebook.db, next to this file. It is the only copy, and it is not in git.
"""
import datetime
import json
import pathlib
import random
import sqlite3
import threading
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from search import Judge, Resorted, describe, three, words

ROOT = pathlib.Path(__file__).resolve().parent
DB = ROOT / "notebook.db"
PORT = 4310
SCHEMA = """
create table if not exists thoughts (id integer primary key, at text, text text, error text);
create table if not exists results (id integer primary key, thought int, job text, text text, who text, url text,
                                    claim text, verdict text, unique (thought, job));
create table if not exists kept (id integer primary key, at text, result int, line text, board text, removed int default 0);
create table if not exists lists (thought int, job text, quotes text, directions text, picked int, other int, first text,
                                  choice text, chosen text, primary key (thought, job));
create table if not exists opened (at text, board text);  -- does anyone come back to a board?
"""
# lists: every quote Claude chose from, best match first, so the ones that lost are kept too. picked and other are places
# in that list: Claude's pick, and the quote shown beside it if there was one. first says which of the two was on top.
# choice is what the person tapped: picked, other or neither.
ONE_KEPT = """select kept.id, kept.at, kept.line, kept.board, r.id result, r.job, t.id thought, t.text thought_text,
                     coalesce(o.value ->> 'text', r.text) text, coalesce(o.value ->> 'who', r.who) who,
                     case when o.value is null then r.url else o.value ->> 'url' end url
              from kept join results r on r.id = kept.result join thoughts t on t.id = r.thought
              left join lists l on l.thought = r.thought and l.job = r.job and l.choice = 'other'
              left join json_each(l.quotes) o on o.key = l.other where not removed"""

pool = ThreadPoolExecutor()
engine = None  # a future: the models take about 10 seconds to load, and boards should not wait for them
one_at_a_time = threading.Lock()  # the models share one graphics chip
running = set()
hosts = set()  # other addresses this may answer to, besides this machine's own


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


def same(one, other):
    """Is this the same quote again, perhaps worded a little differently on another page?"""
    one, other = set(words(one)), set(words(other))
    return len(one & other) >= 0.6 * min(len(one), len(other))


def rival(rows, row):
    """The best match in the list that isn't Claude's pick, or the same quote again from another page."""
    for i, r in enumerate(rows):
        if not same(row["text"], r["text"]):
            return i


def ask(number, thought):
    """Find the three quotes, saving each as it is found. The page asks for them once a second, so closing the tab
    or reloading loses nothing."""
    pair_from = random.randrange(3)  # one spot per thought shows two quotes: this one, or the next that has two
    paired, shown = False, set()

    def found(job, row, claim=None, rows=(), directions=None):
        nonlocal paired
        picked = other = None
        if row and rows:
            picked = [r["id"] for r in rows].index(row["id"])
            if not paired and ["with", "against", "elsewhere"].index(job) >= pair_from:
                other = rival(rows, row)
        if other is not None:
            paired = True
            shown.add(rows[other]["id"])
        if job != "closest":  # before the result, so the page never sees a result without its pair
            sql("insert into lists (thought, job, quotes, directions, picked, other, first) values (?, ?, ?, ?, ?, ?, ?)",
                number, job, json.dumps([{"id": r["id"], "text": r["text"], "who": describe(r), "url": r["url"]} for r in rows]),
                json.dumps(directions), picked, other, random.choice(["picked", "other"]))
        text, who, url = (row["text"], describe(row), row["url"]) if row else (None, None, None)
        sql("insert into results (thought, job, text, who, url, claim) values (?, ?, ?, ?, ?, ?)",
            number, job, text, who, url, claim)

    close = []
    try:
        with one_at_a_time:
            search = engine.result()
            close = [row for row, _ in search.search(thought, 10)]
            for answer in three(search, Judge(), pool, thought, close, shown=shown):
                found(*answer)
    except Exception as error:  # signed out, offline, out of credit: say so in the page, don't lose the thought
        traceback.print_exc()
        sql("update thoughts set error = ? where id = ?", str(error)[:300], number)
        if close and not sql("select 1 from results where thought = ?", number):
            found("closest", close[0])
    finally:
        running.discard(number)


def pair(result):
    """The two quotes to choose between, in the order they are shown, or None."""
    rows = sql("select * from lists where thought = ? and job = ? and other is not null", result["thought"], result["job"])
    if not rows:
        return None
    quotes = json.loads(rows[0]["quotes"])
    order = ["picked", "other"] if rows[0]["first"] == "picked" else ["other", "picked"]
    return {"choice": rows[0]["choice"], "quotes": [quotes[rows[0][name]] | {"name": name} for name in order]}


def read(path):
    kind, _, name = path.partition("/")
    if kind == "home":
        return {"thoughts": sql("select id, at, text from thoughts order by id desc"),
                "boards": sql("""select board, count(*) count, max(at) at, line from kept
                                 where not removed group by board order by max(at) desc""")}
    if kind == "thought":
        thought = sql("select * from thoughts where id = ?", name)[0]
        return thought | {"running": thought["id"] in running,
                          "results": [r | {"pair": pair(r)} for r in sql("select * from results where thought = ?", name)],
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
    elif path == "choose":
        if body["choice"] not in ("picked", "other", "neither"):
            raise ValueError("Choose one of the two, or neither.")
        if sql("select 1 from kept where result = ?", body["result"]):  # the board shows the chosen quote
            raise ValueError("This one is saved to a board, so the choice can’t change.")
        sql("""update lists set choice = ?, chosen = ? where other is not null
               and (thought, job) = (select thought, job from results where id = ?)""", body["choice"], now(), body["result"])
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
        if self.headers.get("Host") not in {f"127.0.0.1:{PORT}", f"localhost:{PORT}"} | hosts:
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
