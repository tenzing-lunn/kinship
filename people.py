"""Kinship for several people: python people.py

Everyone gets a private link, which is also their key: no passwords. They have their own thoughts and boards, and can
write back to any quote. A letter is public only after the owner (whoever runs this) approves it.
It answers only this machine, unless it is told its web address: python people.py https://kinship.example
Something in front of it has to receive the https traffic and pass it on: see server/.
Everything is in people.db, apart from the notebook.db that app.py uses. The search itself is app.py's.
"""
import json
import os
import pathlib
import secrets
import sqlite3
import sys
import threading
import webbrowser
from http.cookies import SimpleCookie
from http.server import ThreadingHTTPServer
from urllib.parse import unquote

import app
from app import now, sql

ROOT = pathlib.Path(__file__).resolve().parent
app.DB, app.PORT = ROOT / "people.db", 4320
A_DAY, ALL_A_DAY = 30, 100  # thoughts per person, and for everyone together: each one costs about 2 cents
address = None  # the web address, if it has one
SCHEMA = """
-- choices and letters: may these train a model?
create table if not exists people (id integer primary key, key text unique, note text, owner int default 0, name text, joined text,
                                   choices int default 0, letters int default 0);
create table if not exists thoughts (id integer primary key, at text, text text, error text, person int);
-- a quote from a result, or someone's letter
create table if not exists kept (id integer primary key, at text, result int, line text, board text, removed int default 0,
                                 person int, letter int);
create table if not exists opened (at text, board text, person int);
create table if not exists quotes (id text primary key, text text, who text, url text, featured text);
create table if not exists letters (id integer primary key, at text, person int, quote text, body text, name text, state text, public text);
"""  # state: private, waiting (for the owner), public, declined, or reported (hidden until the owner looks)
LETTER = """select l.id, l.at, l.body, l.name, l.state, l.public, l.person = ? mine, q.id quote, q.text, q.who, q.url
            from letters l join quotes q on q.id = l.quote where """
KEPT = """select k.id, k.at, k.line, k.board, k.result, k.letter, r.job, t.id thought, t.text thought_text,
                 l.body, l.name, l.quote, coalesce(q.text, o.value ->> 'text', r.text) text,
                 coalesce(q.who, o.value ->> 'who', r.who) who,
                 case when q.id is not null then q.url when o.value is null then r.url else o.value ->> 'url' end url
          from kept k left join results r on r.id = k.result left join thoughts t on t.id = r.thought
          left join lists on lists.thought = r.thought and lists.job = r.job and lists.choice = 'other'
          left join json_each(lists.quotes) o on o.key = lists.other
          left join letters l on l.id = k.letter left join quotes q on q.id = l.quote
          where not k.removed and k.person = ? and (k.letter is null or l.state = 'public' or l.person = k.person)"""
# What the library couldn't answer: nothing was found, or the person said the quote missed. A thought with no claim in it
# has nothing to argue with, so an empty "against" is not the library's fault then.
GAPS = """select t.id, t.at, t.text, r.job, r.text is null empty, p.owner or p.choices readable
          from results r join thoughts t on t.id = r.thought join people p on p.id = t.person
          left join lists l on l.thought = r.thought and l.job = r.job
          where t.error is null and r.job != 'closest' and (r.verdict = 'no' or l.choice = 'neither'
                or (r.text is null and (r.job != 'against' or r.claim is not null))) order by t.id desc, r.id"""


def one(query, *values):
    """The only row, or "That isn't here": also the answer for someone else's things, so nobody learns they exist."""
    rows = sql(query, *values)
    if not rows:
        raise LookupError(query)
    return rows[0]


def text(value, most, empty):
    value = value.strip()
    if not value:
        raise ValueError(empty)
    if len(value) > most:
        raise ValueError(f"That is {len(value)} characters. The most is {most}.")
    return value


def shown(result):
    """The library quote a result shows: Claude's pick, or the other one if the person preferred it."""
    row = one("select * from lists where thought = ? and job = ?", result["thought"], result["job"])
    place = row["other"] if row["choice"] == "other" else row["picked"]
    return None if place is None else json.loads(row["quotes"])[place]


def read(me, path):
    kind, _, name = path.partition("/")
    if kind == "me":
        return {k: me[k] for k in ("name", "owner", "joined", "choices", "letters")} | (
            {"address": address, "waiting": sql("select count(*) n from letters where state in ('waiting', 'reported')")[0]["n"]} if me["owner"] else {}) if me else {}
    if not me or not me["joined"]:
        raise LookupError(path)
    who = me["id"]
    if kind == "home":
        boards = {}
        for k in sql(KEPT + " order by k.id desc", who):
            boards.setdefault(k["board"], {"board": k["board"], "count": 0, "at": k["at"], "line": k["line"]})["count"] += 1
        return {"thoughts": sql("select id, at, text from thoughts where person = ? order by id desc", who),
                "boards": list(boards.values())}
    if kind == "thought":
        thought = one("select * from thoughts where id = ? and person = ?", name, who)
        if thought["error"] and not me["owner"]:  # the details are about the owner's Claude account
            thought["error"] = "error"
        running = thought["id"] in app.running  # before the results: the other way round could miss the last one
        results = sql("select * from results where thought = ?", name)
        for r in results:
            r["pair"] = app.pair(r)
            quote = r["text"] and r["job"] != "closest" and shown(r)
            r["written"] = quote and sql("select quote, count(*) count from letters where quote = ? and state = 'public'", quote["id"])[0]
        return thought | {"running": running, "results": results, "kept": sql(KEPT + " and t.id = ?", who, name)}
    if kind == "board":
        pieces = sql(KEPT + " and k.board = ? order by k.id desc", who, name)
        if pieces:
            sql("insert into opened (at, board, person) values (?, ?, ?)", now(), name, who)
        return pieces
    if kind == "letters":
        featured = sql("select * from quotes where featured is not null order by featured desc limit 1")
        return {"featured": featured[0] if featured else None,
                "letters": sql(LETTER + "l.state = 'public' order by l.public desc limit 50", who)}
    if kind == "quote":  # only quotes someone has published a letter to, that are featured, or that I wrote to
        quote = one("""select * from quotes where id = ? and (featured is not null or exists
                       (select 1 from letters where quote = quotes.id and (state = 'public' or person = ?)))""", name, who)
        return quote | {"letters": sql(LETTER + "l.quote = ? and (l.state = 'public' or l.person = ?) order by l.id desc", who, name, who)}
    if kind == "mine":
        return sql(LETTER + "l.person = ? order by l.id desc", who, who)
    if kind == "review" and me["owner"]:  # never says who wrote a letter
        return {"letters": sql(LETTER + "l.state in ('waiting', 'reported') order by l.id", who),
                "people": sql("select id, note, name, joined, key from people where not owner order by id"),
                "wrote": sql("select count(distinct person) n from letters where person not in (select id from people where owner)")[0]["n"]}
    if kind == "gaps" and me["owner"]:  # only thoughts Kinship may learn from can be read; the rest are only counted
        rows, thoughts = sql(GAPS), {}
        for r in rows:
            if r["readable"]:
                thoughts.setdefault(r["id"], {"at": r["at"], "text": r["text"], "missed": []})["missed"].append({"job": r["job"], "empty": r["empty"]})
        return {"thoughts": list(thoughts.values()), "hidden": len({r["id"] for r in rows if not r["readable"]})}
    raise LookupError(path)


def write(me, path, body):
    if not me:
        raise LookupError(path)
    who = me["id"]
    if path in ("join", "settings"):
        name = text(body["name"], 60, "What should Kinship call you?")
        sql("update people set name = ?, choices = ?, letters = ?, joined = coalesce(joined, ?) where id = ?",
            name, int(body["choices"]), int(body["letters"]), now(), who)
        return {}
    if not me["joined"]:
        raise LookupError(path)

    def my_result():
        return one("select r.* from results r join thoughts t on t.id = r.thought where r.id = ? and t.person = ?", body["result"], who)

    if path == "ask":
        thought = text(body["thought"], 1000, "Type a thought first.")
        if sql("select count(*) n from thoughts where person = ? and at >= ?", who, now()[:10])[0]["n"] >= A_DAY:
            raise ValueError(f"That’s {A_DAY} thoughts today, which is the most for now. Come back tomorrow.")
        if sql("select count(*) n from thoughts where at >= ?", now()[:10])[0]["n"] >= ALL_A_DAY:
            raise ValueError("Kinship has answered all it can today. Come back tomorrow.")
        number = sql("insert into thoughts (at, text, person) values (?, ?, ?)", now(), thought, who)
        app.running.add(number)
        threading.Thread(target=app.ask, args=(number, thought), daemon=True).start()
        return {"id": number}
    if path in ("verdict", "choose"):
        my_result()
        return app.write(path, body)
    if path == "keep":
        line = text(body["line"], 1000, "A line of your own is needed.")
        board = " ".join(text(body["board"], 200, "A board is needed.").split())
        if "id" in body:
            one("select 1 from kept where id = ? and person = ?", body["id"], who)
            sql("update kept set line = ?, board = ? where id = ?", line, board, body["id"])
            return {"id": body["id"]}
        if "letter" in body:
            one("select 1 from letters where id = ? and (state = 'public' or person = ?)", body["letter"], who)
        else:
            my_result()
        return {"id": sql("insert into kept (at, result, letter, line, board, person) values (?, ?, ?, ?, ?, ?)",
                          now(), body.get("result"), body.get("letter"), line, board, who)}
    if path == "remove":
        one("select 1 from kept where id = ? and person = ?", body["id"], who)
        sql("update kept set removed = ? where id = ?", int(body["removed"]), body["id"])
        return {}
    if path == "letter":
        words = text(body["body"], 10000, "Write something first.")
        name = body["name"].strip()[:60] or None
        if "quote" in body:
            quote = read(me, "quote/" + body["quote"])["id"]
        else:
            found = shown(my_result())
            quote = found["id"]
            sql("insert into quotes (id, text, who, url) values (?, ?, ?, ?) on conflict do nothing", quote, found["text"], found["who"], found["url"])
        sql("insert into letters (at, person, quote, body, name, state) values (?, ?, ?, ?, ?, ?)",
            now(), who, quote, words, name, "waiting" if body["send"] else "private")
        return {"quote": quote}
    if path in ("send", "unsend", "erase"):  # my own letter
        one("select 1 from letters where id = ? and person = ?", body["id"], who)
        if path == "erase":
            sql("delete from kept where letter = ?", body["id"])
            sql("delete from letters where id = ?", body["id"])
        else:
            sql("update letters set state = ?, public = null where id = ?", "waiting" if path == "send" else "private", body["id"])
        return {}
    if path == "report":  # hidden at once, then the owner decides
        one("select 1 from letters where id = ? and state = 'public'", body["id"])
        sql("update letters set state = 'reported' where id = ?", body["id"])
        return {}
    if path == "leave":
        return leave(me)
    if me["owner"]:
        if path == "decide":
            one("select 1 from letters where id = ? and state in ('waiting', 'reported', 'public')", body["id"])
            sql("update letters set state = ?, public = ? where id = ?", "public" if body["yes"] else "declined", now() if body["yes"] else None, body["id"])
            return {}
        if path == "author":  # for when someone may be in danger; the letter form says this is possible
            return one("select note, name from people where id = (select person from letters where id = ? and state in ('waiting', 'reported'))", body["id"])
        if path == "feature":
            one("select 1 from quotes where id = ?", body["quote"])
            sql("update quotes set featured = ? where id = ?", now(), body["quote"])
            return {}
        if path == "invite":
            key = secrets.token_urlsafe(24)
            sql("insert into people (key, note) values (?, ?)", key, text(body["note"], 60, "Who is it for?"))
            return {"key": key}
    raise LookupError(path)


def leave(me):
    """Delete a person and everything they wrote, public letters included. All of it or none of it."""
    if me["owner"]:
        raise ValueError("You run Kinship, so your account can’t be deleted from here.")
    who = me["id"]
    if any(t["id"] in app.running for t in sql("select id from thoughts where person = ?", who)):
        raise ValueError("A search is still running. Try again in a moment.")
    db = sqlite3.connect(app.DB)
    try:
        with db:
            for query in ("delete from kept where person = ? or letter in (select id from letters where person = ?1)",
                          "delete from letters where person = ?",
                          "delete from results where thought in (select id from thoughts where person = ?)",
                          "delete from lists where thought in (select id from thoughts where person = ?)",
                          "delete from thoughts where person = ?", "delete from opened where person = ?", "delete from people where id = ?"):
                db.execute(query.replace("= ? or", "= ?1 or"), (who,))
            # a quote only they wrote to would show what they were reading
            db.execute("delete from quotes where featured is null and id not in (select quote from letters)")
        db.execute("vacuum")  # deleted and edited text stays in the file's empty space until the file is rebuilt
    finally:
        db.close()
    return {}


class Handler(app.Handler):
    timeout = 30  # seconds: someone who connects and says nothing can't hold a place for ever

    def me(self):
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get("kinship")
        found = cookie and sql("select * from people where key = ?", cookie.value)
        return found[0] if found else None

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self.reply(lambda: read(self.me(), unquote(self.path[5:])))
        if self.path.startswith("/i/"):  # a private link: remember who this is, and take the key out of the address
            self.send_response(303)
            if sql("select 1 from people where key = ?", self.path[3:]):
                self.send_header("Set-Cookie", f"kinship={self.path[3:]}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000"
                                 + ("; Secure" if self.headers.get("Host") in app.hosts else ""))
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Location", "/")
            return self.end_headers()
        if self.path != "/":
            return self.start(404)
        self.start(200, "text/html")
        self.wfile.write((ROOT / "people.html").read_bytes())

    def do_POST(self):
        def action():
            if self.headers.get("Content-Type") != "application/json":  # another site's page can't send this
                raise ValueError("JSON only")
            size = int(self.headers["Content-Length"])
            if not 0 <= size <= 100_000:  # the longest letter is 10,000 characters
                raise ValueError("That is too long.")
            return write(self.me(), self.path[5:], json.loads(self.rfile.read(size)))
        self.reply(action)


def main(engine=app.Resorted, web=None):
    global address
    if web:
        address = web.rstrip("/")
        app.hosts.add(address.removeprefix("https://"))
    server = ThreadingHTTPServer((os.environ.get("KINSHIP_LISTEN", "127.0.0.1"), app.PORT), Handler)
    for statement in (SCHEMA + app.SCHEMA).split(";\n"):
        sql(statement)
    if not sql("select 1 from people where owner"):
        sql("insert into people (key, note, owner) values (?, 'owner', 1)", os.environ.get("KINSHIP_OWNER_KEY") or secrets.token_urlsafe(24))
    app.engine = app.pool.submit(engine)
    here = f"http://localhost:{app.PORT}"
    print(f"Kinship for several people is open at {address or here}\nClose this window to quit.")
    webbrowser.open(f"{here}/i/{sql('select key from people where owner')[0]['key']}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(web=sys.argv[1] if len(sys.argv) > 1 else None)
