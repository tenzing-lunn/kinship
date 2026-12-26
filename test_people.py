"""Can one person see, change or fake another's things? Uses a throwaway database and a stand-in search: python test_people.py"""
import http.client
import json
import pathlib
import tempfile
import threading
import time

from urllib.parse import quote

import app
import people

folder = tempfile.TemporaryDirectory()
app.DB, app.PORT = pathlib.Path(folder.name) / "test.db", 4399
people.webbrowser.open = lambda url: None


class Search:
    def search(self, thought, k):
        return [(row(i), 1.0) for i in range(3)]


def row(i):
    return {"id": f"q/{i}", "kind": "quote", "title": f"Person {i}", "source_line": "", "text": f"{'abc'[i]}{i} words{i} here{i}", "url": f"https://example.org/{i}"}


def three(engine, judge, pool, thought, close, shown=None):
    for i, job in enumerate(("with", "against", "elsewhere")):
        yield job, close[i], None, close, None


app.three, app.Judge = three, lambda: None
threading.Thread(target=people.main, args=(Search, "https://kinship.example"), daemon=True).start()
time.sleep(1)


def call(key, path, body=None, host="localhost:4399", kind="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", 4399)
    c.request("POST" if body is not None else "GET", "/api/" + quote(path), json.dumps(body) if body is not None else None,
              {"Host": host, "Content-Type": kind, "Cookie": f"kinship={key}"})
    r = c.getresponse()
    data = r.read()
    return r.status, json.loads(data) if data else None


def ok(*args, **more):
    status, answer = call(*args, **more)
    assert status == 200, (args, status, answer)
    return answer


def no(*args, **more):
    status, answer = call(*args, **more)
    assert status in (400, 403, 404), ("should be refused", args, status, answer)


JOIN = {"name": "x", "choices": False, "letters": False}
boss = app.sql("select key from people where owner")[0]["key"]
no(boss, "home")  # nothing before joining
ok(boss, "join", JOIN)
ann, bob = (ok(boss, "invite", {"note": n})["key"] for n in ("ann", "bob"))
for key in (ann, bob):
    ok(key, "join", JOIN)
assert ok("made-up", "me") == {}


def ask(key, thought):
    number = ok(key, "ask", {"thought": thought})["id"]
    while (t := ok(key, f"thought/{number}"))["running"]:
        time.sleep(0.05)
    assert not t["error"] and len(t["results"]) == 3, t
    return t


secret = ask(ann, "ann's secret thought")
plain = next(r for r in secret["results"] if not r["pair"])
both = next(r for r in secret["results"] if r["pair"])


def test_private_things_stay_private():
    kept = ok(ann, "keep", {"result": plain["id"], "line": "mine", "board": "ann's board"})["id"]
    assert len(ok(ann, "board/ann's board")) == 1 and ok(ann, "home")["boards"][0]["count"] == 1
    assert ok(bob, "home") == {"thoughts": [], "boards": []} and ok(bob, "board/ann's board") == []
    for key in (bob, boss, "made-up", ""):
        no(key, f"thought/{secret['id']}")
        no(key, "verdict", {"result": plain["id"], "verdict": "no"})
        no(key, "choose", {"result": both["id"], "choice": "other"})
        no(key, "keep", {"result": plain["id"], "line": "a", "board": "b"})
        no(key, "keep", {"id": kept, "line": "a", "board": "b"})
        no(key, "remove", {"id": kept, "removed": True})
        no(key, "letter", {"result": plain["id"], "body": "a", "name": "", "send": True})
    for path, body in [("review", None), ("gaps", None), ("invite", {"note": "x"}), ("feature", {"quote": "q/0"}), ("decide", {"id": 1, "yes": True}), ("author", {"id": 1})]:
        no(ann, path, body)
    no(ann, "me", host="evil.example")
    no(ann, "settings", JOIN, kind="text/plain")


def test_a_letter_is_public_only_after_a_yes():
    quote = ok(ann, "letter", {"result": plain["id"], "body": "private words", "name": "", "send": False})["quote"]
    no(bob, "quote/" + quote)
    letter = ok(ann, "mine")[0]["id"]
    assert ok(boss, "review")["letters"] == []  # private means the owner's page doesn't show it either
    ok(ann, "send", {"id": letter})
    assert ok(bob, "letters")["letters"] == []
    waiting = ok(boss, "review")["letters"]
    assert len(waiting) == 1 and "ann" not in json.dumps(waiting) and "person" not in waiting[0]
    assert ok(boss, "author", {"id": letter})["note"] == "ann"
    for key in (ann, bob):
        no(key, "author", {"id": letter})
        no(key, "decide", {"id": letter, "yes": True})
    ok(boss, "decide", {"id": letter, "yes": True})
    seen = ok(bob, "quote/" + quote)["letters"]
    assert [(l["body"], l["name"], l["mine"]) for l in seen] == [("private words", None, 0)]
    assert not {"person", "key", "note"} & set(seen[0])  # nothing in the answer says who wrote it
    for path in ("send", "unsend", "erase"):
        no(bob, path, {"id": letter})
    ok(bob, "keep", {"letter": letter, "line": "hit me", "board": "letters"})
    assert ok(bob, "board/letters")[0]["body"] == "private words"
    ok(bob, "report", {"id": letter})
    assert ok(bob, "letters")["letters"] == [] and ok(bob, "board/letters") == []  # hidden everywhere at once
    ok(boss, "decide", {"id": letter, "yes": True})
    ok(boss, "feature", {"quote": quote})
    assert ok(bob, "letters")["featured"]["id"] == quote
    ok(bob, "letter", {"quote": quote, "body": "bob answers", "name": "Bob", "send": True})


def test_writing_back_answers_the_quote_that_was_chosen():
    ok(ann, "choose", {"result": both["id"], "choice": "other"})
    other = next(q for q in both["pair"]["quotes"] if q["name"] == "other")
    assert ok(ann, "letter", {"result": both["id"], "body": "b", "name": "", "send": False})["quote"] == other["id"]
    ok(ann, "keep", {"result": both["id"], "line": "l", "board": "two"})
    assert ok(ann, "board/two")[0]["text"] == other["text"]


def test_gaps():
    ok(ann, "verdict", {"result": plain["id"], "verdict": "no"})
    no(ann, "gaps")
    assert ok(boss, "gaps") == {"thoughts": [], "hidden": 1}  # ann never said her thoughts may be read
    ok(ann, "settings", JOIN | {"choices": True})
    seen = ok(boss, "gaps")
    assert seen["hidden"] == 0 and seen["thoughts"][0]["missed"] == [{"job": plain["job"], "empty": 0}] and "ann" not in seen["thoughts"][0]
    app.sql("update results set text = null, verdict = null where id = ?", plain["id"])
    assert len(ok(boss, "gaps")["thoughts"]) == (plain["job"] != "against")  # no claim, so nothing to argue with
    app.sql("update results set text = ? where id = ?", plain["text"], plain["id"])
    ok(ann, "settings", JOIN)
    assert ok(boss, "gaps") == {"thoughts": [], "hidden": 0}


def test_limits():
    no(ann, "letter", {"result": plain["id"], "body": "x" * 10001, "name": "", "send": True})
    no(ann, "ask", {"thought": "  "})
    app.sql("insert into thoughts (at, text, person) select ?, 'filler', people.id from people, json_each(?) where note = 'bob'",
            app.now(), json.dumps(list(range(people.A_DAY))))
    no(bob, "ask", {"thought": "one too many"})
    before = len(ok(ann, "home")["thoughts"])
    try:
        no(ann, "ask", {"thought": "x", "more": "x" * 100_000})
    except ConnectionError:  # hung up on without reading it all
        pass
    assert len(ok(ann, "home")["thoughts"]) == before
    people.ALL_A_DAY = people.A_DAY
    no(ann, "ask", {"thought": "one too many for everyone"})


def test_on_the_web():
    ok(ann, "me", host="kinship.example")
    for host, secure in (("kinship.example", True), ("localhost:4399", False)):  # the key never travels unencrypted
        c = http.client.HTTPConnection("127.0.0.1", 4399)
        c.request("GET", "/i/" + ann, headers={"Host": host})
        cookie = c.getresponse().getheader("Set-Cookie")
        assert "HttpOnly" in cookie and ("Secure" in cookie) == secure
    app.sql("update thoughts set error = 'org 123 has no credit' where id = ?", secret["id"])
    assert ok(ann, f"thought/{secret['id']}")["error"] == "error"  # nothing about the owner's account
    assert "waiting" not in ok(ann, "me") and ok(boss, "me")["address"] == "https://kinship.example"


def test_leaving_deletes_everything():
    no(boss, "leave", {})
    bobs = app.sql("select count(*) n from letters")[0]["n"] - len(ok(ann, "mine"))
    ok(ann, "leave", {})
    assert ok(ann, "me") == {}
    assert app.sql("select count(*) n from letters")[0]["n"] == bobs and ok(bob, "board/letters") == []
    data = app.DB.read_bytes()
    for words in (b"ann's secret thought", b"private words", b"ann's board"):
        assert words not in data, words
    assert ok(bob, "mine")[0]["body"] == "bob answers"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name)
