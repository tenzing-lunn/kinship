"""Filter library.parquet down to searchable rows. Run scan_pages.py first.

Writes data/rows.parquet   kept rows: id, source, kind, title, source_line, section, text, url
       data/dropped.parquet  dropped rows with the reason, so the filter can be audited
"""
import pathlib
import re

import duckdb
import pyarrow as pa

ROOT = pathlib.Path(__file__).resolve().parent
LIBRARY = ROOT.parent / "design-library/index/library.parquet"

PERSON = r"(?i)\b(births|deaths|living people)\b|^people | from "
SCREEN = (r"(?i)\b(films?|tv|television|video games?|games|anime|manga|cartoons?|animated|web series|sitcoms?|shows|"
          r"webcomics|comics|comic strips?|soap operas?|musicals?|fictional|radio)\b")
BOOK = r"(?i)\b(novels|books|literary works|plays|poems)$"  # a book series that also has films or games stays
SCREEN_SECTION = r"(?i)^((story )?dialogues?|taglines?|(voice )?cast)$"
SCREEN_TITLE = r"(?i)^(fictional last words|last words in |(last|first) lines in |list of films)|\((film|tv series|video game)\)$"
INDEX_TITLE = r"^List of people by name|\(disambiguation\)$"

# Words that are common in one language and rare in the others. Shared words ("me", "a", "in", "die") are left out.
ENGLISH = set("the and of to is that it you for with not are was this have but they be we my your his her their what "
              "who when will would can there from by as at which if all has our don't it's i'm".split())
FOREIGN = set("le les des est une dans que qui pour pas sur je nous vous ce et il elle der das und ist nicht ein eine "
              "ich mit den von zu auf wir sie el los las una por con para como pero es del se lo che di della non per "
              "sono nel gli più het een van niet dat och att det som är inte ut cum sed quod esse nec quam aut enim "
              "não uma os ama bir ve bu ja ei se on".split()) - ENGLISH - {"on"}
# Not used against FOREIGN, only to spot text with no English at all.
MORE_ENGLISH = ENGLISH | set("an so no me him them she do does did up out more than some how why never every man men make "
                             "must one only can't isn't very like know get than then love life these those am been "
                             "had into just now could should may much most any too us on or were through before after over".split())
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SPEAKER = re.compile(r"(?:^|[.!?…\"”)\]] ?)[A-Z][\w.'’-]*(?: [A-Z][\w.'’-]*){0,3}: ")
REFERENCE = re.compile(r"\b(1[4-9]|20)\d\d\b|\b(p|pp|ch|vol|act|chapter|book|line|letter|speech|interview)\b", re.I)
LABEL = re.compile(r"^(literal |english |free |rough )*(translation|translated|equivalent|meaning)[^:]{0,30}: *", re.I)
CITATION = re.compile(r"^[^.!?]*\(?\b(?:1[4-9]|20)\d\d\)?\W*$")


def text_problem(text):
    """Why this text is unusable on its own, or None."""
    words = [w.lower().replace("’", "'") for w in WORD.findall(text)]
    if len(SPEAKER.findall(text)) >= 2:
        return "dialogue: speaker turns"
    letters = [ch for ch in text if ch.isalpha()]
    # An English quote with the Greek or Russian in brackets after it is still English.
    if sum(ord(ch) > 0x24F for ch in letters) > 0.2 * len(letters) and len(ENGLISH.intersection(words)) < 3:
        return "non-English: other script"
    if (sum(w in FOREIGN for w in words) > sum(w in ENGLISH for w in words)
            or len(words) >= 6 and not any(w in MORE_ENGLISH for w in words)):
        return "non-English: function words"
    if len(words) < 4:
        return "fragment: under 4 words"
    if text[0].islower():
        return "fragment: starts mid-sentence"
    if CITATION.match(text) and len(words) < 25:
        return "fragment: citation, not a quote"
    return None


def translation(source_line):
    """The English version of a foreign quote, when Wikiquote gives one on the line below."""
    text = LABEL.sub("", source_line or "").strip()
    if re.match(r"(transliteration|romanization|original|who|source|note)\b[^:]{0,20}:", text, re.I):
        return None
    return text if len(text) >= 20 and not REFERENCE.search(text) and text_problem(text) is None else None


def main():
    db = duckdb.connect()
    db.execute("set memory_limit='2GB'")
    db.execute(f"""
        create table pages as
        select title,
               len(list_filter(categories, lambda c: regexp_matches(c, '{PERSON}'))) > 0 as person,
               len(list_filter(categories, lambda c: regexp_matches(c, '{SCREEN}')
                                                     and not regexp_matches(c, '(?i)adapted'))) > 0
                 or regexp_matches(templates::varchar, '(?i)imdb title|cast listing')
                 or regexp_matches(title, '{SCREEN_TITLE}') as screen,
               len(list_filter(categories, lambda c: regexp_matches(c, '{BOOK}')
                                                     and not regexp_matches(c, '(?i)based on|comic'))) > 0 as book,
               regexp_matches(title, '{INDEX_TITLE}') as name_index,
               list_contains(categories, 'Days') as day,
               list_contains(templates, 'italic title') as work
        from '{ROOT}/data/pages.parquet'""")
    db.execute(f"""
        create table lib as
        select row_number() over () as n, l.id, l.source,
               case when l.source = 'wikiquote' then l.title  -- the library cut BookSum titles at the first "."
                    when l.title = 'Dr' then 'Dr. Jekyll and Mr. Hyde'
                    when l.title = 'Mrs' then 'Mrs. Warren''s Profession' else l.title end as title,
               coalesce(s.fixed_text, l.text) as text, l.tags[1] as section, s.source_line, l.url,
               coalesce(p.person, false) as person, coalesce(p.day, false) as day, coalesce(p.name_index, false) as name_index,
               case when l.source = 'booksum' then 'summary' when p.person and l.title not like 'Quotes about %' then 'person'
                    when p.work then 'work' else 'topic' end as kind,
               coalesce(not p.person and not p.book and (p.screen or bool_or(regexp_matches(l.tags[1], '{SCREEN_SECTION}'))
                                                      over (partition by l.source, l.title)), false) as screen
        from '{LIBRARY}' l left join pages p on l.source = 'wikiquote' and p.title = l.title
             left join '{ROOT}/data/sources.parquet' s on s.id = l.id
        where l.source in ('wikiquote', 'booksum')""")

    rows = db.execute("select n, source, text, source_line, day, name_index, screen, section from lib order by n").fetchall()
    section = re.compile(SCREEN_SECTION)
    reasons, english = [], {}
    for n, source, text, source_line, day, name_index, screen, sec in rows:
        reason = None
        if source == "booksum":  # clean English prose already; only stubs are a problem
            reason = "fragment: summary under 100 characters" if len(text) < 100 else None
        elif day or "(UTC)" in text:
            reason = "not a quote: editor votes and signatures"
        elif name_index:
            reason = "not a quote: index page"
        elif screen or section.match(sec or ""):
            reason = "dialogue: film, TV, game or comic page"
        else:
            reason = text_problem(text)
            if reason and reason.startswith("non-English") and (better := translation(source_line)):
                english[n], reason = better, None
        reasons.append(reason)
    db.register("r", pa.table({"n": [r[0] for r in rows], "reason": pa.array(reasons, pa.string())}))

    db.register("t", pa.table({"n": pa.array(english, pa.int64()), "english": pa.array(english.values(), pa.string())}))
    db.execute("update lib set source_line = lib.text, text = t.english from t where t.n = lib.n")
    print(f"foreign quotes replaced by their English translation: {len(english):,}")

    # Same words twice: keep the copy on the person's page, then a work's page, then a topic page.
    db.execute("""
        create table final as
        select lib.*, coalesce(reason, case when row_number() over (
                   partition by reason is null, lib.source, regexp_replace(lower(text), '[^\\w]+', '', 'g')
                   order by case kind when 'person' then 0 when 'work' then 1 else 2 end, n) > 1
                 then 'duplicate' end) as reason
        from lib join r using (n)""")
    keep = "id, source, kind, title, source_line, section, text, url"
    db.execute(f"copy (select {keep} from final where reason is null order by n) to '{ROOT}/data/rows.parquet'")
    db.execute(f"copy (select {keep}, reason from final where reason is not null order by n) to '{ROOT}/data/dropped.parquet'")

    for source, total in db.execute("select source, count(*) from final group by 1 order by 2 desc").fetchall():
        print(f"\n{source}: {total:,} rows")
        for reason, k in db.execute("select reason, count(*) from final where source = ? group by 1 order by 2 desc",
                                    [source]).fetchall():
            print(f"  {k:>8,}  {reason or 'KEPT'}")
    print("\nkept by kind:", db.execute("select kind, count(*) from final where reason is null group by 1 order by 2 desc").fetchall())


if __name__ == "__main__":
    main()
