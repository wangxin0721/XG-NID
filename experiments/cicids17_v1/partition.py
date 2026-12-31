"""Keep every connected component of tuple reuse and identical graph inputs intact."""
from array import array
from collections import Counter

PARTS = ("train", "val", "sealed")
WEIGHTS = (8, 1, 1)


def create(db):
    db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, sid TEXT UNIQUE, tuple_hash TEXT, "
               "fp TEXT, y INTEGER, grp INTEGER)")


def partition(db):
    n = db.execute("SELECT count(*) FROM samples").fetchone()[0]
    if not n:
        raise ValueError("No eligible matched flows")
    parent = array("L", range(n+1))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    audit = {}
    for col in ("tuple_hash", "fp"):
        db.execute(f"CREATE INDEX idx_{col} ON samples({col})")
        prev, first, repeats = None, None, 0
        for key, i in db.execute(f"SELECT {col},id FROM samples ORDER BY {col},id"):
            if key != prev:
                prev, first = key, i
            else:
                a, b = root(first), root(i)
                parent[max(a, b)] = min(a, b)
                repeats += 1
        audit[col + "_repeated_rows"] = repeats
    db.executemany("UPDATE samples SET grp=? WHERE id=?", ((root(i), i) for i in range(1, n+1)))
    db.execute("CREATE INDEX by_group ON samples(grp)")
    db.execute("CREATE TABLE freq AS SELECT y, count(*) AS freq FROM samples GROUP BY y")
    db.execute("CREATE UNIQUE INDEX freq_y ON freq(y)")
    # Each mixed component belongs to the stratum of its rarest family, ties by class id.
    db.execute("CREATE TABLE components AS SELECT grp, min(sid) AS gid, count(*) AS size, "
               "min(freq*100+y)%100 AS stratum FROM samples JOIN freq USING(y) GROUP BY grp")
    db.execute("CREATE TABLE assignment(grp INTEGER PRIMARY KEY, part TEXT)")
    totals = Counter(dict(db.execute("SELECT stratum,sum(size) FROM components GROUP BY stratum")))
    filled, groups = Counter(), Counter()
    for group, y, size in db.execute("SELECT grp,stratum,size FROM components "
                                     "ORDER BY stratum,size DESC,gid"):
        # Largest group trains, two independent groups reserve validation and sealed support.
        k = groups[y]
        if k >= 3:
            k = max(range(3), key=lambda j: totals[y]*WEIGHTS[j] - 10*filled[y, j])
        db.execute("INSERT INTO assignment VALUES (?,?)", (group, PARTS[k]))
        groups[y] += 1
        filled[y, k] += size
    db.execute("CREATE UNIQUE INDEX comp_group ON components(grp)")
    db.execute("CREATE VIEW split AS SELECT sid,gid,part,y,fp,tuple_hash FROM samples "
               "JOIN components USING(grp) JOIN assignment USING(grp)")
    for field in ("tuple_hash", "fp", "gid"):
        if db.execute(f"SELECT 1 FROM split GROUP BY {field} HAVING min(part)<>max(part) LIMIT 1").fetchone():
            raise ValueError("Cross-partition overlap")
    audit["groups"] = sum(groups.values())
    audit["largest_group"] = db.execute("SELECT max(size) FROM components").fetchone()[0]
    audit["conflicting_graphs"] = db.execute("SELECT count(*) FROM (SELECT fp FROM samples "
                                             "GROUP BY fp HAVING min(y)<>max(y))").fetchone()[0]
    audit["sizes"] = dict(db.execute("SELECT part,count(*) FROM split GROUP BY part"))
    audit["dev_support"] = {part: dict(db.execute("SELECT y,count(*) FROM split WHERE part=? GROUP BY y",
                                                 (part,))) for part in PARTS[:2]}
    return audit
