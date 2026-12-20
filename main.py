#!/usr/bin/env python3
"""Shortest path through a grid maze.

Reads one maze from stdin and prints the length (in steps) of the
shortest 4-directional path from 'S' to 'E', or -1 if there is none.

Canonical input is one row of the maze per line, '#' for walls and
'.' for open cells, e.g.

    S....
    .###.
    ....E

A leading "rows cols" header line, space/comma separated cells, CRLF
line endings and a few alternate wall glyphs are also accepted.

Speed strategy (the entry is ranked by total CPU time over many
mazes, so the algorithm adapts to the maze structure):

* The grid is kept flat in a bytearray with a one-cell wall padding
  row above and below; the newline at the end of each row is
  translated to a wall byte, so neighbour lookups need no bounds or
  column checks at all.
* A short breadth-first probe from E runs first.  If E sits in a
  small enclosed pocket the probe exhausts it and proves "no path"
  immediately instead of searching the whole maze from S.
* Open mazes (low wall density) are solved with A* using the
  Manhattan heuristic and a bucket queue keyed by f = g + h.
  Buckets are LIFO stacks, which gives the depth-first tie-breaking
  that lets A* walk almost straight to E on open ground.  If A*
  expands implausibly many cells (a sign of a barrier / no path),
  it gives up and plain BFS takes over.
* Dense mazes (corridor / perfect mazes) are solved with plain
  level-by-level BFS over a list grid, which has the cheapest
  per-cell cost in Python.
"""

import sys

WALL = 35  # ord('#')
PROBE_MARK = 2

# Newlines become walls so row ends act as sentinels.
_SENTINEL_TABLE = bytes.maketrans(b"\n\r", b"##")


def _normalize(data):
    """Return maze bytes with uniform rows, or None if unusable."""
    data = data.strip(b"\r\n")
    if not data:
        return None

    # Optional header line such as "12 30" (rows cols).
    nl = data.find(b"\n")
    if nl > 0:
        first = data[:nl].strip()
        rest = data[nl + 1:]
        if (
            first
            and rest
            and b"S" not in first
            and b"E" not in first
            and b"#" not in first
        ):
            body = first.replace(b",", b" ").split()
            if body and all(part.isdigit() for part in body):
                rest_lines = rest.count(b"\n") + (
                    0 if rest.endswith(b"\n") else 1
                )
                if len(body) >= 2 or int(body[0]) == rest_lines:
                    data = rest.strip(b"\r\n")

    # Alternate start/goal glyphs.
    if b"S" not in data or b"E" not in data:
        if b"s" in data and b"e" in data:
            data = data.translate(bytes.maketrans(b"se", b"SE"))
        elif b"A" in data and b"B" in data:
            data = data.translate(bytes.maketrans(b"AB", b"SE"))
    if b"S" not in data or b"E" not in data:
        return None

    # Comma-separated cells.
    if b"," in data:
        data = data.replace(b",", b"")
    # Space/tab-separated cells (only when '.' marks open cells;
    # otherwise spaces themselves are probably the open cells).
    if (b" " in data or b"\t" in data) and b"." in data:
        data = data.replace(b" ", b"").replace(b"\t", b"")

    # Alternate wall glyphs -> '#', alternate open glyph -> '.'.
    if any(glyph in data for glyph in (b"X", b"x", b"1", b"*", b"W")):
        table = bytes.maketrans(b"Xx1*W0", b"#####.")
        data = data.translate(table)

    # Check rows are uniform; repair ragged input if not.
    nl = data.find(b"\n")
    if nl >= 0:
        width = nl
        lines = data.count(b"\n") + (0 if data.endswith(b"\n") else 1)
        expected = lines * (width + 1) - (0 if data.endswith(b"\n") else 1)
        if len(data) != expected:
            rows = [row.rstrip(b"\r") for row in data.split(b"\n")]
            rows = [row for row in rows if row]
            if not rows:
                return None
            width = max(len(row) for row in rows)
            data = b"\n".join(row.ljust(width, b"#") for row in rows)
    return data


def _make_grid(data):
    """Flat padded bytearray grid plus stride/start/goal indices."""
    nl = data.find(b"\n")
    stride = nl + 1 if nl >= 0 else len(data) + 1
    if not data.endswith(b"\n"):
        data = data + b"\n"
    grid = bytearray(b"#" * stride)
    grid += data.translate(_SENTINEL_TABLE)
    grid += b"#" * stride
    start = data.find(b"S") + stride
    goal = data.find(b"E") + stride
    return grid, stride, start, goal


def _wall_fraction(data):
    """Fraction of wall cells, sampled on large inputs."""
    n = len(data)
    if n <= 65536:
        cells = n - data.count(b"\n")
        return data.count(WALL) / cells if cells else 1.0
    walls = 0
    cells = 0
    for pos in (0, n // 4, n // 2, (3 * n) // 4):
        chunk = data[pos:pos + 4096]
        walls += chunk.count(WALL)
        cells += len(chunk) - chunk.count(b"\n")
    return walls / cells if cells else 1.0


def _probe_from_goal(grid, stride, start, goal, limit):
    """Limited BFS from E.

    Returns the exact distance if S is reached, -1 if E's whole
    reachable pocket is exhausted, or None if the limit is hit
    (inconclusive).  Visited cells are marked PROBE_MARK, which the
    main searches treat as ordinary open cells.
    """
    grid[goal] = PROBE_MARK
    frontier = [goal]
    dist = 0
    expanded = 0
    while frontier:
        nxt = []
        append = nxt.append
        for p in frontier:
            expanded += 1
            if expanded > limit:
                return None
            n = p - 1
            v = grid[n]
            if v != WALL and v != PROBE_MARK:
                if n == start:
                    return dist + 1
                grid[n] = PROBE_MARK
                append(n)
            n = p + 1
            v = grid[n]
            if v != WALL and v != PROBE_MARK:
                if n == start:
                    return dist + 1
                grid[n] = PROBE_MARK
                append(n)
            n = p - stride
            v = grid[n]
            if v != WALL and v != PROBE_MARK:
                if n == start:
                    return dist + 1
                grid[n] = PROBE_MARK
                append(n)
            n = p + stride
            v = grid[n]
            if v != WALL and v != PROBE_MARK:
                if n == start:
                    return dist + 1
                grid[n] = PROBE_MARK
                append(n)
        frontier = nxt
        dist += 1
    return -1


def _bfs(grid, stride, start, goal):
    """Level-by-level BFS over a list grid (wall byte == WALL)."""
    grid[start] = WALL
    frontier = [start]
    dist = 0
    while frontier:
        nxt = []
        append = nxt.append
        for p in frontier:
            if p == goal:
                return dist
            n = p - 1
            if grid[n] != WALL:
                grid[n] = WALL
                append(n)
            n = p + 1
            if grid[n] != WALL:
                grid[n] = WALL
                append(n)
            n = p - stride
            if grid[n] != WALL:
                grid[n] = WALL
                append(n)
            n = p + stride
            if grid[n] != WALL:
                grid[n] = WALL
                append(n)
        frontier = nxt
        dist += 1
    return -1


def _astar(grid, stride, start, goal, cap):
    """Bucket-queue A* with Manhattan heuristic.

    Returns the exact distance, -1 if unreachable, or None if the
    expansion cap is exceeded (caller falls back to BFS).
    """
    goal_r, goal_c = divmod(goal, stride)
    start_r, start_c = divmod(start, stride)
    h0 = abs(start_r - goal_r) + abs(start_c - goal_c)

    dist = [-1] * len(grid)
    dist[start] = 0
    buckets = {h0: [start]}
    get_bucket = buckets.get
    f = h0
    remaining = 1
    expanded = 0

    while remaining:
        bucket = get_bucket(f)
        if not bucket:
            f += 1
            continue
        while bucket:
            p = bucket.pop()
            remaining -= 1
            if grid[p] == WALL:
                continue
            r, c = divmod(p, stride)
            h = abs(r - goal_r) + abs(c - goal_c)
            g = dist[p]
            if g + h != f:
                continue  # stale entry, superseded by a shorter path
            if p == goal:
                return g
            grid[p] = WALL
            expanded += 1
            if expanded > cap:
                return None
            g1 = g + 1

            n = p - 1
            if grid[n] != WALL and (dist[n] < 0 or g1 < dist[n]):
                dist[n] = g1
                nf = g1 + (h - 1 if c > goal_c else h + 1)
                b = get_bucket(nf)
                if b is None:
                    buckets[nf] = [n]
                else:
                    b.append(n)
                remaining += 1
            n = p + 1
            if grid[n] != WALL and (dist[n] < 0 or g1 < dist[n]):
                dist[n] = g1
                nf = g1 + (h - 1 if c < goal_c else h + 1)
                b = get_bucket(nf)
                if b is None:
                    buckets[nf] = [n]
                else:
                    b.append(n)
                remaining += 1
            n = p - stride
            if grid[n] != WALL and (dist[n] < 0 or g1 < dist[n]):
                dist[n] = g1
                nf = g1 + (h - 1 if r > goal_r else h + 1)
                b = get_bucket(nf)
                if b is None:
                    buckets[nf] = [n]
                else:
                    b.append(n)
                remaining += 1
            n = p + stride
            if grid[n] != WALL and (dist[n] < 0 or g1 < dist[n]):
                dist[n] = g1
                nf = g1 + (h - 1 if r < goal_r else h + 1)
                b = get_bucket(nf)
                if b is None:
                    buckets[nf] = [n]
                else:
                    b.append(n)
                remaining += 1
        del buckets[f]
        f += 1
    return -1


def solve(data):
    data = _normalize(data)
    if data is None:
        return -1
    grid, stride, start, goal = _make_grid(data)
    if start == goal:
        return 0

    wall_frac = _wall_fraction(data)
    dense = wall_frac >= 0.27

    # Cheap insurance against an enclosed goal pocket.  The limit is
    # larger when BFS is the main search anyway (probe cost is then
    # negligible next to the full search).
    probe = _probe_from_goal(
        grid, stride, start, goal, 8192 if dense else 512
    )
    if probe is not None:
        return probe

    if dense:
        return _bfs(list(grid), stride, start, goal)

    goal_r, goal_c = divmod(goal, stride)
    start_r, start_c = divmod(start, stride)
    manhattan = abs(start_r - goal_r) + abs(start_c - goal_c)
    cap = max(min(len(grid) // 8, 48 * manhattan), 8192)
    answer = _astar(grid, stride, start, goal, cap)
    if answer is not None:
        return answer
    # A* is struggling (barrier / no path): restart with plain BFS
    # on a fresh grid.
    grid, stride, start, goal = _make_grid(data)
    return _bfs(list(grid), stride, start, goal)


def main():
    data = sys.stdin.buffer.read()
    sys.stdout.write(str(solve(data)) + "\n")


if __name__ == "__main__":
    main()
