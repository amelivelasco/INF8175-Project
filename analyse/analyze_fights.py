import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

def graph(rep):
    n = rep['dimension']
    blocked = set()
    for w in rep['walls']:
        r, c = w['row'], w['col']
        pairs = [((r-1, c+i), (r, c+i)) for i in (0, 1)] if w['orientation'] == 'H' else [((r+i, c-1), (r+i, c)) for i in (0, 1)]
        blocked.update(frozenset(p) for p in pairs)
    return { (r,c): [(r+dr,c+dc) for dr,dc in DIRECTIONS if 0 <= r+dr < n and 0 <= c+dc < n and frozenset(((r,c),(r+dr,c+dc))) not in blocked] for r in range(n) for c in range(n)}

def moves(g, pos, other):
    out = []
    for nxt in g[pos]:
        if nxt != other:
            out.append(nxt)
        else:
            jump = (2*nxt[0]-pos[0], 2*nxt[1]-pos[1])
            if jump in g[nxt]:
                out.append(jump)
            else:
                out.extend(p for p in g[nxt] if (p[0]-nxt[0])*(nxt[0]-pos[0]) + (p[1]-nxt[1])*(nxt[1]-pos[1]) == 0)
    return out

def distance(g, start, goal):
    q = deque([(start,0)])
    seen = {start}
    while q:
        p,d = q.popleft()
        if p[0] == goal:
            return d
        for nxt in g[p]:
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt,d+1))
    return None

def defenses(state, pid, oid, goals):
    rep = state['rep']
    pos = {k:tuple(v) for k,v in rep['pawn_positions'].items()}
    g = graph(rep)
    safe = [{'type':'move','destination':p} for p in moves(g,pos[pid],pos[oid]) if not any(q[0] == goals[oid] for q in moves(g,pos[oid],p))]
    if rep['remaining_walls'][pid] <= 0:
        return safe
    walls = {(w['row'],w['col'],w['orientation']) for w in rep['walls']}
    n = rep['dimension']
    for r in range(n):
        for c in range(n):
            for o in ('H','V'):
                if (o == 'H' and c == n-1) or (o == 'V' and r == n-1):
                    continue
                overlaps = {(r,c,o),(r,c-1,o),(r,c+1,o)} if o == 'H' else {(r,c,o),(r-1,c,o),(r+1,c,o)}
                crossing = (r-1,c+1,'V') if o == 'H' else (r+1,c-1,'H')
                if overlaps & walls or crossing in walls:
                    continue
                w = dict(row=r,col=c,orientation=o)
                ng = graph(dict(rep, walls=rep['walls']+[w]))
                if any(p[0] == goals[oid] for p in moves(ng,pos[oid],pos[pid])):
                    continue
                if all(distance(ng,pos[k],goals[k]) is not None for k in (pid,oid)):
                    safe.append(w)
    return safe

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', nargs='?', default=str(Path(__file__).parent/'fights-all'))
    parser.add_argument('--output', default=str(Path(__file__).parent/'fight_analysis.json'))
    args = parser.parse_args()
    groups = defaultdict(Counter)
    evidence = []
    errors = []
    seen = set()
    for path in sorted(Path(args.directory).glob('*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            steps = data['steps']
            signature = json.dumps(steps, sort_keys=True)
            if signature in seen:
                continue
            seen.add(signature)
            players = steps[0]['players']
            goals = {str(p['id']):p['goal_row'] for p in players}
            for player in players:
                if 'pascal' not in player['name'].lower():
                    continue
                version = player['name'].split('#')[-1]
                pid = str(player['id'])
                oid = next(k for k in goals if k != pid)
                stats = groups[version]
                stats['games'] += 1
                final = steps[-1]
                won = final['scores'][pid] == 1
                lost = final['scores'][oid] == 1
                stats['wins'] += won
                stats['losses'] += lost
                stats['other_results'] += not (won or lost)
                stats['loss_walls_left'] += final['rep']['remaining_walls'][pid] if lost else 0
                stats['loss_time_left'] += final.get('remaining_time',{}).get(pid,0) if lost else 0
                positions = Counter()
                for before, after in zip(steps,steps[1:]):
                    if str(before['active_player']['id']) != pid:
                        continue
                    stats['turns'] += 1
                    g, ng = graph(before['rep']), graph(after['rep'])
                    pos = {k:tuple(v) for k,v in before['rep']['pawn_positions'].items()}
                    newpos = {k:tuple(v) for k,v in after['rep']['pawn_positions'].items()}
                    legal = moves(g,pos[pid],pos[oid])
                    elapsed = before.get('remaining_time',{}).get(pid,0)-after.get('remaining_time',{}).get(pid,0)
                    stats['seconds'] += elapsed
                    stats['turns_2.9_to_3.2_seconds'] += 2.9 <= elapsed <= 3.2
                    stats['turns_7.9_to_8.3_seconds'] += 7.9 <= elapsed <= 8.3
                    flags = []
                    if any(p[0] == goals[pid] for p in legal) and after['scores'][pid] != 1:
                        flags.append('missed_immediate_win')
                    if after['scores'][pid] != 1 and any(p[0] == goals[oid] for p in moves(ng,newpos[oid],newpos[pid])):
                        safe = defenses(before,pid,oid,goals)
                        if safe:
                            flags.append('allowed_avoidable_immediate_win')
                    else:
                        safe = []
                    own_before = distance(g,pos[pid],goals[pid])
                    own_after = distance(ng,newpos[pid],goals[pid])
                    opp_before = distance(g,pos[oid],goals[oid])
                    opp_after = distance(ng,newpos[oid],goals[oid])
                    wall = len(after['rep']['walls']) > len(before['rep']['walls'])
                    stats['walls_played'] += wall
                    if wall and opp_after <= opp_before:
                        flags.append('wall_no_static_path_delay')
                    if wall and own_after > own_before:
                        flags.append('wall_increases_own_path')
                    if not wall and own_after > own_before:
                        flags.append('pawn_increases_static_path')
                    key = (newpos[pid],newpos[oid],tuple(sorted((w['row'],w['col'],w['orientation']) for w in after['rep']['walls'])))
                    positions[key] += 1
                    if positions[key] > 1:
                        flags.append('repeated_board')
                    for flag in flags:
                        stats[flag] += 1
                    if flags:
                        evidence.append(dict(fight=path.name,version=version,turn=after['step'],flags=flags,seconds=round(elapsed,3),own_distance=[own_before,own_after],opponent_distance=[opp_before,opp_after],walls_left=after['rep']['remaining_walls'][pid],safe_alternatives=safe[:8],won=won))
        except Exception as exc:
            errors.append(dict(file=path.name,error=str(exc)))
    result = dict(versions=dict(groups),events=evidence,errors=errors,unique_recordings=len(seen),notes='Path changes ignore pawns and are screening signals, not proof of blunders. Immediate wins and defenses use jumps and diagonal moves. Defense proves survival for one reply, not eventual victory. Deployed code cannot be identified from version labels alone.')
    Path(args.output).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(versions=dict(groups),errors=errors,unique_recordings=len(seen)),indent=2,ensure_ascii=True))

if __name__ == '__main__':
    main()
