import json
from pathlib import Path
from analyze_fights import graph, moves, distance, defenses

empty = dict(dimension=9,walls=[])
g = graph(empty)
assert distance(g,(8,4),0) == 8
assert (2,4) in moves(g,(4,4),(3,4))
assert (3,4) not in moves(g,(4,4),(3,4))
g = graph(dict(empty,walls=[dict(row=3,col=4,orientation='H')]))
assert (3,3) in moves(g,(4,4),(3,4))
assert (3,5) in moves(g,(4,4),(3,4))
assert (2,4) not in moves(g,(4,4),(3,4))
checked = 0
for file in (Path(__file__).parent/'fights-all').glob('*.json'):
    data = json.loads(file.read_text(encoding='utf-8-sig'))
    steps = data['steps']
    if not any('pascalv5.2' in p['name'].lower() for p in steps[0]['players']):
        continue
    for before,after in zip(steps,steps[1:]):
        pid = str(before['active_player']['id'])
        pos = {k:tuple(v) for k,v in before['rep']['pawn_positions'].items()}
        oid = next(k for k in pos if k != pid)
        destination = tuple(after['rep']['pawn_positions'][pid])
        if pos[pid] != destination:
            assert destination in moves(graph(before['rep']),pos[pid],pos[oid]), (file.name,after['step'])
            checked += 1
print(f'Geometry checks passed; {checked} recorded pawn moves in v5.2 games matched the reconstructed movement rules.')
