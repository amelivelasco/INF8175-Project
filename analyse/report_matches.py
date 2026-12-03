import sys, importlib.util, time, json, random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from board_quoridor import BoardQuoridor
from game_state_quoridor import GameStateQuoridor

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.MyPlayer

mine=load(ROOT/'analyse/anciennes versions/pascalv5.2/agent_2220.py','v52')
result_path=ROOT/'analyse/rapport/local_matches.json'
results=json.loads(result_path.read_text()) if result_path.exists() else []
for label,path in [('random',ROOT/'random_player_quoridor.py'),('greedy',ROOT/'greedy_player_quoridor.py'),('pascalV4.1',ROOT/'analyse/anciennes versions/pascalV4.1/agent_1672.py'),('pascal',ROOT/'analyse/anciennes versions/pascal/agent_156.py')]:
    cls=load(path,label)
    for side in (0,1):
        if any(r['opponent']==label and r['side']==side for r in results): continue
        random.seed(8175)
        players=[(mine if i==side else cls)('W' if i==0 else 'B',goal_row=0 if i==0 else 8,name='v52' if i==side else label) for i in range(2)]
        ids=[p.id for p in players]; remaining={i:900.0 for i in ids}
        state=GameStateQuoridor({i:0 for i in ids},players[0],players,BoardQuoridor({ids[0]:(8,4),ids[1]:(0,4)},frozenset(),{i:10 for i in ids}),0)
        while not state.is_done() and state.step<160:
            p=state.active_player; start=time.monotonic()
            action=p.compute_action(state,remaining_time=remaining[p.id])
            remaining[p.id]-=time.monotonic()-start
            assert action in tuple(state.generate_possible_stateless_actions())
            state=state.apply_action(action)
            if remaining[p.id]<=0: break
        result=dict(opponent=label,side=side,steps=state.step,scores={p.name:state.scores[p.id] for p in players},remaining={p.name:remaining[p.id] for p in players},cap_reached=state.step>=160)
        results.append(result)
        (ROOT/'analyse/rapport/local_matches.json').write_text(json.dumps(results,indent=2))
        print(result,flush=True)
