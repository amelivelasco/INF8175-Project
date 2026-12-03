import json
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).parent
out = base/'rapport'
out.mkdir(exist_ok=True)
versions = defaultdict(Counter)
opponents = defaultdict(Counter)
loss_times, loss_walls = [], []
for f in (base/'fights-all').glob('*.json'):
    d=json.loads(f.read_text(encoding='utf-8-sig'))
    s=d['steps']; last=s[-1]
    for p in s[0]['players']:
        if 'pascal' not in p['name'].lower(): continue
        v=p['name'].split('#')[-1].lower(); pid=str(p['id'])
        other=next(q for q in s[0]['players'] if q['id']!=p['id'])
        won=last['scores'][pid]==1
        versions[v]['games']+=1; versions[v]['wins']+=won
        if v=='pascalv5.2':
            name=other['name'].split('#')[-1]
            opponents[name]['games']+=1; opponents[name]['wins']+=won
            if not won:
                loss_times.append(last['remaining_time'][pid])
                loss_walls.append(last['rep']['remaining_walls'][pid])
labels=['pascal','pascalv2','pascalv3','pascalv3.1','pascalv4','pascalv4.1','pascalv5','pascalv5.1','pascalv5.2']
fig,ax=plt.subplots(figsize=(8,3.1))
values=[100*versions[v]['wins']/versions[v]['games'] for v in labels]
ax.bar(range(len(labels)),values,color='#406882')
ax.set_xticks(range(len(labels)),labels,rotation=25,ha='right'); ax.set_ylim(0,65)
ax.set_ylabel('Victoires (%)'); ax.set_xlabel('Version soumise sur Abyss')
for i,v in enumerate(labels): ax.text(i,values[i]+1,f"n={versions[v]['games']}",ha='center',fontsize=8)
ax.set_title('Résultats historiques : adversaires non contrôlés')
fig.tight_layout(); fig.savefig(out/'figure_1_versions.png',dpi=180); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,2.8))
axs[0].hist(loss_times,bins=[0,300,600,750,850,900],color='#406882')
axs[0].set_xlabel('Temps restant à la défaite (s)'); axs[0].set_ylabel('Nombre de défaites')
axs[1].hist(loss_walls,bins=[x-.5 for x in range(12)],color='#406882')
axs[1].set_xlabel('Murs restants à la défaite'); axs[1].set_ylabel('Nombre de défaites')
fig.suptitle('Pascal v5.2 : ressources restantes dans les 61 défaites')
fig.tight_layout(); fig.savefig(out/'figure_2_ressources.png',dpi=180); plt.close(fig)
result=dict(versions=dict(versions),opponents=dict(opponents),loss_time_mean=sum(loss_times)/len(loss_times),loss_walls_mean=sum(loss_walls)/len(loss_walls))
(out/'report_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
