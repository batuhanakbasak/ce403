"""Plot kernel duration by launch from a single-stream Nsight Systems trace."""
import sqlite3, sys, csv
import matplotlib.pyplot as plt
with sqlite3.connect(sys.argv[1]) as db:
    rows = db.execute('SELECT value,start,end,gridX FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id ORDER BY start').fetchall()
start=rows[0][1]
span=rows[-1][2]-start
busy=sum(b-a for _,a,b,_ in rows)
print(len(rows),span,busy,100*(1-busy/span))
name = 'fast' if len(sys.argv)>2 and sys.argv[2]=='fast' else 'trace'
with open('logs/'+name+'.csv','w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['kernel','start_ns','end_ns','blocks'])
    w.writerows((name,a-start,b-start,g) for name,a,b,g in rows)
fig,ax=plt.subplots(figsize=(7,2.3),layout='constrained')
ax.bar(range(1,len(rows)+1),[(b-a)/1000 for _,a,b,_ in rows],color='#176782')
ax.set(xlabel='Launch number',ylabel='Duration (microseconds)',title='Nsight Systems | Optimized CUDA kernel and final reduction')
fig.savefig('report/figures/'+('profile' if name=='trace' else 'fast')+'.pdf')
