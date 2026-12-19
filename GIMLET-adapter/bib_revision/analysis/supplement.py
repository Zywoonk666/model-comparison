"""Place the paired estimates, timing, overlap and property analyses in the article."""
import shutil
import numpy as np
import pandas as pd
from .publish import PAPER,TABLES,number,signed,effect,table
from ..run import read_json
from ..tasks import ROOT,ASSAYS,REG
def main():
    rows=pd.read_csv(TABLES/'dataset_runs.csv')
    data=rows[rows.budget==np.where(rows.task.isin(REG),128,64)]
    pairs=pd.read_csv(TABLES/'contrasts.csv').set_index(['contrast','task'])
    directions=pd.read_csv(TABLES/'split_directions.csv')
    timing=pd.read_csv(TABLES/'fixed_batch_timing.csv').set_index('arm')
    cost=pd.read_csv(TABLES/'efficiency.csv').set_index('id')
    paths=read_json(ROOT/'results/pilot/paths.json')
    actual=data[data.id.notna()].merge(cost[['train_validation_seconds','peak_gpu_bytes']],left_on='id',right_index=True)
    budgets=pd.read_csv(ROOT/'manifests/counts.csv')
    check=budgets[(budgets.budget==np.where(budgets.task.isin(REG),128,64))].drop_duplicates(['task','split'])
    def rng(a):
        lo=int(a.min());hi=int(a.max());return str(lo) if lo==hi else f'{lo}--{hi}'
    inventory=[]
    for task,g in check.groupby('task',sort=False):
        label=task if task in ASSAYS else task.upper() if task!='freesolv' else 'FreeSolv'
        prev='--' if task in REG else f'{(g.pos_test/g.n_test).mean()*100:.1f}'
        inventory.append([label,rng(g.n_train),rng(g.n_valid),rng(g.n_test),prev])
    table('labelcounts','Effective molecular labels at the main budget.',['Task','Support','Validation','Test','Test positive (\\%)'],
          inventory,'Ranges cover the three scaffold partitions. Prevalence is the mean of the three split proportions. Each binary support has 64 examples per class.')
    pr=[]
    for task in ['hiv',*ASSAYS,'Tox21']:
        a=data[data.task==task]
        line=[task.upper() if task=='hiv' else task,f'{100*a.prevalence.mean():.1f}']
        for arm in 'BEH':
            s=a[a.arm==arm].average_precision;line.append(f'{s.mean():.3f} $\\pm$ {s.std():.3f}')
        pr.append(line)
    table('averagep','Average precision by assay and positive prevalence.', ['Task','Positive (\\%)','Adapter','GIFT','Random forest'],pr,
          'Values give mean and sample SD across 15 fits. Tox21 gives equal weight to each of its 12 assays. The unbalanced test partitions are shared by paired methods.')
    efficiency=[]
    for arm in 'ABCDEFGH':
        g=actual[actual.arm==arm]
        median=g.train_validation_seconds.median()
        if arm=='H': npc=['--']*4
        else:npc=[f'{paths[arm][k]/1e6:.2f}' for k in ['total','trainable','active_tensors_numel','nonzero_elements']]
        efficiency.append([arm,*npc,number(median),number(g.peak_gpu_bytes.max()/2**30) if arm!='H' else '--',
                           number(timing.loc[arm,'mean_ms'])])
    table('resources','Model size and computational cost at the main budget.',
          ['Arm','Total (M)','Trainable (M)','Active tensors (M)','Nonzero (M)','Fit (s)','Peak (GiB)','Forward (ms)'],efficiency,
          'First-backward measurements use the same audit batch. Active tensors count all elements in a tensor with any nonzero gradient; Nonzero counts individual elements. Fit is median training plus validation time for neural models and training time for the forest. Peak is maximum allocated CUDA memory across main-budget fits. Forward uses 16 preprocessed BBBP validation graphs, 10 warmups and 50 repetitions. Neural timings use one idle RTX 4090. H uses two CPU jobs.')
    regression=[]
    for task in ('freesolv','esol'):
        for arm in 'ABCDEFGH':
            g=data[(data.task==task)&(data.arm==arm)]
            regression.append([task.upper() if task=='esol' else 'FreeSolv',arm]+[number(g[m].mean()) for m in ['rmse','mae','r2','bias','residual_sd']]+[f'{100*g.failure_rate.mean():.1f}'])
    table('regdetails','Regression diagnostics under independent decoding.',
          ['Dataset','Arm','RMSE','MAE','$R^2$','Signed error','Residual SD','Failed (\\%)'],regression,
          'Means across 15 fits. The numeric fallback uses each support mean. H directly returns a scalar. A negative signed error denotes underprediction.')
    depth=pd.read_csv(TABLES/'selected_vs_fixed.csv')
    chosen=depth[(depth.fixed_t==5)&(depth.task=='Classification mean')].set_index('gem')
    contrast=pairs.loc[('E-B','Classification mean')]
    ef=pairs.loc[('E-F','Classification mean')]
    ci_text=('The interval includes zero, leaving both a benefit and a loss compatible with these partitions.'
             if contrast.lower95<=0<=contrast.upper95 else 'The interval is above zero on these partitions.' if contrast.lower95>0 else 'The interval is below zero on these partitions.')
    d=directions[(directions.task=='Classification mean')&(directions.contrast=='E-B')].sort_values('split')
    sem=pd.read_csv(TABLES/'instruction_runs.csv')
    def neutral(panel,budget):
        s=sem[(sem.arm=='E')&(sem.task==panel)&(sem.version=='neutral')&(sem['mode']=='fixed weights')&(sem.budget==budget)&(sem.seed==5)]
        assert s.split.nunique()==len(s)==3
        return signed(s.delta.mean())
    b,g=timing.loc['B','mean_ms'],timing.loc['E','mean_ms']
    paragraphs=[
      f'The primary change in four-dataset ROC-AUC was {effect(contrast)}. The split-specific differences in partition order were '+', '.join(signed(v) for v in d.delta)+'. '+ci_text+
      f' The GIFT and simple-adapter forward times were {g:.2f} and {b:.2f} ms on the same batch of 16 molecules. This cost accompanies an E versus F difference of {effect(ef)} when the nominal trainable size is held constant. The equal-size control still uses a different pattern of parameter sharing and has more elements in gradient-active tensors.',
      f'In the independent test comparison, selecting the depth on validation instead of fixing layer 5 changed mean classification ROC-AUC by {effect(chosen.loc[False])} for shared projections and {effect(chosen.loc[True])} for graph experts. These comparisons give the performance of a procedure requiring validation labels. For a task with a limited experimental budget, the relevant label cost includes those measurements as well as the support in Table~\\ref{{tab:labelcounts}}.',
      'At the same seed and in the same three partitions, replacing the GIFT instruction by a neutral question shifted mean Tox21 ROC-AUC by '+
      ', '.join(neutral('macro12',q) for q in (8,64,128))+' at 8, 64 and 128 examples per class, respectively. At the middle budget the corresponding nuclear-receptor and stress-panel differences were '+neutral('nuclear7',64)+' and '+neutral('stress5',64)+'. These exploratory, one-seed estimates describe label-budget and assay variation within the fitted panel. They do not identify a transferable instruction policy for an unseen endpoint.']
    states=pd.read_csv(TABLES/'representation_layers.csv')
    invariant=states[(states.arm=='B')|(states.layer<5)].max_abs.max()
    opened=states[states.arm=='E'].groupby('layer').mean_distance.mean()
    path=pd.read_csv(TABLES/'path_interventions.csv')
    closed=path[(path.arm=='E')&(path.condition=='close5')]
    paragraphs.append(f'Under the matched-width instruction swap, the maximum absolute change in any graph-state element was {invariant:g} for the closed encoder and for the expert before layer 5. In the expert, mean graph-node cosine distances were {opened.loc[5]:.5f} at layer 5 and {opened.loc[6]:.5f} at layer 6. Closing the trained layer-5 reading path changed the mean absolute Yes-minus-No logit margin by {closed.mean_abs_margin_change.mean():.3f} on the development validation molecules. These measurements locate an active path but do not establish that the change improves held-out performance.')
    arm_effect=pd.read_csv(TABLES/'instruction_arm_interactions.csv')
    neutral_arm=arm_effect[(arm_effect['mode']=='fixed weights')&(arm_effect.task=='macro12')&
                          (arm_effect.budget==64)&(arm_effect.version=='neutral')].iloc[0]
    paragraphs.append('At the main budget, a neutral prompt reduced Tox21 ROC-AUC in the simple adapter as well as in GIFT. The paired difference between their neutral-minus-correct changes (GIFT minus adapter) was '+effect(neutral_arm)+'. This contrast directly compares instruction sensitivity across the architectures.')
    q=pd.read_csv(TABLES/'budget_contrasts.csv')
    q=q[(q.task=='Classification mean')&(q.contrast=='E-B')].set_index('support_labels')
    paragraphs.append('At 16 and 256 support labels per endpoint, the paired changes in four-dataset ROC-AUC from B to E were '+
                      effect(q.loc[16])+' and '+effect(q.loc[256])+', respectively. Per-property comparisons use the same nested supports at each budget. At 32 ESOL labels, the generated baseline and GIFT predictions for molecule 86 on partition 202, seed 5, were 509.58 and 511.57 against a measured $-6.876$. This single paired run had RMSEs of 48.85 and 49.04 log units, accounting for the nonmonotonic mean curves. The 256-label support gives two optimizer updates per epoch. Supports with 128 labels or fewer give one update per epoch.')
    interaction=pairs.loc[('interaction','Classification mean')]
    closed=pairs.loc[('D-B','Classification mean')];opened=pairs.loc[('E-D','Classification mean')]
    paragraphs.append('With graph queries closed, introducing the expert changed mean classification ROC-AUC by '+
                      effect(closed)+'. Opening the final two layers in the expert model changed it by '+effect(opened)+
                      '. The factorial interaction was '+effect(interaction)+'. '+
                      ('The uncertainty interval includes zero, limiting evidence for a joint gain beyond the additive effects.' if interaction.lower95<=0<=interaction.upper95
                       else 'The interaction favoured combining the two changes on this mean score.' if interaction.lower95>0
                       else 'The combined change was smaller than the sum of the two individual changes on this mean score.'))
    if (ROOT/'manifests/upstream.json').exists():
        u=read_json(ROOT/'manifests/upstream.json')
        ov=u['overlap']
        paragraphs.append(f'The public GIMLET ChEMBL pretraining split comprised {u["rows"]:,} instruction records. Exact canonical structures overlapped with {ov["freesolv"]["molecule"]} of {ov["freesolv"]["n"]} FreeSolv molecules and {ov["tox21"]["molecule"]} of {ov["tox21"]["n"]} Tox21 molecules. The supplementary data give molecule and scaffold matches for all six datasets and rescore held-out predictions after excluding matches. The checkpoint repository does not provide the training manifest needed to confirm the exact examples used for this binary.')
        sensitivity=pd.read_csv(TABLES/'upstream_sensitivity_paired.csv')
        summary=sensitivity[sensitivity.task=='Classification mean'].set_index('exclude')
        for kind,label in [('pretrain_molecule','matched canonical molecules'),('pretrain_scaffold','molecules with a matched scaffold')]:
            s=summary.loc[kind]
            if s.valid_pairs==15:
                paragraphs.append(f'After excluding {label}, the paired E versus B difference in mean four-dataset ROC-AUC was {effect(s)}.')
            else:
                paragraphs.append(f'After excluding {label}, {int(s.valid_pairs)} of the 15 paired four-dataset classification means remained estimable. A macro score required both classes in every component assay.')
    grid=pd.read_csv(TABLES/'layer_effects.csv').set_index(['task','gem','t'])
    paragraphs.append('For the prespecified full-opening versus closed comparison, Tox21 macro ROC-AUC changed by '+effect(grid.loc[('Tox21',0,1)])+' under shared projections and '+effect(grid.loc[('Tox21',1,1)])+' under graph experts. FreeSolv negative RMSE changed by '+effect(grid.loc[('freesolv',0,1)])+' and '+effect(grid.loc[('freesolv',1,1)])+' kcal/mol, respectively. These results give a reason to evaluate a closed schedule on both endpoints.')
    replicated=pd.read_csv(TABLES/'replicated_layer_choices.csv')
    winners=replicated[replicated.replicated_unique_winner]
    if len(winners)==1:
        w=winners.iloc[0]
        projection='graph experts' if w.gem else 'shared projections'
        paragraphs.append(f'{w.task} with {projection} was the only task and expert combination to select the same unique validation winner (layer {int(w.depth)}) in all three scaffold splits. The prespecified condition for a multi-task adaptive-gating extension was unmet.')
    fdb=pairs.loc[('D-B','freesolv')]
    fed=pairs.loc[('E-D','freesolv')]
    paragraphs.append('FreeSolv separated two prespecified effects. With the graph-to-text reading path closed, adding the graph expert improved negative RMSE by '+effect(fdb)+' kcal/mol. Opening the final two layers in the presence of that expert changed the same score by '+effect(fed)+' kcal/mol. Both directions recurred in all three partitions. The factorial interaction was '+effect(pairs.loc[('interaction','freesolv')])+' kcal/mol, with an interval spanning zero. These secondary comparisons apply to the tested FreeSolv scaffold groups.')
    sensitivity=pd.read_csv(TABLES/'seed_sensitivity.csv')
    reduced=sensitivity[(sensitivity.task=='esol') & (sensitivity.contrast=='E-B') & (sensitivity.omitted==9)].iloc[0]
    errors=pd.read_csv(TABLES/'error_examples.csv')
    example=errors[(errors.task=='esol') & (errors.arm=='B') & (errors.split==303) & (errors.seed==9)].iloc[0]
    paragraphs.append(f"ESOL illustrates how a numeric decoder can yield a large, parseable error. On split 303 with support seed 9, the simple adapter assigned molecule {int(example.molecule_id)} a log solubility of {example.prediction:g} against a measured {example.truth:g}. The full analysis includes this prediction. Omitting support seed 9 across all three partitions reduced the mean RMSE advantage of GIFT to {reduced.delta:.3f} log units.")
    if (TABLES/'scalar_head_contrasts.csv').exists():
        scalar=pd.read_csv(TABLES/'scalar_head_contrasts.csv').set_index(['task','arm'])
        paragraphs.append('The prespecified decoding sensitivity analysis fitted a standardized scalar target at decoder position zero. At fixed GIFT encoder configuration, scalar minus generative RMSE was '+
                          effect(scalar.loc[('freesolv','E')])+' kcal/mol for FreeSolv and '+effect(scalar.loc[('esol','E')])+
                          ' log solubility units for ESOL. This comparison changes the output and the training objective together.')
    if (TABLES/'external_lipo_contrasts.csv').exists():
        ext=pd.read_csv(TABLES/'external_lipo_contrasts.csv')
        primary=ext[(ext.contrast=='E-B')&(ext.exclusion=='all')].iloc[0]
        paragraphs.append('The regression follow-up used the experimental octanol/water logD at pH 7.4 on the MoleculeNet Lipophilicity collection. With 128 support molecules and the same scaffold-partition and validation procedure, the raw E minus B RMSE change was '+effect(primary)+'. The supplementary data report the matched forest and exclusions for previously seen molecules or scaffolds. The public pretraining corpus includes related calculated distribution-coefficient targets.')
    (PAPER/'sections/interpretation.tex').write_text('\n\n'.join(paragraphs)+'\n')
    su=r'''
\par\smallskip
\begingroup\raggedbottom
\setcounter{figure}{0}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theHfigure}{S\arabic{figure}}
\renewenvironment{table*}[1][]{\par\smallskip\noindent\begin{minipage}{\linewidth}\captionsetup{type=table}}{\end{minipage}\par\smallskip}
\renewenvironment{figure*}[1][]{\par\smallskip\noindent\begin{minipage}{\linewidth}\captionsetup{type=figure}}{\end{minipage}\par\smallskip}
\subsection*{Revised scaffold-held-out comparisons}
\input{sections/labelcounts}
\input{sections/averagep}
\input{sections/regdetails}
\input{sections/resources}
\clearpage
\begin{figure*}[t]\centering
\includegraphics[width=.91\textwidth]{figures/property_errors.pdf}
\caption{Held-out signed errors across prespecified molecular-property groups. Each dot averages per-run group means and segments give hierarchical 95\% intervals. The accompanying data report the number of molecules contributed by each group and fit.}\end{figure*}
\begin{figure*}[t]\centering
\includegraphics[width=.60\textwidth]{figures/representation.pdf}
\caption{Changes in graph-node representations when the correct assay question is replaced by the fixed permutation. Points average molecular cosine distances within each assay and then give the assays equal weight on the development validation partition at seed 5.}\end{figure*}

\endgroup
'''
    (PAPER/'sections/formal-supplement.tex').write_text(su)
    for dest,inc in [('discussion','interpretation'),('supplement','formal-supplement')]:
        path=PAPER/'sections'/f'{dest}.tex';s=path.read_text()
        ref=r'\input{sections/'+inc+'}'
        if ref not in s:path.write_text(s+'\n'+ref+'\n')
    for p in TABLES.glob('*.csv'):
        if p.name in {'upstream_sensitivity.csv','scalar_head_contrasts.csv','scalar_head.csv','selected_vs_fixed.csv',
                      'validation_selected_layers.csv','representation_layers.csv','upstream_sensitivity_paired.csv',
                      'fixed_batch_timing.csv','efficiency.csv','failed_decodes.csv','instruction_runs.csv',
                      'external_lipo_runs.csv','external_lipo_contrasts.csv','replicated_layer_choices.csv'}:
            shutil.copy2(p,PAPER/'data'/p.name)
    for name in ('error_examples.csv','tox_panel_summary.csv','instruction_budget_changes.csv','instruction_arm_interactions.csv','budget_contrasts.csv'):
        shutil.copy2(TABLES/name,PAPER/'data'/name)
if __name__=='__main__':main()
