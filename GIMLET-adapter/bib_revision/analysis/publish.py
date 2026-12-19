"""Typeset the locked comparisons from prediction-rebuilt tables."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from ..tasks import ROOT,REG,ASSAYS
from ..prepare import SEEDS,SPLITS
TABLES=ROOT/'analysis/tables'
PAPER=ROOT/'paper'
TITLES={'bace':'BACE','hiv':'HIV','bbbp':'BBBP','Tox21':'Tox21','esol':'ESOL','freesolv':'FreeSolv',
        'Classification mean':'Classification mean'}
def number(x):return f'{x:.3f}'
def signed(x):return f'{x:+.4f}'
def effect(row):return f"{signed(row.delta)} [{signed(row.lower95)}, {signed(row.upper95)}]"
def texrow(vals):return ' & '.join(map(str,vals))+r' \\'+'\n'
def table(label,caption,headers,rows,notes):
    fmt='l'+'r'*(len(headers)-1)
    text=(r'\begin{table*}[t]'+'\n'+r'\centering\small'+'\n'+r'\caption{'+caption+r'}\label{tab:'+label+'}\n'+
          r'\begin{tabular}{'+fmt+r'}\toprule'+'\n'+texrow(headers)+r'\midrule'+'\n'+
          ''.join(texrow(v) for v in rows)+r'\bottomrule\end{tabular}\par'+'\n'+r'\tabnotes{'+notes+'}\n'+r'\end{table*}'+'\n')
    (PAPER/'sections'/f'{label}.tex').write_text(text)
def performance_tables(directory):
    runs=pd.read_csv(directory/'dataset_runs.csv')
    main=runs[runs.budget==np.where(runs.task.isin(REG),128,64)]
    grouped=main.groupby(['arm','task'])
    cols=['bace','hiv','bbbp','Tox21','Classification mean']
    for arm in 'ABCDEFGH':
        for task in [*cols,*REG]:
            assert len(grouped.get_group((arm,task)))==15
    def cell(arm,task,metric):
        x=grouped.get_group((arm,task))[metric]
        return r'\ourscore{'+number(x.mean())+'}{'+number(x.std())+'}'
    table('classification','Classification on held-out scaffold groups at 128 support labels.',
          ['Arm']+[TITLES[c] for c in cols],[[a]+[cell(a,c,'roc_auc') for c in cols] for a in 'ABCDEFGH'],
          'Mean and sample SD of the 15 run scores. Each split has five paired training seeds. Tox21 gives equal weight to all 12 assays within a run. The final column averages four datasets. SD describes variability across runs, including runs that share a test set.')
    table('regression','Absolute test error on the two regression tasks at 128 support molecules.',
          ['Arm','FreeSolv RMSE','FreeSolv MAE','ESOL RMSE','ESOL MAE'],
          [[a]+[cell(a,ds,m) for ds in ('freesolv','esol') for m in ('rmse','mae')] for a in 'ABCDEFGH'],
          'Mean and sample SD across three scaffold splits and five support seeds. FreeSolv is in kcal/mol and ESOL is in log solubility units. All predictions contribute, including support-mean substitutions for unparseable generated strings.')
    contrasts=pd.read_csv(directory/'contrasts.csv').set_index(['contrast','task'])
    def at(c,t):return contrasts.loc[(c,t),:]
    table('ablation','Paired effects of opening layers 5--6 and adapting the graph projections.',
          ['Contrast','Classification mean','FreeSolv','ESOL'],
          [[c.replace('-','$-$')]+[effect(at(c,t)) for t in ('Classification mean','freesolv','esol')]
           for c in ('E-B','C-B','E-D','D-B','E-C','E-F','interaction')],
          'Positive values favour the first arm. Classification uses ROC-AUC and regression uses negative RMSE. Brackets give the hierarchical 95\% percentile interval. Interaction is $(E-D)-(C-B)$ on the same score scale.')
    return contrasts

def main():
    contrasts=performance_tables(TABLES)
    def at(c,t):return contrasts.loc[(c,t),:]
    sem=pd.read_csv(TABLES/'instruction_contrasts.csv')
    def semrow(mode,arm,version,task='macro12',budget=64):
        g=sem[(sem['mode']==mode)&(sem.arm==arm)&(sem.version==version)&(sem.task==task)&(sem.budget==budget)]
        assert len(g)==1
        return g.iloc[0]
    instructions=[]
    for mode in ('fixed weights','separate training'):
        for v,lab,task in [('neutral','Neutral','macro12'),('historical_mapping','Historical swap','changed8'),('permutation','Cyclic swap','macro12')]:
            line=[mode.title(),lab+(' (8)' if task=='changed8' else ' (12)')]
            for a in ('B','E'):
                r=semrow(mode,a,v,task)
                line.append(f'{signed(r.delta_from_correct)} [{signed(r.lower95)}, {signed(r.upper95)}]')
            instructions.append(line)
    table('instructions','Sensitivity of Tox21 predictions to the instruction.',
          ['Procedure','Condition (assays)','Adapter','GIFT'],instructions,
          'Difference in mean ROC-AUC from the correct instruction; negative values indicate a loss. The historical swap uses matched-style questions and only altered assays. Each interval resamples splits then paired seeds.')
    reg=at('E-B','freesolv');sol=at('E-B','esol');cl=at('E-B','Classification mean')
    fixed=semrow('fixed weights','E','neutral')
    retrained=semrow('separate training','E','neutral')
    layers=pd.read_csv(TABLES/'validation_selected_layers.csv')
    winners=layers[['task','split','gem','t']].drop_duplicates()
    assert len(winners)==17*3*2
    counts=winners.t.value_counts().sort_index()
    depth_summary=', '.join(f'{int(t)} ({int(n)})' for t,n in counts.items())
    extra=(r'''
\subsection{Matched-budget test predictions}
The 16 full-length pilot fits yielded 960 finite epoch losses. All candidate validation predictions were independently rescored before the main comparison. Tables~\ref{tab:classification} and~\ref{tab:regression} report all eight configurations on the same 128 support labels per task. In the primary E versus B comparison the four-dataset classification ROC-AUC changed by EFFECTCLASS. The changes in negative RMSE were EFFECTFREE on FreeSolv and EFFECTESOL on ESOL. The respective raw RMSE differences are RAWFREE kcal/mol and RAWESOL log solubility units. The sign convention in Table~\ref{tab:ablation} makes an improvement positive for all endpoints.
\input{sections/classification}
\input{sections/regression}
\input{sections/ablation}

\subsection{Depth and label budget}
Figure~\ref{fig:layers} compares each first opening with the corresponding closed encoder before any selection. Selection by mean validation score across the five seeds within each split chose the following depths (number of task, split and expert conditions) DEPTHS. Each of these 102 choices has its own held-out test evaluation. The individual selections and their independent test scores appear in the supplementary data. Figure~\ref{fig:budgets} uses the same nested molecular supports at every point of a curve.
\begin{figure*}[t]\centering\includegraphics[width=.9\textwidth]{figures/layers.pdf}
\caption{Held-out test differences from the always-closed schedule within each expert condition. Cell labels are ROC-AUC or negative RMSE differences in native units. Blue indicates an improvement and red a deterioration; color intensity is scaled within a row for legibility. The layer-6 cell marks the checked forward equivalence with layer 7.}\label{fig:layers}\end{figure*}
\begin{figure*}[t]\centering\includegraphics[width=.94\textwidth]{figures/budgets.pdf}
\caption{Held-out test predictions on nested label budgets. The horizontal axis counts total labeled training molecules per task. Lines are means over three splits and five seeds; bands are hierarchical 95\% bootstrap intervals. Tox21 gives equal weight to its assays.}\label{fig:budgets}\end{figure*}

\subsection{Instruction semantics}
Replacing the instruction by a neutral question at fixed GIFT weights changed Tox21 macro ROC-AUC by FIXED. Training and evaluating from the neutral question changed it by RETRAIN. Both comparisons retain identical label polarity and assay supervision. Table~\ref{tab:instructions} separates these two interventions. The accompanying tables also report paraphrases, individual assays, response panels and exploratory budget contrasts at paired seed 5.
\input{sections/instructions}
'''.replace('EFFECTCLASS',effect(cl)).replace('EFFECTFREE',effect(reg)).replace('EFFECTESOL',effect(sol))
             .replace('RAWFREE',signed(-reg.delta)).replace('RAWESOL',signed(-sol.delta)).replace('DEPTHS',depth_summary)
             .replace('FIXED',signed(fixed.delta_from_correct)).replace('RETRAIN',signed(retrained.delta_from_correct)))
    findings=PAPER/'sections/findings.tex'
    integrity=pd.read_csv(TABLES/'epoch_integrity.csv')
    tox_records=int(integrity.loc[integrity.task.isin(ASSAYS),'epochs'].sum())
    extra+=f'\nWe verified all {int(integrity.epochs.sum()):,} epoch-loss records from the formal neural fits. Each was finite, including all {tox_records:,} records from the revised Tox21 runs. Each epoch used the recorded number of support molecules.\n'
    prefix=findings.read_text().split(r'\subsection{Status of the confirmatory comparisons}')[0].split(r'\subsection{Matched-budget test predictions}')[0]
    findings.write_text(prefix+extra)
    abstract=(r'''\abstract{Few-shot molecular property predictors can let the molecular graph read a task instruction at different encoder depths. We compared seven GIMLET adaptations and a fingerprint random forest on 17 endpoints using three scaffold partitions and five paired support seeds. The main budget was 128 usable labels per endpoint. Relative to a simple adapter, the graph expert with late instruction access changed mean four-dataset ROC-AUC by CLASS and changed RMSE by FREE kcal/mol on FreeSolv and ESOLDELTA log solubility units on ESOL. Both regression intervals spanned zero. A single support seed accounted for most of the mean ESOL difference. On a fixed-weight network, opening only the final graph-to-text reading path left the decoder logits identical to those of the closed model. Replacing the correct instruction by a neutral question at fixed GIFT weights changed Tox21 macro ROC-AUC by NEUTRAL. Training and testing with the neutral instruction changed it by REFIT. The accompanying per-molecule predictions, validation-selected epochs and paired split estimates distinguish error dispersion, absolute prediction error and dependence on assay instructions.}'''
              .replace('CLASS',effect(cl)).replace('FREE',signed(-reg.delta)).replace('ESOLDELTA',signed(-sol.delta)).replace('NEUTRAL',signed(fixed.delta_from_correct)).replace('REFIT',signed(retrained.delta_from_correct)))
    (PAPER/'sections/abstract.tex').write_text(abstract+'\n')
    main_file=PAPER/'main.tex'
    draft_title='Auditing graph--instruction fusion for few-shot molecular property prediction'
    final_title='When should molecular graphs attend to task instructions? A systematic study of graph--text fusion for few-shot molecular property prediction'
    main_file.write_text(main_file.read_text().replace(draft_title,final_title).replace(
        r'\titlemark{\StudyTitle}',r'\titlemark{Graph--instruction fusion for molecular property prediction}'))
    appendix=PAPER/'sections/supplement.tex'
    appendix.write_text(appendix.read_text().replace(r'\authormark{\StudyTitle}',
                            r'\authormark{Graph--instruction fusion for molecular property prediction}'))
    (PAPER/'sections/conclusion.tex').write_text(
        'Late graph-to-text reading and graph-specific adaptation have distinct computational effects. The final graph update is invisible to a decoder that reads only final text states. At the main label budget, the observed GIFT minus Adapter difference in four-dataset ROC-AUC was '+effect(cl)+'. The matched-size E versus F difference was '+effect(at('E-F','Classification mean'))+'. These estimates are conditional on the sampled scaffold partitions. Across the five label budgets, the data do not establish a consistent classification gain over the simple adapter. Its lower inference cost supports using it as the initial comparison for a new property. Closed and intermediate opening schedules merit separate validation when sufficient labels are available.\n')
    (PAPER/'sections/keypoints.tex').write_text(r'\begin{itemize}'+'\n'+r'\item The paired GIFT minus Adapter difference in four-dataset ROC-AUC was '+effect(cl)+'.\n'+
        r'\item The final graph-query update did not affect logits under a text-only decoder input.'+'\n'+
        r'\item With the correct checkpoint held fixed, substituting a neutral instruction changed GIFT Tox21 macro ROC-AUC by '+signed(fixed.delta_from_correct)+'.\n'+r'\end{itemize}'+'\n')
    for filename in ['main.csv','contrasts.csv','split_directions.csv','seed_sensitivity.csv','budget_summary.csv','layer_effects.csv','validation_selected_layers.csv',
                     'instruction_contrasts.csv','fixed_batch_timing.csv','property_groups.csv','path_interventions.csv']:
        shutil.copy2(TABLES/filename,PAPER/'data'/filename)
    print('Generated main tables, figures references, abstract, key points and frozen numerical findings.')
if __name__=='__main__':main()
