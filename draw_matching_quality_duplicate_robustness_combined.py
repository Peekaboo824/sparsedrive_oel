#!/usr/bin/env python
"""Combine measured matching quality, duplicate rate and robustness in two panels.

Run with the project's sparseDrive environment. Adds new PNG/PDF and provenance;
never invokes the source generators' main functions or replaces either original.
The left panel groups precision, coverage, and duplicate rate on a percent axis;
the right panel retains the original precision-versus-separation measurements.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'reviewer_case_study/matching_analysis/figures'
STEM='matching_quality_duplicate_robustness_combined'

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_source(filename,name):
    spec=importlib.util.spec_from_file_location(name,str(ROOT/filename))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def build_figure(quality,failure):
    quality.validate_embedded_data()
    font=quality.configure_style()
    fig,axes=plt.subplots(1,2,figsize=quality.CANVAS_SIZE,facecolor='white')
    a,b=axes;plotted=[]
    for ax in axes:
        ax.tick_params(axis='both',direction='out',length=3.4,width=quality.TICK_WIDTH,
                       colors='black',labelsize=quality.TICK_SIZE)
        ax.grid(axis='y',linestyle=':',linewidth=quality.GRID_WIDTH,color='#C6C6C6',zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_linewidth(quality.FRAME_WIDTH)
    x=np.arange(3);width=.36;group_separation=width
    for k,(method,color) in enumerate(zip(quality.METHODS,quality.COLORS)):
        duplicate=failure.metric_row('duplicate_match_rate',method)
        values=np.r_[quality.quality_values(method),duplicate['rate_pct']]
        intervals=[quality.DATA[method]['precision_ci'],quality.DATA[method]['coverage_ci'],
                   (duplicate['ci_low_pct'],duplicate['ci_high_pct'])]
        positions=x+(k-.5)*group_separation
        a.bar(positions,values,width=width,color=color,edgecolor='black',
              linewidth=quality.FRAME_WIDTH,zorder=3)
        for key,px,value,(low,high) in zip(['matching_precision','overall_coverage','duplicate_match_rate'],positions,values,intervals):
            if high>low:
                a.errorbar(px,value,yerr=[[value-low],[high-value]],fmt='none',ecolor='black',
                           elinewidth=quality.ERROR_WIDTH,capsize=5,capthick=quality.TICK_WIDTH,zorder=4)
            else:
                a.plot([px-width/2,px+width/2],[value,value],color='black',
                       linewidth=quality.FRAME_WIDTH,zorder=4)
            a.text(px+(-.05 if k==0 else .05),high+2.4,f'{value:.2f}',ha='center',va='bottom',fontsize=quality.TICK_SIZE,color='black')
            plotted.append(dict(panel='a',metric=key,method=method,value_pct=float(value),
                                ci_low_pct=float(low),ci_high_pct=float(high),
                                interval_displayed=bool(high>low)))
    a.set_xlim(-.55,2.55);a.set_ylim(0,118)
    a.yaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
    a.set_xticks(x)
    a.set_xticklabels(['Matching\nprecision ↑','Overall\ncoverage ↑','Duplicate\nmatch rate ↓'])
    for label in a.get_xticklabels():label.set_linespacing(1.0)
    a.set_ylabel('Rate (%)',fontsize=quality.BODY_SIZE,labelpad=6)
    a.set_xlabel('Evaluation metric',fontsize=quality.BODY_SIZE,labelpad=10)
    a.set_title('(a) Matching quality',loc='left',fontsize=quality.TITLE_SIZE,
                fontweight='bold',pad=18)
    for k,(method,color) in enumerate(zip(quality.METHODS,quality.COLORS)):
        data=quality.DATA[method];values=quality.distance_values(method)
        b.plot(np.arange(4),values[:4],color=color,linewidth=quality.LINE_WIDTH,
               linestyle=('-', '--')[k],marker=('o','s')[k],markersize=(9,6.5)[k],
               markeredgecolor='black',markeredgewidth=1,zorder=5)
        for j,(value,low,high) in enumerate(zip(values[:4],data['distance_ci_low'][:4],data['distance_ci_high'][:4])):
            if low is not None:
                b.errorbar(j,value,yerr=[[value-low],[high-value]],fmt='none',ecolor=color,
                           elinewidth=quality.ERROR_WIDTH,capsize=5,capthick=quality.TICK_WIDTH,zorder=4)
            plotted.append(dict(panel='b',metric='matching_precision',method=method,
                                separation=quality.DISTANCE_LABELS[j],value_pct=float(value),
                                ci_low_pct=low,ci_high_pct=high,interval_displayed=low is not None))
    b.set_xlim(-.35,3.35);b.set_ylim(*quality.ROBUSTNESS_YLIMITS)
    b.yaxis.set_major_locator(FixedLocator([90,92,94,96,98,100]))
    b.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    b.set_xticks(np.arange(4));b.set_xticklabels(quality.DISTANCE_LABELS)
    b.set_xlabel('Agent separation (m)',fontsize=quality.BODY_SIZE,labelpad=10)
    b.set_ylabel('Matching precision (%)',fontsize=quality.BODY_SIZE,labelpad=6)
    b.set_title('(b) Matching robustness',loc='left',fontsize=quality.TITLE_SIZE,
                fontweight='bold',pad=18)
    handles=[Patch(facecolor=color,edgecolor='black',linewidth=quality.FRAME_WIDTH,label=method)
             for method,color in zip(quality.METHODS,quality.COLORS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.99),ncol=2,
               frameon=False,fontsize=quality.BODY_SIZE,handlelength=1.4,handletextpad=.5,
               borderaxespad=0,borderpad=0,columnspacing=1.5)
    fig.subplots_adjust(left=.09,right=.975,bottom=.18,top=.79,wspace=.32)
    return fig,font,plotted

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=parser.parse_args();output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    quality=load_source('draw_matching_quality_robustness_standalone_12x6.py','source_matching_quality')
    failure=load_source('draw_matching_failure_rates_standalone_12x6.py','source_matching_failure')
    protected=[ROOT/'draw_matching_quality_robustness_standalone_12x6.py',ROOT/'draw_matching_failure_rates_standalone_12x6.py']
    protected += [OUTPUT/(stem+'.'+ext) for stem in ['matching_quality_robustness','duplicate_match_rate'] for ext in ['png','pdf']]
    protected += [OUTPUT/'matching_quality_robustness_source.json',OUTPUT/'matching_failure_rates_source.json']
    before={str(p):sha256(p) for p in protected if p.is_file()}
    # Refuse to overwrite any previous combined output; originals are always protected.
    stem=STEM
    for i in range(10000):
        stem=STEM if i==0 else STEM+'_%03d'%i
        if not any((output/(stem+suffix)).exists() for suffix in ['.png','.pdf','_source.json']):break
    else:raise RuntimeError('No unused combined output name')
    fig,font,rows=build_figure(quality,failure)
    for ext in ['png','pdf']:
        with (output/(stem+'.'+ext)).open('xb') as handle:
            fig.savefig(handle,format=ext,dpi=400,facecolor='white',
                        metadata=None if ext=='png' else {'Title':'Matching quality and robustness','CreationDate':None,'ModDate':None})
    plt.close(fig)
    assert before=={str(p):sha256(p) for p in protected if p.is_file()}
    provenance=dict(generator=str(Path(__file__).resolve()),generator_sha256=sha256(__file__),
                    data_kind='MEASURED_STAGE2_V2_NATIVE_DIAGNOSTIC_REPLAY',
                    panel_a_metrics=['matching_precision','overall_coverage','duplicate_match_rate'],
                    metric_direction=dict(matching_precision='higher is better',overall_coverage='higher is better',duplicate_match_rate='lower is better'),
                    panel_b_metric='matching precision by agent separation',canvas_inches=list(quality.CANVAS_SIZE),png_dpi=400,
                    png_pixels=[4800,2400],font=font,title_size_pt=28,body_size_pt=24,tick_size_pt=20,
                    value_label_size_pt=quality.TICK_SIZE,frame_width_pt=quality.FRAME_WIDTH,curve_width_pt=quality.LINE_WIDTH,
                    bar_width_data_units=.36,bar_center_separation=.36,
                    multiline_tick_label_linespacing=1.0,
                    margins=dict(left=.09,right=.975,bottom=.18,top=.79,wspace=.32),
                    bootstrap_replicates=10000,bootstrap_unit='scene',bootstrap_seed=20261106,
                    unknown_separation='Same as original: not plotted; remains in overall precision',
                    omitted_degenerate_intervals='Hungarian duplicate rate and >=8m precision, same as original',
                    plotted_statistics=rows,protected_original_sha256=before,all_originals_unchanged=True,
                    output_sha256={ext:sha256(output/(stem+'.'+ext)) for ext in ['png','pdf']})
    (output/(stem+'_source.json')).write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(png=str(output/(stem+'.png')),pdf=str(output/(stem+'.pdf')),originals_unchanged=True),indent=2))
if __name__=='__main__':main()
