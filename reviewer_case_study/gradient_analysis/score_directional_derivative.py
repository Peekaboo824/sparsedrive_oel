#!/usr/bin/env python
"""Current-frame validation raw-margin VJP along a freshly replayed Evo direction.
Native warmup caches are detached, so this isolates the differentiable current
frame path rather than pretending finite differences are exact under CUDA noise.
"""
import sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import *
from run_diagnostic import train_gradients
from gradient_paths import parameter_group


def main():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
    cfg=config();train=dataset(cfg,'train');val=dataset(cfg,'val');net=model(cfg);initial=cpu(net.state_dict())
    original=json.loads((OUT/'training_samples.json').read_text())[0]
    info,gplan,gevo,pp,gg,extra=train_gradients(net,initial,batch(train,original['dataset_index']),0)
    assert info['status']=='valid' and info['n_matched_agents']==original['n_matched_agents']
    del gplan,pp,gg,extra;gc.collect();torch.cuda.empty_cache()
    raw_outputs=torch.load(OUT/'validation_outputs.pt',map_location='cpu')
    baseline={r['sample_token']:r for r in raw_outputs if r['trial']==0 and r['arm']=='no_update'}
    manifest=json.loads((OUT/'validation_manifest.json').read_text());net.load_state_dict(initial);net.eval()
    names=[n for n,p in net.named_parameters() if p.requires_grad];params=[p for p in net.parameters() if p.requires_grad]
    rows=[];groups=[]
    for case in manifest:
        reset_memory(net);seed(SEED+case['index'])
        with torch.no_grad():
            for j in range(case['index']-2,case['index']):forward(net,batch(val,j))
        data=batch(val,case['index']);outs,features=forward(net,data)
        cmd=int(data['gt_ego_fut_cmd'].argmax());logits=outs[3]['classification'][-1].reshape(1,3,6)[0,cmd]
        k=int(baseline[case['sample_token']]['candidate_errors'].argmin());mask=torch.arange(6,device=logits.device)!=k
        margin=logits[k]-logits[mask].max()
        gradients=torch.autograd.grad(margin,params,allow_unused=True)
        accum={};total=0.;motion=0.;nshared=0
        for n,p,g in zip(names,params,gradients):
            if g is None or n not in gevo:continue
            group=parameter_group(n,net);rate=cfg.optimizer.lr*(.1 if n.startswith('img_backbone.') else 1.)
            derivative=-rate*cfg.model.evo_cfg.loss_weight*float((g.detach().cpu().double()*gevo[n].double()).sum())
            total+=derivative;accum[group]=accum.get(group,0.)+derivative;nshared+=1
            if '.motion_reg_branch.' in n:motion+=derivative
        row={'sample_token':case['sample_token'],'scene_token':case['scene_token'],'scenario':case['scenario'],
             'fixed_baseline_oracle_mode':k,'raw_margin':float(margin.detach()),
             'predicted_margin_change_along_Evo_step':total,'motion_output_branch_contribution':motion,
             'n_parameters_with_both_margin_and_Evo_grad':nshared}
        rows.append(row)
        groups += [dict(sample_token=case['sample_token'],group=g,directional_margin_change=d) for g,d in accum.items()]
        print('RAW MARGIN DIRECTIONAL',case['sample_token'],total,'motion-only',motion,flush=True)
        del gradients,outs,features,data,logits,margin;gc.collect();torch.cuda.empty_cache()
    csvwrite('raw_margin_directional_derivatives.csv',rows);csvwrite('raw_margin_directional_by_module.csv',groups)
    (OUT/'directional_derivative_protocol.json').write_text(json.dumps({'train_sample_token':original['sample_token'],
        'replayed_raw_evo':info['raw_evo'],'main_run_raw_evo':original['raw_evo'],'replayed_matched_agents':info['n_matched_agents'],
        'n_validation_samples':len(rows),'formula':'-sum_parameter lr(parameter) * 0.5 * <grad(raw fixed-oracle GT-best margin), grad(raw Evo)>',
        'scope':'Fresh real training replay on the same initialization/pair/seed; small CUDA gradient differences possible. Native temporal warmup caches are detached; derivative pertains to the current-frame differentiable graph. Not an exact prediction of a full updated-history rollout.',
        'result':'Measured direct autograd path to raw Planning score margin, independent of interpreting noisy finite differences as exact.'},indent=2))
    print('DIRECTIONAL AUDIT COMPLETE',flush=True)


if __name__=='__main__':main()
