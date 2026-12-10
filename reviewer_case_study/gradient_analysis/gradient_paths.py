"""Measured parameter/tensor gradient paths, with disjoint semantic groups."""
import re,math
import numpy as np
import torch


def parameter_group(name,net):
    if name.startswith('img_backbone.'):return 'visual_backbone'
    if name.startswith('img_neck.'):return 'visual_neck'
    if name.startswith('depth_branch.'):return 'unused_depth_branch'
    if name.startswith('head.det_head.'):
        if '.cls_branch.' in name or '.cls_layers.' in name:return 'detection_classification'
        if '.reg_branch.' in name:return 'detection_box_regression'
        if '.quality_branch.' in name or '.quality_layers.' in name:return 'detection_quality'
        index=re.search(r'head\.det_head\.layers\.(\d+)\.',name)
        if index and net.head.det_head.operation_order[int(index.group(1))]=='refine':return 'detection_box_regression'
        if '.anchor_encoder.' in name:return 'detection_anchor_encoder'
        return 'detection_features_and_attention'
    if name.startswith('head.map_head.'):
        if '.cls_branch.' in name or '.cls_layers.' in name:return 'map_classification'
        index=re.search(r'head\.map_head\.layers\.(\d+)\.',name)
        if index and net.head.map_head.operation_order[int(index.group(1))]=='refine':return 'map_regression'
        if '.reg_branch.' in name:return 'map_regression'
        return 'map_features_and_attention'
    if name.startswith('head.motion_plan_head.'):
        for key in ['motion_reg_branch','motion_cls_branch','plan_reg_branch','plan_cls_branch','plan_status_branch']:
            if '.'+key+'.' in name:return {'motion_reg_branch':'motion_regression_output','motion_cls_branch':'motion_classification_output','plan_reg_branch':'planning_regression_output','plan_cls_branch':'planning_classification_output','plan_status_branch':'planning_status_output'}[key]
        if '.ego_feature_encoder.' in name:return 'ego_image_encoder'
        if '.motion_anchor_encoder.' in name:return 'motion_anchor_encoder'
        if '.plan_anchor_encoder.' in name:return 'planning_anchor_encoder'
        match=re.search(r'\.layers\.(\d+)\.',name)
        if match:
            op=net.head.motion_plan_head.operation_order[int(match.group(1))]
            return {'temp_gnn':'shared_temporal_attention','gnn':'shared_agent_attention','cross_gnn':'shared_map_attention','norm':'shared_norm_ffn_projection','ffn':'shared_norm_ffn_projection'}.get(op,'other_motion_planning')
        if '.fc_before.' in name or '.fc_after.' in name:return 'shared_norm_ffn_projection'
        if any(name.endswith('.'+x) for x in ['plan_anchor','motion_anchor','ego_anchor']):return 'fixed_motion_planning_anchors'
        return 'other_motion_planning'
    return 'other'


def tensor_items(value,prefix):
    result={}
    if torch.is_tensor(value) and value.is_floating_point():result[prefix]=value
    elif isinstance(value,(tuple,list)):
        for j,v in enumerate(value):result.update(tensor_items(v,prefix+'.'+str(j)))
    elif isinstance(value,dict):
        for key,v in value.items():result.update(tensor_items(v,prefix+'.'+str(key)))
    return result


def tensor_grad_stats(tensor):
    g=tensor.grad if tensor.requires_grad and tensor.is_leaf is False else tensor.grad
    return {'requires_grad':bool(tensor.requires_grad),'has_grad_fn':tensor.grad_fn is not None,
            'gradient_state':'none' if g is None else 'nonzero' if torch.count_nonzero(g) else 'zero',
            'gradient_norm':None if g is None else float(g.detach().double().norm()),
            'gradient_nonzero_elements':None if g is None else int(torch.count_nonzero(g))}


def param_stats(net,gplan,gevo,trial):
    rows=[];groups={}
    for name,param in net.named_parameters():
        group=parameter_group(name,net);p=gplan.get(name);e=gevo.get(name)
        def metric(g):
            if not param.requires_grad:return ('frozen',0.,0,0)
            if g is None:return ('none',None,0,0)
            nonzero=int(torch.count_nonzero(g));significant=int((g.abs()>1e-12).sum())
            return ('nonzero' if nonzero else 'zero',float(g.double().square().sum()),nonzero,significant)
        ps,pn,pnz,pbig=metric(p);es,en,enz,ebig=metric(e)
        dot=float((p.double()*e.double()).sum()) if p is not None and e is not None else None
        shared=p is not None and e is not None
        row={'trial':trial,'parameter':name,'group':group,'numel':param.numel(),'trainable':param.requires_grad,
             'plan_state':ps,'evo_state':es,'plan_grad_norm':None if pn is None else math.sqrt(pn),
             'evo_grad_norm':None if en is None else math.sqrt(en),'plan_nonzero_elements':pnz,'evo_nonzero_elements':enz,
             'plan_above_1e12_elements':pbig,'evo_above_1e12_elements':ebig,
             'both_losses_reach_parameter':shared,
             'gradient_cosine':dot/math.sqrt(pn*en) if dot is not None and pn and en else None}
        rows.append(row)
        if group not in groups:groups[group]={'trial':trial,'group':group,'total_parameter_tensors':0,'trainable_parameter_tensors':0,'frozen_parameter_tensors':0,'trainable_elements':0,'frozen_elements':0,'plan_none_tensors':0,'plan_zero_tensors':0,'plan_nonzero_tensors':0,'evo_none_tensors':0,'evo_zero_tensors':0,'evo_nonzero_tensors':0,'plan_nonzero_elements':0,'evo_nonzero_elements':0,'plan_norm2':0.,'evo_norm2':0.,'shared_tensors':0,'shared_nonzero_tensors':0,'shared_dot':0.,'shared_plan_norm2':0.,'shared_evo_norm2':0.}
        r=groups[group];r['total_parameter_tensors']+=1
        r['trainable_parameter_tensors' if param.requires_grad else 'frozen_parameter_tensors']+=1
        r['trainable_elements' if param.requires_grad else 'frozen_elements']+=param.numel()
        if param.requires_grad:
            r['plan_'+ps+'_tensors']+=1;r['evo_'+es+'_tensors']+=1
            r['plan_nonzero_elements']+=pnz;r['evo_nonzero_elements']+=enz
            r['plan_norm2']+=pn or 0;r['evo_norm2']+=en or 0
        if shared:
            r['shared_tensors']+=1;r['shared_nonzero_tensors']+=bool(pnz and enz)
            r['shared_dot']+=dot;r['shared_plan_norm2']+=pn;r['shared_evo_norm2']+=en
    for r in groups.values():
        for loss in ['plan','evo']:
            r[loss+'_grad_norm']=math.sqrt(r[loss+'_norm2'])
            r[loss+'_nonzero_tensor_coverage_pct']=100*r[loss+'_nonzero_tensors']/r['trainable_parameter_tensors'] if r['trainable_parameter_tensors'] else None
            r[loss+'_nonzero_element_coverage_pct']=100*r[loss+'_nonzero_elements']/r['trainable_elements'] if r['trainable_elements'] else None
        r['shared_gradient_cosine']=r['shared_dot']/math.sqrt(r['shared_plan_norm2']*r['shared_evo_norm2']) if r['shared_plan_norm2'] and r['shared_evo_norm2'] else None
    return rows,list(groups.values())
