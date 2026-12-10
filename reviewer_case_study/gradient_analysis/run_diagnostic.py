#!/usr/bin/env python
"""Real OEL current-code gradient paths and independent one-step controls."""
import gc,math,time
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import *
from gradient_paths import parameter_group,tensor_items,tensor_grad_stats,param_stats


def save_trace(name,outs,features,ego_record,refine_record):
    refs=tensor_items(features,'image_features')
    for number,prefix in [(0,'det'),(1,'map')]:
        for key in ['instance_feature','anchor_embed']:
            if key in outs[number]:refs[prefix+'.'+key]=outs[number][key]
        for key in ['prediction','classification']:refs[prefix+'.'+key]=outs[number][key][-1]
    for number,prefix in [(2,'motion'),(3,'planning')]:
        for key in ['prediction','classification']:refs[prefix+'.'+key]=outs[number][key][-1]
    refs['shared_agent_ego_features']=outs[4]['instance_feature'];refs['attention_weights_for_hard_topk']=outs[4]['attn_weights_gnn']
    if ego_record:refs['ego_image_feature']=ego_record[-1]
    if refine_record:
        for j,label in enumerate(['motion_query','planning_query','refine_ego_feature','refine_ego_anchor_embed']):refs[label]=refine_record[-1][j]
    for value in refs.values():
        if value.requires_grad:value.retain_grad()
    return refs


def train_gradients(net,initial,data,trial):
    reset_memory(net);net.load_state_dict(initial);net.train();net.zero_grad(set_to_none=True)
    seed(SEED+trial);data['img'].requires_grad_(True);data['next_img'].requires_grad_(True)
    ego=[];refine=[];capture={};matched=[]
    h1=net.head.motion_plan_head.instance_queue.ego_feature_encoder.register_forward_hook(lambda m,a,o:ego.append(o))
    last=net.head.motion_plan_head.layers[-1]
    h2=last.register_forward_pre_hook(lambda m,a:refine.append(a))
    outs,features=forward(net,data);h1.remove();h2.remove()
    plan_losses=net.head.motion_plan_head.loss_planning(outs[3],data)
    lplan=sum(plan_losses.values());refs=save_trace('current',outs,features,ego,refine)
    bn_before={n:b.detach().cpu().clone() for n,b in net.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    def head_capture(module,args,output):
        capture['teacher']=module;capture['teacher_outs']=output
        capture['teacher_features']=tensor_items(args[0],'next_image_features')
        for value in capture['teacher_features'].values():
            if value.requires_grad:value.retain_grad()
    hh=net.head.register_forward_hook(head_capture)
    original_l1=torch.nn.functional.l1_loss
    def l1(pred,target,*args,**kwargs):
        matched.append({'pred':pred,'target':target,'pred_requires_grad':pred.requires_grad,'target_requires_grad':target.requires_grad,'target_grad_fn':target.grad_fn is not None})
        return original_l1(pred,target,*args,**kwargs)
    with patch('torch.nn.functional.l1_loss',side_effect=l1):levo=net.get_evo_loss(outs,data,features)['loss_evo']
    hh.remove()
    active=sum(len(r['pred']) for r in matched)
    current_logits=outs[3]['classification'][-1].reshape(1,3,6)[0,int(data['gt_ego_fut_cmd'].argmax())]
    entropy=float((-(current_logits.softmax(-1)*(current_logits.softmax(-1)+1e-9).log()).sum()).detach())
    trial_info={'trial':trial,'n_matched_agents':active,'raw_evo':float(levo.detach()),'L_plan':float(lplan.detach()),'raw_entropy':entropy,
                'planning_loss_terms':{k:float(v.detach()) for k,v in plan_losses.items()},
                'pseudo_head_is_distinct_deepcopy':capture.get('teacher') is not net.head,
                'pseudo_head_training':bool(capture['teacher'].training) if 'teacher' in capture else None,
                'pseudo_detection_requires_grad':bool(capture['teacher_outs'][0]['prediction'][-1].requires_grad) if 'teacher_outs' in capture else None,
                'next_feature_requires_grad':any(v.requires_grad for v in capture.get('teacher_features',{}).values()),
                'backbone_BN_buffers_changed_during_teacher_forward':sum(not torch.equal(bn_before[n],b.detach().cpu()) for n,b in net.named_buffers() if n in bn_before)}
    if not active or float(levo.detach())<=0:
        trial_info['status']='no_valid_evo_match';del refs,outs,features,capture,matched,levo,lplan,ego,refine;gc.collect();torch.cuda.empty_cache()
        return trial_info,None,None,None,None,None
    gradients={};tensor_rows=[];pseudo_checks={}
    for label,loss in [('plan',lplan),('evo',levo)]:
        net.zero_grad(set_to_none=True);data['img'].grad=None;data['next_img'].grad=None
        for value in list(refs.values())+list(capture['teacher_features'].values()):
            if value.requires_grad:value.grad=None
        loss.backward(retain_graph=label=='plan')
        gradients[label]={n:p.grad.detach().cpu().clone() for n,p in net.named_parameters() if p.grad is not None}
        for name,value in refs.items():tensor_rows.append(dict(trial=trial,loss=label,tensor=name,**tensor_grad_stats(value)))
        tensor_rows.append(dict(trial=trial,loss=label,tensor='next_image_input',**tensor_grad_stats(data['next_img'])))
        for name,value in capture['teacher_features'].items():tensor_rows.append(dict(trial=trial,loss=label,tensor=name,**tensor_grad_stats(value)))
        teacher_grad=sum(p.grad is not None for p in capture['teacher'].parameters())
        pseudo_checks[label]={'teacher_parameter_tensors_with_grad':teacher_grad,'next_input_has_grad':data['next_img'].grad is not None,
                              'teacher_detection_has_grad_fn':capture['teacher_outs'][0]['prediction'][-1].grad_fn is not None,
                              'all_pseudo_targets_detached':all(not r['target_requires_grad'] and not r['target_grad_fn'] for r in matched)}
        assert teacher_grad==0 and data['next_img'].grad is None and pseudo_checks[label]['all_pseudo_targets_detached']
    matched_rows=[]
    for item in matched:
        pred=item['pred'].detach().cpu().numpy();target=item['target'].detach().cpu().numpy()
        for k,(p,t) in enumerate(zip(pred,target)):matched_rows.append({'trial':trial,'agent_ordinal':k,'prediction_x':float(p[0]),'prediction_y':float(p[1]),'pseudo_x':float(t[0]),'pseudo_y':float(t[1]),'L1_mean':float(np.abs(p-t).mean()),'pseudo_target_requires_grad':False})
    pp,gg=param_stats(net,gradients['plan'],gradients['evo'],trial)
    trial_info.update(status='valid',pseudo_gradient_checks=pseudo_checks)
    assert all(p.grad is None for n,p in net.named_parameters() if not p.requires_grad)
    net.zero_grad(set_to_none=True)
    del refs,outs,features,capture,matched,levo,lplan,ego,refine,plan_losses,current_logits
    gc.collect();torch.cuda.empty_cache()
    return trial_info,gradients['plan'],gradients['evo'],pp,gg,(tensor_rows,matched_rows)


def apply_step(net,initial,gplan,gevo,arm,lr,weight):
    net.load_state_dict(initial);reset_memory(net);net.eval();updates=[]
    with torch.no_grad():
        for name,p in net.named_parameters():
            if not p.requires_grad:continue
            a=gplan.get(name);b=gevo.get(name);gradient=None
            if arm=='plan_only':gradient=a
            elif arm=='evo_only':gradient=None if b is None else b*weight
            elif arm=='joint':
                if a is not None or b is not None:gradient=(a if a is not None else torch.zeros_like(b))+(b*weight if b is not None else 0)
            elif arm=='evo_shared_only':gradient=b*weight if a is not None and b is not None else None
            elif arm=='evo_motion_output_only':gradient=b*weight if b is not None and '.motion_reg_branch.' in name else None
            elif arm!='no_update':raise ValueError(arm)
            if gradient is None:continue
            rate=lr*(.1 if name.startswith('img_backbone.') else 1.)
            delta=gradient*(-rate);p.add_(delta.to(p.device))
            updates.append({'arm':arm,'parameter':name,'group':parameter_group(name,net),'update_norm':float(delta.double().norm()),'lr':rate})
    return updates


def evaluate(net,episodes,val,trial,arm):
    outputs=[]
    with torch.no_grad():
        for case in episodes:
            reset_memory(net);seed(SEED+case['index']);last=None
            for index,data_cpu in case['data']:
                data=scatter(data_cpu,[0])[0];last,_=forward(net,data)
            info=val.data_infos[case['index']];cmd=int(info['gt_ego_fut_cmd'].argmax())
            raw=last[3]['classification'][-1].reshape(1,3,6)
            plans=last[3]['prediction'][-1].reshape(1,3,6,6,2).cumsum(-2)
            decoder=net.head.motion_plan_head.planning_decoder
            post,final=decoder.select(last[0],last[2],raw,plans,data)
            raw_logits=raw[0,cmd].detach().cpu().numpy();post_logits=post[0,cmd].detach().cpu().numpy();candidate=plans[0,cmd].detach().cpu().numpy()
            gt=info['gt_ego_fut_trajs'].cumsum(0);err=np.linalg.norm(candidate-gt[None],axis=-1)
            errors=np.stack([err[:,:k].mean(-1) for k in [2,4,6]],-1).astype(float).mean(-1)
            assert np.max(np.abs(final[0].cpu().numpy()-candidate[post_logits.argmax()]))<1e-6
            outputs.append({'trial':trial,'arm':arm,'sample_token':info['token'],'scene_token':info['scene_token'],'scenario':case['scenario'],
                            'planning':candidate,'raw_logits':raw_logits,'post_logits':post_logits,'GT':gt,'candidate_errors':errors,
                            'max_detection_confidence':float(last[0]['classification'][-1].sigmoid().max()),
                            'n_rescore_penalized_modes':int((post_logits<raw_logits-900).sum())})
    return outputs


def main():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0);seed()
    cfg=config();train=dataset(cfg,'train');val=dataset(cfg,'val')
    assert not {i['scene_token'] for i in train.data_infos}&{i['scene_token'] for i in val.data_infos}
    net=model(cfg);initial=cpu(net.state_dict());net.eval()
    source_paths=[ROOT/'projects/mmdet3d_plugin/models'/p for p in ['sparsedrive.py','sparsedrive_head.py','motion/motion_planning_head.py','motion/motion_blocks.py','motion/instance_queue.py','motion/decoder.py','instance_bank.py']]
    source_paths += [ROOT/'projects/configs/sparsedrive_small_stage2.py',ROOT/'projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py']
    manifest={str(p):{'sha256':digest(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in source_paths}
    manifest[str(CHECKPOINT)]={'sha256':digest(CHECKPOINT),'bytes':CHECKPOINT.stat().st_size,'mtime_ns':CHECKPOINT.stat().st_mtime_ns}
    (OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    labels=list(csv.DictReader(open(CASE/'scenario_experiments/scenario_labels.csv')));labels_by={r['sample_token']:r for r in labels}
    vi={i['token']:j for j,i in enumerate(val.data_infos)};rng=np.random.RandomState(SEED);episodes=[];scenes=set()
    for cat in ['Straight','Curved','Intersection']:
        choices=[r for r in labels if r['scenario']==cat];rng.shuffle(choices);n=0
        for r in choices:
            j=vi[r['sample_token']]
            if j<2 or any(x['scene_token']!=r['scene_token'] for x in val.data_infos[j-2:j+1]) or r['scene_token'] in scenes:continue
            episodes.append({'index':j,'scenario':cat,'data':[(k,batch(val,k,on_gpu=False)) for k in range(j-2,j+1)]})
            scenes.add(r['scene_token']);n+=1
            if n==3:break
        assert n==3
    validation_manifest=[{'sample_token':val.data_infos[r['index']]['token'],'scene_token':val.data_infos[r['index']]['scene_token'],'index':r['index'],'scenario':r['scenario'],'warmup_tokens':[val.data_infos[k]['token'] for k,_ in r['data'][:-1]]} for r in episodes]
    (OUT/'validation_manifest.json').write_text(json.dumps(validation_manifest,indent=2))
    starts=[];last_scene=None
    for j,i in enumerate(train.data_infos):
        if i['scene_token']!=last_scene:starts.append(j);last_scene=i['scene_token']
    candidates=[10]+[j+10 for j in starts[1:]]
    all_params=[];all_groups=[];all_tensors=[];all_matches=[];all_updates=[];all_outputs=[];trials=[];attempts=[];accepted_scenes=set()
    for index in candidates[:24]:
        info=train.data_infos[index]
        if info['scene_token'] in accepted_scenes or not np.all(info['gt_ego_fut_masks']) or train.data_infos[index+1]['scene_token']!=info['scene_token']:continue
        trial=len(trials);data=batch(train,index);start=time.time()
        print('TRAIN CANDIDATE',index,info['token'],'trial',trial,flush=True)
        result,gplan,gevo,pp,gg,extra=train_gradients(net,initial,data,trial)
        result.update(sample_token=info['token'],next_sample_token=train.data_infos[index+1]['token'],scene_token=info['scene_token'],dataset_index=index,seconds=time.time()-start)
        attempts.append(result)
        (OUT/'training_attempts.json').write_text(json.dumps(attempts,indent=2))
        if result['status']!='valid':print('SKIP NO MATCH',index,flush=True);continue
        print('VALID TRAIN',index,'matched',result['n_matched_agents'],'plan',result['L_plan'],'evo',result['raw_evo'],flush=True)
        trials.append(result);accepted_scenes.add(info['scene_token']);all_params+=pp;all_groups+=gg;all_tensors+=extra[0];all_matches+=extra[1]
        arms=['no_update','plan_only','evo_only','joint']+(['evo_shared_only','evo_motion_output_only'] if trial==0 else [])
        for arm in arms:
            updates=apply_step(net,initial,gplan,gevo,arm,cfg.optimizer.lr,cfg.model.evo_cfg.loss_weight)
            all_updates += [dict(trial=trial,**r) for r in updates]
            start=time.time();records=evaluate(net,episodes,val,trial,arm);all_outputs+=records
            print('EVALUATED',trial,arm,len(records),'seconds',time.time()-start,flush=True)
            torch.save(all_outputs,OUT/'validation_outputs.pt')
        csvwrite('parameter_gradients.csv',all_params);csvwrite('module_gradients.csv',all_groups);csvwrite('tensor_gradient_paths.csv',all_tensors);csvwrite('evo_matches.csv',all_matches);csvwrite('parameter_updates.csv',all_updates)
        (OUT/'training_samples.json').write_text(json.dumps(trials,indent=2))
        del gplan,gevo,data,pp,gg,extra;gc.collect();torch.cuda.empty_cache()
        if len(trials)==3:break
    assert len(trials)==3,'Insufficient effective Evo matches; report partial attempts without inventing results.'
    param_inventory=[{'parameter':n,'group':parameter_group(n,net),'trainable':p.requires_grad,'numel':p.numel(),'shape':list(p.shape)} for n,p in net.named_parameters()]
    (OUT/'parameter_inventory.json').write_text(json.dumps(param_inventory,indent=2))
    protocol={'checkpoint_initialization':str(CHECKPOINT),'checkpoint_role':'Source-domain Stage2 checkpoint used to initialize adaptation, rather than final low-confidence OEL checkpoint.',
              'model_config_source':'Saved paper OEL checkpoint config from reviewer_case_study/checkpoint_metadata.json; only sensor/anchor paths resolved in memory and backbone pretrained initializer omitted because strict full state loading supplies every tensor.',
              'training_pairs':len(trials),'training_scenes':len(accepted_scenes),'validation_frames':len(episodes),'validation_scenes':len(scenes),'validation_scene_overlap_with_training_dataset':0,
              'validation_warmup_frames':2,'training_state':'Cold-start train pair; original randomized train pipeline at a fixed index-specific augmentation seed; real native get_evo_loss and loss_planning.',
              'L_plan':'Sum of native planning_loss_cls, planning_loss_reg, planning_loss_status; no map/detection/motion-GT loss.',
              'L_evo':'Native current get_evo_loss: matched current detection position + first motion offset vs stop-gradient next-frame pseudo detection; raw gradient norms reported, update weight=0.5.',
              'optimizer_diagnostic':{'type':'Stateless SGD single step (not an AdamW training reproduction)','lr':float(cfg.optimizer.lr),'backbone_lr_mult':.1,'weight_decay':0.,'momentum':0.,'gradient_clip':None,'evo_weight':float(cfg.model.evo_cfg.loss_weight)},
              'same_initialization':'Every training trial and update arm reloads identical source parameters/buffers; training BN changes discarded; eval uses same fixed images, seeds and per-episode reset followed by two native warmup forwards.',
              'conditions':['no_update','plan_only','evo_only','joint'],'supplemental_trial0_conditions':['evo_shared_only','evo_motion_output_only'],
              'shared_only_definition':'Only Evo gradients on trainable parameters reached by both L_plan and L_evo on that training pair. This is a measured sample-specific shared subset.',
              'motion_only_definition':'Only Evo gradients on motion_reg_branch parameters. No raw planning-output branch weights are changed.',
              'gradient_categories':'Frozen parameters excluded from trainable coverage; None means no backward path; a materialized exactly-zero tensor is distinct; nonzero means count_nonzero>0. Cosine is on the intersection of parameter tensors reached by both losses, with zero-norm cases N/A.',
              'scores':'Raw logits recorded before native collision rescore; native use_rescore=True and legacy correct_ego_box_offset=False held equal in all arms. Raw and post-rescore modes and regrets saved separately.',
              'metric':'Project Avg L2: mean of 1/2/3s cumulative L2. GT-best score margin uses minimum-Avg-L2 candidate; fixed-no-update oracle index margin is primary paired measure, arm-specific oracle margin also saved.',
              'operation_order':list(net.head.motion_plan_head.operation_order),
              'random_seed':SEED,'precision':'FP32, TF32 disabled; custom CUDA kernels may be nondeterministic, no-update repeats quantify numerical baseline.',
              'gpu':'Visible physical GPU1; allocator cap15% of 80GB to coexist with existing jobs.','peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
              'limits':'Local single-step diagnostics on 3 training pairs x 9 heldout frames, not a validation-set performance or causal training efficacy estimate. No original weights saved or modified.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for path,record in manifest.items():
        p=Path(path);assert p.stat().st_size==record['bytes'] and p.stat().st_mtime_ns==record['mtime_ns']
        if p!=CHECKPOINT:assert digest(p)==record['sha256']
    print('GRADIENT DIAGNOSTIC COMPLETE',json.dumps(protocol),flush=True)


if __name__=='__main__':main()
