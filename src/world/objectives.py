import torch
import torch.nn.functional as F
from .blocks import masked_mean
from .relations import module_values,cross_moment_error

def mse_mask(x,y,m):
    if not m.any(): return x.sum()*0.
    return (x[m]-y[m]).square().mean()

def variance_cov(z,valid):
    x=z[valid].float()
    if len(x)<2: return z.sum()*0.
    x=x-x.mean(0); cov=x.T@x/(len(x)-1)
    var=F.relu(.5-(cov.diag()+1e-4).sqrt()).mean()
    return var+.01*(cov-torch.diag_embed(cov.diag())).square().sum()/x.shape[-1]


def require_endpoint_program_support(model,source,target):
    """Do not train a completely unmeasured program as a zero target.

    Partial-program values remain measured-subset statistics, with coverage
    reported separately. Static pretraining can retain fully missing programs.
    """
    if not model.config.anchor_programs: return
    weights=model.encoder.program_matrix.detach().abs()
    for label,cloud in (('source',source),('target',target)):
        support=cloud['observed'].to(weights.dtype)@weights
        if not (support[cloud['valid']]>0).all():
            raise ValueError(label+' endpoint has a completely unobserved program; select a fixed program schema covered by the measured panel')

def representation_loss(model,source,mask_rate=.35,spatial_weight=.5,relation_weight=.25,paired_weight=.1,spatial_mode="real",structure_weight=.1):
    if spatial_mode not in ("real","shuffle","off"): raise ValueError("spatial_mode")
    x,o,v=source['x'],source['observed'],source['valid']
    c=model.config
    hide=torch.rand(*v.shape,c.groups,device=x.device)<mask_rate
    group_observed=(o[...,model.encoder.index]&model.encoder.exists).any(-1)
    hide&=group_observed
    # Retain at least one measured group whenever possible. If just one,
    # masked prediction has no within-cell context, so skip that cell's masking.
    keep=group_observed.to(torch.int64).argmax(-1)
    all_hidden=(hide==group_observed).all(-1)&v
    hide.scatter_(-1,keep[...,None],hide.gather(-1,keep[...,None])&~all_hidden[...,None])
    z,full=model.encoder(x,o)
    zm,masked=model.encoder(x,o,hide)
    with torch.no_grad(): _,target=model.teacher(x,o)
    # Masked token predictor uses only corrupted student input, not full student tokens.
    jepa=mse_mask(model.mask_predictor(masked),target,hide&v[...,None])
    hidden_genes=hide[...,model.encoder.gene_groups]&o
    reconstruction=mse_mask(model.decoder(z,noise_std=c.latent_noise),x,o&v[...,None])
    denoise=mse_mask(model.decoder(zm),x,hidden_genes&v[...,None])
    reg=variance_cov(z[...,c.groups:] if c.anchor_programs else z,v)
    spatial=x.new_zeros(()); module=spatial; relation=spatial; paired=spatial
    eligible=x.new_zeros(())
    if 'coords' in source and spatial_mode!='off':
        coords=source['coords']; cv=source.get('coord_valid',v)&v
        # Shuffle position assignment within a patch, preserving expression and geometry distribution.
        if spatial_mode=='shuffle':
            coords=coords.clone()
            for i in range(len(v)):
                ids=torch.where(cv[i])[0]; coords[i,ids]=coords[i,ids[torch.randperm(len(ids),device=x.device)]]
        hidden=(torch.rand(v.shape,device=x.device)<mask_rate)&cv
        first=cv.to(torch.int64).argmax(1); hidden.scatter_(1,first[:,None],False)
        visible=v&~hidden
        pred,mp,w,has=model.population.relations.masked(z,v,coords,visible,cv)
        selected=hidden&has
        eligible=selected.sum().to(x.dtype)
        if selected.any():
            with torch.no_grad(): tz,_=model.teacher(x,o)
            spatial=mse_mask(pred,tz,selected)
            mv,mo=module_values(x,o,model.encoder.index,model.encoder.exists)
            module=mse_mask(mp,mv,mo&selected[...,None])
            relation=cross_moment_error(mp,mv,mo,visible,selected,w)
    if c.paired_dim and 'paired' in source:
        # Only genuine within-cell paired observations; no matching of independent cells.
        pm=source['paired_mask']&v[...,None]
        hp=model.population.paired(source['paired'],pm,(*v.shape,c.width),z)
        with torch.no_grad(): tz,_=model.teacher(x,o)
        # Pretrain the actual fusion route. No RNA query or sample context is
        # provided here, so the paired view cannot be bypassed by full RNA.
        zero=torch.zeros_like(hp)
        fused=model.population.modalities(zero,hp,zero,pm.any(-1),torch.zeros_like(v),drop_modalities=False)
        paired=mse_mask(model.population.paired_readout(fused),tz,pm.any(-1))
    programs,pmask,_=model.encoder.programs(x,o)
    decoded_programs,_,_=model.encoder.programs(model.decoder(z),o)
    program_cycle=mse_mask(decoded_programs,programs,pmask&v[...,None])
    structure=x.new_zeros(())
    if structure_weight and hasattr(model.transition,'structural_loss'):
        sc=source.get('coords') if spatial_mode!='off' else None
        cv=source.get('coord_valid') if sc is not None else None
        if sc is not None and spatial_mode=='shuffle': sc=coords
        structure,_=model.transition.structural_loss(programs,pmask,v,coords=sc,coord_valid=cv)
    loss=jepa+reconstruction+.5*denoise+.1*reg+.2*program_cycle+spatial_weight*spatial+relation_weight*(module+relation)+paired_weight*paired+structure_weight*structure
    metrics=dict(jepa=jepa,reconstruction=reconstruction,denoise=denoise,regularizer=reg,spatial=spatial,module=module,relation=relation,paired=paired,program_cycle=program_cycle,structure=structure,spatial_cells=eligible)
    if c.paired_prediction_weight:
        prediction=model.population.rna_to_paired(z)
        if c.paired_dim and 'paired' in source:
            auxiliary=mse_mask(prediction,source['paired'],pm)
            loss=loss+c.paired_prediction_weight*auxiliary
            metrics['paired_prediction']=auxiliary
        if 'group_aux' in source:
            # One measured auxiliary mean per stratum; no cross-assay cell correspondence.
            auxiliary=mse_mask(masked_mean(prediction,v),source['group_aux'],source['group_aux_mask'])
            loss=loss+c.paired_prediction_weight*auxiliary
            metrics['group_prediction']=auxiliary
    return loss,metrics

def endpoint_loss(model,source,target,action,mean_weight=1.,expression_weight=.5,null_action=None,source_kind='contemporaneous_control',spatial_mode='real'):
    require_endpoint_program_support(model,source,target)
    if not model.calibrated.item(): raise RuntimeError('calibrate frozen latent coordinate before endpoint training')
    anchor,mem=model.condition_on(source,action,null_action,source_kind,spatial_mode)
    # No matching across source/target rows or cells. Independent target draws.
    with torch.no_grad(): y=model.normalize(model.encode(target))
    v=target['valid']; target_mean=masked_mean(y,v)
    mean_loss=F.mse_loss(anchor,target_mean)
    # Separate observed location from shape. Independent target cells are never
    # paired to source cells; target centering has no gradient into the encoder.
    r1=(y-target_mean[:,None]).masked_fill(~v[...,None],0)
    eps=torch.randn_like(r1); tau=torch.rand(*v.shape,1,device=y.device,dtype=y.dtype)
    rt=(1-tau)*eps+tau*r1
    velocity=model.flow(rt,tau,mem)
    flow_loss=mse_mask(velocity,r1-eps,v)
    # Mean readout uses the full predicted endpoint approximation, not decoded
    # latent mean alone; one-step velocity provides a low-cost endpoint estimate.
    residual=rt+(1-tau)*velocity
    if model.config.center_samples: residual=residual-masked_mean(residual,v)[:,None]
    estimated=anchor[:,None]+residual
    expr=model.decode(estimated)
    panel=target['observed'].any(1)
    observed_mean=masked_mean(target['x'],v)
    pred_mean=masked_mean(expr,v)
    expression=mse_mask(pred_mean,observed_mean,panel)
    # Variance is a population statistic, not a per-cell paired target.
    pv=masked_mean((expr-pred_mean[:,None]).square(),v)
    tv=masked_mean((target['x']-observed_mean[:,None]).square(),v)
    variance=mse_mask(torch.log1p(pv),torch.log1p(tv),panel)
    return flow_loss+mean_weight*mean_loss+expression_weight*expression+.05*variance,dict(flow=flow_loss,mean=mean_loss,expression=expression,variance=variance)


def spatial_endpoint_loss(model,source,target,action,null_action,source_kind='contemporaneous_control'):
    """Unpaired fixed-topology distribution/moment calibration, never node MSE.

    Requires observed source AND target graphs. It cannot identify individual
    trajectories or causal neighbor effects, even if the moment loss is small.
    """
    from .relations import spatial_weights
    from .evaluation import energy
    require_endpoint_program_support(model,source,target)
    if 'coords' not in source or 'coords' not in target:
        raise ValueError('spatial endpoint supervision needs two observed graphs')
    info,_=model._condition(source,action,null_action,source_kind)
    predicted=info['node_mean']
    with torch.no_grad(): truth=model.normalize(model.encode(target))
    k=model.config.groups
    sw=spatial_weights(source['coords'],source['valid'],model.config.neighbors,source.get('coord_valid')).to(predicted.dtype)
    tw=spatial_weights(target['coords'],target['valid'],model.config.neighbors,target.get('coord_valid')).to(truth.dtype)
    terms=[]
    for b in range(len(predicted)):
        ps=predicted[b,source['valid'][b],:k]
        ys=truth[b,target['valid'][b],:k]
        terms.append(energy(ps,ys))
        pc=predicted[b,:,:k]-ps.mean(0)
        yc=truth[b,:,:k]-ys.mean(0)
        # Only valid nodes contribute; no source/target coordinate registration.
        pc=pc.masked_fill(~source['valid'][b,:,None],0)
        yc=yc.masked_fill(~target['valid'][b,:,None],0)
        pm=pc.T@(sw[b]@pc)/source['valid'][b].sum().clamp_min(1)
        ym=yc.T@(tw[b]@yc)/target['valid'][b].sum().clamp_min(1)
        terms.append(.1*(pm-ym).square().mean())
    return torch.stack(terms).sum()/len(predicted)
