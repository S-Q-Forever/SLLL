"""A separately recorded OneCycle phase after a completed original V51 run.

This is NOT exact resume of the old learning-rate schedule. It retains model,
AdamW moments/update counts, RNG and absolute data position, and explicitly
starts the same OneCycle recipe again. Exact resume applies within this phase.
No new loss, architecture, language, data or hyperparameter may be supplied.
The original trainer and its checkpoint contract remain unchanged.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts import train_v51 as original
from slll.checkpoint import load_checkpoint, save_checkpoint
from slll.model_v51 import Config, V51
from slll.token_dataset import MMapTokenDataset

PHASE_PROTOCOL = 3


def runtime(device):
    return {'torch': str(torch.__version__), 'numpy': np.__version__,
            'python': sys.version.split()[0], 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'cuda_version': torch.version.cuda,
            'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}


def validate_phase(checkpoint, contract):
    state = checkpoint.get('extra', {}).get('training_state', {})
    if state.get('schema_version') != PHASE_PROTOCOL or state.get('contract') != contract:
        raise ValueError('Continuation checkpoint contract mismatch')
    if checkpoint.get('model_config') != contract['model_config']:
        raise ValueError('Continuation model configuration mismatch')
    if any(checkpoint.get(k) is None for k in ('model', 'optimizer', 'scheduler', 'rng')):
        raise ValueError('Continuation requires complete model/optimizer/scheduler/RNG state')
    if 'scaler' not in checkpoint['extra']:
        raise ValueError('Continuation scaler state is missing')
    step = checkpoint.get('step')
    origin = contract['run_config']['scheduler']['origin_step']
    if type(step) is not int or not origin <= step <= contract['run_config']['steps']:
        raise ValueError('Invalid absolute continuation step')
    if state.get('sampler_step') != step or state.get('optimizer_updates') != step:
        raise ValueError('Absolute sampler/optimizer counters disagree')
    if state.get('phase_updates') != step-origin:
        raise ValueError('Phase update counter disagrees with absolute step')
    counts = state.get('content_tokens_by_modality', {})
    if set(counts) != set(contract['model_config']['vocabs']) or any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError('Invalid inherited token counters')
    if state.get('content_tokens') != sum(counts.values()):
        raise ValueError('Content token counters disagree')
    sch = checkpoint['scheduler']
    if sch.get('total_steps') != contract['run_config']['scheduler']['total_steps'] or sch.get('last_epoch') != step-origin:
        raise ValueError('Phase scheduler position mismatch')
    return state


def validate_parent(checkpoint):
    state = checkpoint.get('extra', {}).get('training_state', {})
    contract = state.get('contract')
    if not isinstance(contract, dict):
        raise ValueError('Parent has no complete training contract')
    if state.get('schema_version') == original.PROTOCOL_VERSION:
        original.validate_resume_payload(checkpoint, contract)
    elif state.get('schema_version') == PHASE_PROTOCOL:
        validate_phase(checkpoint, contract)
    else:
        raise ValueError('Unsupported parent protocol')
    if checkpoint['step'] != contract['run_config']['steps']:
        raise ValueError('Parent schedule must be complete; resume its existing phase first')
    return contract, state


def load_same_data(parent_contract):
    config = parent_contract['model_config']
    data = {}
    for modality, splits in parent_contract['data_fingerprints'].items():
        data[modality] = {}
        for split, expected in splits.items():
            if parent_contract['run_config']['data_format'] == 'mmap':
                path = expected['storage']['manifest']['path']
                rows = MMapTokenDataset(path, max_length=config['max_len'], vocab=config['vocabs'][modality])
                actual = rows.data_fingerprint
            else:
                path = Path(expected['path'])
                rows = original.load(modality, split, path.parent, config['max_len'], config['vocabs'][modality])
                actual = original.fingerprint(path)
            if actual != expected:
                raise ValueError(f'Parent data identity changed: {modality}/{split}')
            data[modality][split] = rows
    return data


def build_contract(parent, parent_identity, additional_steps, device):
    parent_contract, _ = validate_parent(parent)
    if type(additional_steps) is not int or additional_steps < 1:
        raise ValueError('Additional steps must be a positive integer')
    current_runtime = runtime(device)
    if current_runtime != parent_contract['runtime']:
        raise ValueError('Continuation runtime must match parent runtime')
    identities = {name: original.fingerprint(ROOT/name) for name in parent_contract['code_fingerprints']}
    if identities != parent_contract['code_fingerprints']:
        raise ValueError('Parent training/model code changed')
    identities['research/continue_v51_training.py'] = original.fingerprint(Path(__file__))
    run_config = copy.deepcopy(parent_contract['run_config'])
    run_config['steps'] = parent['step'] + additional_steps
    run_config['scheduler'] = {'name': 'OneCycleLR', 'total_steps': additional_steps+2,
                               'pct_start': max(0.05, 2/(additional_steps+2)), 'origin_step': parent['step']}
    return {'protocol_version': PHASE_PROTOCOL, 'model_config': parent_contract['model_config'],
            'run_config': run_config, 'data_fingerprints': parent_contract['data_fingerprints'],
            'code_fingerprints': identities, 'runtime': current_runtime,
            'continuation': {'parent_checkpoint': parent_identity, 'parent_step': parent['step'],
                             'new_learning_rate_cycle': True, 'same_OneCycle_recipe': True,
                             'model_and_AdamW_moments_inherited': True,
                             'RNG_and_absolute_sampler_position_inherited': True,
                             'optimizer_hyperparameters_follow_new_OneCycle': True,
                             'exact_resume_of_parent_schedule': False}}


def _run_locked(args, parent, parent_identity, device):
    contract = build_contract(parent, parent_identity, args.additional_steps, device)
    config, cfg = contract['run_config'], Config(**contract['model_config'])
    origin, final_step = parent['step'], config['steps']
    stop = args.stop_after if args.stop_after is not None else final_step
    if not origin < stop <= final_step:
        raise ValueError('Stop must be an absolute update after the parent and within this phase')
    data = load_same_data(contract)
    out = args.out
    if args.resume:
        manifest = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
        if manifest.get('contract') != contract:
            raise ValueError('Continuation manifest mismatch')
        checkpoint = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
        state = validate_phase(checkpoint, contract)
        if checkpoint['step'] >= stop:
            raise ValueError('Requested stop is not later than the saved phase checkpoint')
    else:
        state = parent['extra']['training_state']
        checkpoint = parent
    start = checkpoint['step']
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = config['fill_uninitialized_memory']
    torch.backends.cudnn.benchmark = False
    model = V51(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    schedule = config['scheduler']
    if args.resume:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config['lr'],
                                                        total_steps=schedule['total_steps'], pct_start=schedule['pct_start'])
        loaded = load_checkpoint(out/'last.pt', model, optimizer, scheduler, map_location='cpu')
    else:
        # Load original AdamW state BEFORE the explicit new schedule. The new
        # OneCycle changes scheduled lr/beta1, but preserves step/moment tensors.
        loaded = load_checkpoint(args.parent, model, optimizer, map_location='cpu')
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config['lr'],
                                                        total_steps=schedule['total_steps'], pct_start=schedule['pct_start'])
    scaler = torch.amp.GradScaler('cuda', enabled=False)  # Original supports fp32/bf16, not fp16.
    scaler.load_state_dict(loaded['extra']['scaler'])
    counters = copy.deepcopy(state['content_tokens_by_modality'])
    if not args.resume:
        manifest = {'contract': contract, 'data_rows': {m: {s: len(v) for s, v in splits.items()} for m, splits in data.items()},
                    'phase_initial_lr': scheduler.get_last_lr(),
                    'parent_last_lr': [p['lr'] for p in parent['optimizer']['param_groups']]}
        with (out/'run_manifest.json').open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
    mods = list(cfg.vocabs)
    active = config['active_languages']
    samplers = {m: original.EpochBatchSampler(data[m]['train'], config['bs'], config['seed']+mods.index(m)*1009) for m in active}

    def save(step, validation=None, initial=False):
        training_state = {'schema_version': PHASE_PROTOCOL, 'contract': contract, 'sampler_step': step,
                          'optimizer_updates': step, 'phase_updates': step-origin,
                          'content_tokens': sum(counters.values()), 'content_tokens_by_modality': counters.copy()}
        extra = {'config': config, 'training_state': training_state, 'scaler': scaler.state_dict(),
                 'content_tokens': sum(counters.values()), 'val': validation}
        save_checkpoint(out/('initial.pt' if initial else 'last.pt'), model, optimizer, scheduler, step=step, extra=extra)
        if initial:
            save_checkpoint(out/'last.pt', model, optimizer, scheduler, step=step, extra=extra)
        if step == final_step:
            save_checkpoint(out/'final.pt', model, optimizer, scheduler, step=step, extra=extra)

    if not args.resume:
        save(origin, initial=True)
    del loaded, checkpoint
    started = time.monotonic()
    with (out/'train.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps({'event': 'resume' if args.resume else 'new_OneCycle_phase',
                              'from_step': start, 'origin_step': origin, 'content_tokens': sum(counters.values())})+'\n')
        log.flush()
        for step in range(start+1, stop+1):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            terms, routes = {}, {}
            for mod_index, mod in enumerate(mods):
                if mod not in active:
                    continue
                seq = samplers[mod].get(step-1)
                ids, valid = original.pad(seq)
                counters[mod] += int(ids.ge(4).sum())
                rng = random.Random(config['seed']*100000+step*17+mod_index)
                pairs = [original.mk(row, rng) for row in ids]
                masked, labels = [torch.stack(values) for values in zip(*pairs)]
                ids, valid = ids.to(device), valid.to(device)
                masked, labels = masked.to(device), labels.to(device)
                route_rng = random.Random(config['seed']*100000+step*31+mod_index)
                shared_rows = torch.tensor([route_rng.random() < config['p'] for _ in seq], device=device)
                targets = ids[:, 1:]
                with original.autocast_context(device, config['precision']):
                    normal = model(mod, masked, ids[:, :-1], ~valid, 'normal')
                    shared_logits = None
                    if shared_rows.any():
                        shared_logits = model(mod, masked[shared_rows], ids[shared_rows, :-1], ~valid[shared_rows], 'shared')['logits']
                    normal_loss, shared_loss = original.routing_losses(normal['logits'], shared_logits, targets, shared_rows)
                    mlm_loss = original.masked_mlm_loss(normal['mlm'], labels)
                    loss = loss + normal_loss + original.SHARED_WEIGHT*shared_loss + original.MLM_WEIGHT*mlm_loss
                terms[mod] = {'normal': float(normal_loss.detach()), 'shared': float(shared_loss.detach()), 'mlm': float(mlm_loss.detach())}
                routes[mod] = {'shared_rows': int(shared_rows.sum()), 'normal_rows': int((~shared_rows).sum()),
                               'target_tokens': int(targets.ne(0).sum()), 'masked_tokens': int(labels.ne(-100).sum())}
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at absolute step {step}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % config['log_every'] == 0 or step == stop:
                record = {'event': 'train', 'step': step, 'resumed_from': start, 'origin_step': origin,
                          'phase_updates': step-origin, 'loss': float(loss.detach()), 'gn': float(grad_norm),
                          'content_tokens': sum(counters.values()), 'content_tokens_by_modality': counters.copy(),
                          'terms': terms, 'modes': routes, 'sec': time.monotonic()-started, 'lr': scheduler.get_last_lr()}
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record)+'\n'); log.flush()
            if step % config['save_every'] == 0 or step == stop:
                validation = {m: original.ev(model, data[m]['valid'], m, config['bs'], device, config['precision'], config['eval_limit'])
                              for m in active} if step % config['save_every'] == 0 else None
                save(step, validation)
    return {'step': stop, 'phase_updates': stop-origin, 'content_tokens': sum(counters.values()), 'out': str(out)}


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--additional-steps', type=int, required=True)
    ap.add_argument('--stop-after', type=int, help='Absolute update, not phase-local update')
    ap.add_argument('--resume', action='store_true')
    return ap


def run(args):
    args.parent, args.out = args.parent.resolve(), args.out.resolve()
    if args.out == args.parent.parent:
        raise ValueError('Continuation must use a distinct output directory')
    identity = original.fingerprint(args.parent)
    parent = torch.load(args.parent, map_location='cpu', weights_only=False)
    parent_contract, _ = validate_parent(parent)
    config = parent_contract['run_config']
    device = torch.device(config['device'])
    if config['precision'] not in ('fp32', 'bf16') or (device.type == 'cpu' and config['precision'] != 'fp32'):
        raise ValueError('Unsupported original precision/device combination')
    if device.type == 'cuda' and (not torch.cuda.is_available() or (config['precision'] == 'bf16' and not torch.cuda.is_bf16_supported())):
        raise ValueError('Parent CUDA runtime is unavailable')
    if args.resume:
        if not (args.out/'last.pt').is_file() or not (args.out/'run_manifest.json').is_file():
            raise ValueError('Resume requires an existing phase checkpoint and manifest')
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Refusing to overwrite a nonempty continuation directory')
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out/'.training.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    cuda_lock, cuda_owned = ROOT/'.cuda-training.lock', False
    previous_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        if device.type == 'cuda':
            with cuda_lock.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps({'pid': os.getpid(), 'out': str(args.out)}))
            cuda_owned = True
        # A copied archived checkpoint is required in production; this catches
        # a concurrent replacement between initial inspection and model load.
        if original.fingerprint(args.parent) != identity:
            raise ValueError('Parent checkpoint changed during phase preparation')
        return _run_locked(args, parent, identity, device)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = previous_fill
        if cuda_owned:
            cuda_lock.unlink()
        lock.unlink()


def main(argv=None):
    args = parser().parse_args(argv)
    print(json.dumps(run(args)))


if __name__ == '__main__':
    main()
