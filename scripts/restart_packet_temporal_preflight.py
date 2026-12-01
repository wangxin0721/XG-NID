"""Preserve and restart the original CUDA equality failure before optimizer updates."""
import hashlib
import subprocess

import packet_temporal_experiment as experiment

raw, require, archive = experiment.raw, experiment.require, experiment.archive
FAILED_COMMIT = 'b6c726be42908a809d751d3a3679f1a3c93ae057'
LOCK_PATHS = ('protocol_lock.json', 'sources/protocol_lock.json', 'provenance.json', 'sources/seed42/provenance.json')
REPLACED_PATHS = (*LOCK_PATHS, 'failure.json')
SAVED_PATHS = (*REPLACED_PATHS, 'status.json', 'publication/training_exit.json',
               'coverage/train_receipt.json', 'coverage/val_receipt.json')


def verify_coverage_code(protocol):
    """Only carry coverage forward if graph parsing and segment mapping are unchanged."""
    hashes = protocol['source_files_canonical_sha256']
    for name in ('src/xgnid/packet_temporal_layout.py', 'scripts/run_packet_transition_readout.py',
                 'scripts/audit_packet_transitions.py'):
        contents = (raw.ROOT/name).read_bytes().replace(b'\r\n', b'\n')
        require(hashlib.sha256(contents).hexdigest() == hashes[name], 'Coverage source changed: '+name)
    name = 'scripts/packet_temporal_experiment.py'
    old = subprocess.check_output(['git', 'show', FAILED_COMMIT+':'+name], cwd=raw.ROOT)
    require(hashlib.sha256(old).hexdigest() == hashes[name], 'Historical coverage code differs')
    new = (raw.ROOT/name).read_bytes().replace(b'\r\n', b'\n')
    def topology_source(contents):
        return contents.split(b'\ndef topology(', 1)[1].split(b'\ndef read_rows(', 1)[0]
    require(topology_source(old) == topology_source(new), 'Temporal topology calculation changed')


def prepare_restart(output, settings, revision):
    """Keep graph coverage bytes and archive replaced metadata under the runner lock."""
    previous = output/'previous_attempts'/FAILED_COMMIT[:12]
    plan = previous/'restart.json'
    protocol_path = output/'protocol_lock.json'
    if not plan.exists():
        if not protocol_path.exists():
            return None
        protocol = raw.read(protocol_path)
        if protocol['code_commit'] != FAILED_COMMIT or revision == FAILED_COMMIT:
            return None
        failure = raw.read(output/'failure.json')
        require('wrapper_CUDA__equal' in failure['exception'] and 'cuda:0 and cpu' in failure['exception']
                and 'in make_models' in failure['traceback'], 'Previous attempt did not fail at the known equality check')
        require(raw.read(output/'status.json')['status'] == 'coverage'
                and raw.read(output/'publication/training_exit.json')['exit_code'] != 0,
                'Previous launcher has no failed preflight receipt')
        progress_files = ('recovery.pt', 'history.json', 'training_progress.json', 'server_probe.json',
                          'summary.json', 'final_verification.json', 'artifact_manifest.json', 'observations',
                          *experiment.ARMS)
        require(not any((output/name).exists() for name in progress_files),
                'Training or probe progress exists; retain original revision and output')
        require(protocol['settings'] == settings, 'Screen settings differ from the previous attempt')
        verify_coverage_code(protocol)
        binding = raw.read(output/'provenance.json')
        source_protocol = raw.read(output/'sources/protocol_lock.json')
        require(source_protocol['code_commit'] == FAILED_COMMIT
                and binding['temporal_protocol_sha256'] == archive.canonical_sha(protocol)
                and binding['protocol_sha256'] == protocol['source_protocol_sha256'] == archive.canonical_sha(source_protocol)
                and raw.read(output/'sources/seed42/provenance.json')
                    == {k: v for k, v in binding.items() if k != 'temporal_protocol_sha256'},
                'Old source and temporal locks disagree')
        for part in ('train', 'val'):
            coverage = output/'coverage'/(part+'.jsonl.gz')
            receipt = raw.read(output/'coverage'/(part+'_receipt.json'))
            expected = {'source': binding, 'cohort_sha256': binding['sample_identity_sha256'][part],
                        'shuffle_seed': settings['shuffle_seed']}
            require(receipt['binding'] == expected and receipt['sha256'] == raw.sha(coverage),
                    'Old coverage receipt or payload differs: '+part)
        for name in SAVED_PATHS:
            experiment.parent.sources.locked.atomic_bytes(previous/name, (output/name).read_bytes())
        raw.write(plan, {'old_code_commit': FAILED_COMMIT, 'new_code_commit': revision,
                         'previous_optimizer_updates': 0, 'retained_coverage': ['train', 'val']})
    require(raw.read(plan)['new_code_commit'] == revision, 'Use the same restart revision for this output')
    # The backup and restart record exist before retiring an active lock. Retrying
    # after interruption retires only old bytes, never a newly generated lock.
    for name in REPLACED_PATHS:
        active = output/name
        if active.exists() and active.read_bytes() == (previous/name).read_bytes():
            active.unlink()
    return raw.read(previous/'provenance.json')
