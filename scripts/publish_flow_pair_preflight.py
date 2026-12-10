"""Publish only the pairing preflight, recompute, and verify both Git snapshots."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from flow_pair_preflight import OUT, snapshot, require
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment


def main(repo,code,rev,output_name=OUT,runner='flow_pair_preflight.py'):
    output=repo/'outputs'/output_name
    receipts=output/'publication'
    receipts.mkdir(exist_ok=True)
    env=os.environ.copy()
    env['PATH']=lfs_environment(repo)['PATH']
    remote=subprocess.check_output(['git','remote','get-url','origin'],cwd=repo,text=True).strip()
    commit=publish_snapshot(code,repo,receipts,env,remote,'snapshot',output_name=output_name)
    files=['pairs.jsonl.gz','reuse.jsonl.gz','summary.json','report.md','audit.json']
    view=snapshot(repo,'origin',commit,output_name,files)
    with tempfile.TemporaryDirectory(dir=repo/'tmp') as tmp:
        subprocess.run([sys.executable,'-B',str(code/'scripts'/runner),
                        '--repo',str(repo),'--out',tmp],check=True,env=env)
        for name in files:
            require(view.data(name)==(Path(tmp)/name).read_bytes(),'Git replay mismatch: '+name)
    receipt={'passed':True,'source_commit':rev,'result_commit':commit,
             'recomputed_files':files,'model_updates':0,'validation_reads':0,'test_reads':0}
    name='publication/github_audit.json'
    payload=(json.dumps(receipt,indent=2)+'\n').encode()
    (output/name).write_bytes(payload)
    final=publish_snapshot(code,repo,receipts,env,remote,'receipt',output_name=output_name)
    view=snapshot(repo,'origin',final,output_name,[*files,name])
    require(view.data(name)==payload and all(hashlib.sha256(view.data(n)).hexdigest()==
            hashlib.sha256((output/n).read_bytes()).hexdigest() for n in files),'Final Git snapshot differs')
    print('Verified GitHub result commit:',final)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
