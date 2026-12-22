"""Build and verify the CUDA histograms used by the parallel BQSR trainer."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
from urllib.request import urlopen

SOURCE_SHA='de5ce3fa392bc2f38f551c1b755cab6029d2cc7916c41b5e8b1c5032b2b443fc'
GATK_SHA='63f0b0d7ed4ce61d8c61527f8af24a93ef7f16b355dff9334b37eff7a644f322'
UPSTREAM=('https://raw.githubusercontent.com/broadinstitute/gatk/'
          '1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/'
          'org/broadinstitute/hellbender/utils/recalibration/BaseRecalibrationEngine.java')
_ROOT=Path(__file__).resolve().parent
_TRAINER=_ROOT.parent/'_preprocessing_bqsr/assets/java/org/fnit/wgs/bqsr/parallel/ParallelFusedBqsrTrainer.java'

def _sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def _sources():
    return {p.name:_sha(p) for p in (_TRAINER,Path(__file__),_ROOT/'CudaBqsrBins.java',_ROOT/'KnownIntervals.java',_ROOT/'ParallelBam.java',_ROOT/'bins.cu')}

def _parallel_bam(src):
    # Direct traversal is enabled only by the validated native controller.
    def change(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError("Unexpected traversal source: "+a)
        src=src.replace(a,b)
    change('private final class Worker implements Runnable {',"""
    private ParallelBam parts;
    @Override public void traverse() {
        if(parts==null) {super.traverse();return;}
        try {
            for(Worker worker:workers) while(worker.thread.isAlive()) {
                worker.thread.join(500);checkFailure();
            }
        } catch(InterruptedException e) {
            Thread.currentThread().interrupt();throw new IllegalStateException(e);
        }
        checkFailure();
        for(Worker worker:workers) {
            ParallelBam.Counts z=worker.bamCounts;
            decoded+=z.decoded;eligible+=z.eligible;unmapped+=z.unmapped;secondary+=z.secondary;
            supplementary+=z.supplementary;duplicates+=z.duplicates;vendorFailed+=z.vendorFailed;
        }
        if(parts.finished.get()!=parts.edges.length-1 || decoded!=parts.expected || decoded!=parts.traversed.get())
            throw new IllegalStateException("BAM traversal totals differ from BAI");
    }

    private final class Worker implements Runnable {
        final ParallelBam.Counts bamCounts=new ParallelBam.Counts();
        final ReadFilter shardFilter;""")
    change('this.index=index;header=getHeaderForReads().clone();args=copyArguments(recalArgs);',
           'this.index=index;header=getHeaderForReads().clone();args=copyArguments(recalArgs);\n'
           '            shardFilter=parts==null?null:ParallelBam.filter(header);')
    change('featureManager=new FeatureManager(', 'featureManager=intervalIndex!=null?null:new FeatureManager(')
    change('featureManager.close();closedFeatureManager=true;', 'if(featureManager!=null)featureManager.close();closedFeatureManager=true;')
    change('reference=ReferenceDataSource.of(referenceArguments.getReferencePath());',"""
                reference=ReferenceDataSource.of(referenceArguments.getReferencePath());
                if(parts!=null) {
                    parts.process(bamCounts,shardFilter,intervalIndex,engine,reference,failure);
                    submittedCalls=bamCounts.eligible;
                    return;
                }""")
    change('FeatureContext featureContext=new FeatureContext(featureManager,job.originalInterval);',
           'FeatureContext featureContext=intervalIndex==null?new FeatureContext(featureManager,job.originalInterval):null;')
    change('if(trainingWorkers<1 || trainingWorkers>16',"""
        String parallel=System.getProperty("fudan.train.bam");
        if(parallel!=null) {
            if(!direct || intervalIndex==null) throw new IllegalArgumentException("Direct BAM and known site index required");
            trainingWorkers=Integer.parseInt(System.getProperty("fudan.train.lanes"));
            if(trainingWorkers<1 || trainingWorkers>64)throw new IllegalArgumentException("Invalid BAM reader count");
            queueCapacity=1;
            parts=new ParallelBam(parallel,trainingWorkers);
        }
        if(trainingWorkers<1 || trainingWorkers>(parts==null?16:64)""")
    change('for(Worker worker:workers)offer(worker,STOP);','if(parts==null)for(Worker worker:workers)offer(worker,STOP);')
    change('evidence.add("workers",counts);',"""evidence.add("workers",counts);
        if(parts!=null) {
            evidence.addProperty("parallel_bam_readers",trainingWorkers);
            evidence.addProperty("bam_chunks",parts.finished.get());
            evidence.addProperty("bam_index_records",parts.expected);
            evidence.addProperty("per_worker_queue_capacity",0);
            evidence.addProperty("maximum_queued_read_capacity",0);
            evidence.addProperty("eligible_dispatch_contiguous_chunk_size",0);
            evidence.addProperty("queued_interval_is_original_ReadWalker_FeatureContext_interval",false);
            evidence.addProperty("uses_initial_unclipped_read_interval_before_engine_transforms",true);
            evidence.addProperty("worker_FeatureManagers_constructed_sequentially_before_start",false);
        }""")
    return src

def build(train_dir, *, conda_prefix, cuda_prefix=None, engine_source=None):
    env=Path(conda_prefix).resolve(strict=True)
    toolkit=Path(cuda_prefix or env).resolve(strict=True)
    out=Path(train_dir).resolve()
    jar,=list((env/'share').glob('*/gatk-package-4.2.0.0-local.jar'))
    if _sha(jar)!=GATK_SHA:raise ValueError('Unexpected GATK jar')
    if engine_source:
        raw=Path(engine_source).read_bytes()
    else:
        with urlopen(UPSTREAM,timeout=60) as response:
            raw=response.read(23469)
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Unexpected GATK source')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    source=raw.decode('utf8')
    left=source.index('    private void updateRecalTablesForRead(')
    right=source.index('    private ReadTransformer makeReadTransform()',left)
    source=source[:left]+'''    // Modified in this build for unrounded CUDA histogram accumulation.
    private transient CudaBqsrBins gpu;
    private void updateRecalTablesForRead(final ReadRecalibrationInfo info) {
        if (finalized || recalArgs.enableBAQ || covariates.size()!=4 ||
            covariates.numberOfSpecialCovariates()!=2 || recalArgs.computeIndelBQSRTables)
            throw new IllegalStateException("CUDA BQSR requires the default substitution model");
        if (gpu==null) gpu=new CudaBqsrBins(recalTables);
        gpu.add(info,cachedEventTypes);
    }
''' +source[right:]
    label='public RecalibrationTables getRecalibrationTables() {'
    if source.count(label)!=1:raise RuntimeError('Unknown GATK interface')
    source=source.replace(label,label+'\n        if (gpu!=null) gpu.commit(recalTables);')
    source=source.replace('finalizeRecalibrationTables(recalTables);','finalizeRecalibrationTables(getRecalibrationTables());')
    (out/'BaseRecalibrationEngine.java').write_text(source)
    trainer=_TRAINER.read_text()
    marker='evidence.addProperty("GPU_work_started",false);'
    if trainer.count(marker)!=1:raise RuntimeError('Unexpected trainer evidence interface')
    trainer=trainer.replace(marker,
        'evidence.addProperty("GPU_work_started",new java.io.File(System.getProperty("fudan.train.report")).length()>0);')
    trainer=trainer.replace('original_GATK_parallel_training_and_all_records_replay_complete','cuda_histogram_parallel_training_and_all_records_replay_complete')
    marker='private final class Worker implements Runnable {'
    call='engine.processRead(job.read,reference,featureContext.getValues(knownSites));'
    if trainer.count(marker)!=1 or trainer.count(call)!=1:
        raise RuntimeError('BQSR worker interface changed')
    trainer=trainer.replace(marker, """
    private final KnownIntervals intervalIndex =
        System.getProperty("fudan.train.intervals")==null ? null : new KnownIntervals();
    """+marker)
    trainer=trainer.replace(call,"""
                    if(intervalIndex==null)engine.processRead(job.read,reference,featureContext.getValues(knownSites));
                    else engine.processRead(job.read,reference,intervalIndex.overlapping(job.originalInterval));""")
    trainer=trainer.replace('JsonObject evidence=new JsonObject();',
        'JsonObject evidence=new JsonObject(); evidence.addProperty("shared_interval_index",intervalIndex!=null);')
    # Direct mode trains from the pinned BWA/markdup BAM. No temporary
    # replay is emitted. The original parallel trainer remains available.
    for left,right in (
        ('private SAMFileGATKReadWriter replay;',
         'private final boolean direct=Boolean.getBoolean("fudan.train.direct");\n    private SAMFileGATKReadWriter replay;'),
        ('        replay=new SAMFileGATKReadWriter(', '        if(!direct) replay=new SAMFileGATKReadWriter('),
        ('        replay.addRead(read);decoded++;','        if(!direct) replay.addRead(read);decoded++;'),
        ('        replay.close();replay=null;\n','        if(!direct){replay.close();replay=null;}\n'),
        ('evidence.addProperty("status","cuda_histogram_parallel_training_and_all_records_replay_complete");',
         'evidence.addProperty("direct_bam",direct); evidence.addProperty("status",direct?'
         '"cuda_histogram_parallel_direct_bam_complete":"cuda_histogram_parallel_training_and_all_records_replay_complete");'),
        ('evidence.addProperty("temporary_BAM_compression",replayCompression);',
         'if(!direct)evidence.addProperty("temporary_BAM_compression",replayCompression);'),
        ('"writer_buffer_read_capacity",256', '"writer_buffer_read_capacity",direct?0:256'),
        ('"all_records_written_before_training_filter",true','"all_records_written_before_training_filter",!direct'),
        ('"writer_closed_and_flushed",true','"writer_closed_and_flushed",!direct'),
        ('"known_site_queries_in_workers_with_private_FeatureManager",true',
         '"known_site_queries_in_workers_with_private_FeatureManager",intervalIndex==null'),
    ):
        if trainer.count(left)!=1:raise RuntimeError("Unexpected trainer replay interface: "+left)
        trainer=trainer.replace(left,right)
    (out/_TRAINER.name).write_text(_parallel_bam(trainer))
    classes=out/'classes';classes.mkdir()
    envvars=dict(os.environ,PATH=f'{toolkit}/bin:{toolkit}/nvvm/bin:{env}/bin:/usr/bin:/bin',
                 JAVA_HOME=str(env),LD_LIBRARY_PATH=f'{toolkit}/lib:{env}/lib')
    def run(cmd):
        subprocess.run([str(x) for x in cmd],env=envvars,cwd=out,check=True,stdin=subprocess.DEVNULL)
    run([env/'bin/javac','-J-Xmx1g','-proc:none','-source','8','-target','8','-cp',jar,'-d',classes,
         out/'BaseRecalibrationEngine.java',_ROOT/'CudaBqsrBins.java',_ROOT/'KnownIntervals.java',_ROOT/'ParallelBam.java',out/_TRAINER.name])
    run([env/'bin/jar','cf',out/'bins.jar','-C',classes,'.'])
    cc=toolkit/'bin/x86_64-conda-linux-gnu-g++'
    ccopt=['-ccbin',cc] if cc.is_file() else []
    run([toolkit/'bin/nvcc','-O3','-std=c++17','--cudart=shared','--cudadevrt=none',
         '-Xcompiler=-fPIC','-shared','-arch=compute_80','-code=compute_80',*ccopt,
         '-I'+str(env/'include'),'-I'+str(env/'include/linux'),'-L'+str(toolkit/'lib'),
         _ROOT/'bins.cu','-o',out/'libbins.so'])
    receipt={'sources':_sources(),'conda':str(env),'toolkit':str(toolkit),'gatk_sha256':GATK_SHA,
             'engine_sha256':SOURCE_SHA,'sha256':{n:_sha(out/n) for n in ('libbins.so','bins.jar')}}
    (out/'assets.json').write_text(json.dumps(receipt,indent=2))
    return receipt

def verify(train_dir, prefix, toolkit):
    root=Path(train_dir).resolve(strict=True)
    data=json.loads((root/'assets.json').read_text())
    if (data['conda']!=str(Path(prefix).resolve()) or data['toolkit']!=str(Path(toolkit).resolve())
            or data['sources']!=_sources() or data['gatk_sha256']!=GATK_SHA
            or data['engine_sha256']!=SOURCE_SHA
            or data['sha256']!={n:_sha(root/n) for n in ('libbins.so','bins.jar')}):
        raise RuntimeError('Invalid BQSR histogram build')
    return [root/n for n in ('assets.json','libbins.so','bins.jar')]

def command(argv,train_dir,report,workers,device_bytes):
    root=Path(train_dir).resolve(strict=True)
    a=list(argv)
    cp=a.index('-cp')+1
    a[cp]=str(root/'bins.jar')+':'+a[cp]
    a[1:1]=['-Dfudan.train.library='+str(root/'libbins.so'),
            '-Dfudan.train.report='+str(report),'-Dfudan.train.bytes='+str(device_bytes//workers)]
    return a

def stats(report,uuid,workers,budget):
    rows=[json.loads(line) for line in Path(report).read_text().splitlines()]
    keys=('bases','errors','context','cycle','kernel_launches','bytes')
    if not 0<len(rows)<=workers:raise RuntimeError('Missing CUDA training evidence')
    for r in rows:
        if (r.get('uuid')!=uuid or any(type(r[k]) is not int or r[k]<0 for k in keys)
                or not r['kernel_launches'] or not r['bases'] or not 0<r['bytes']<=budget//workers
                or max(r['errors'],r['cycle'],r['context'])>r['bases']):
            raise RuntimeError('Inconsistent CUDA BQSR histogram receipt')
    return dict(provider='cuda_histograms',workers=len(rows),**{k:sum(r[k] for r in rows) for k in keys})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('conda-prefix','cuda-prefix','train-dir','engine-source'):
        p.add_argument('--'+k,required=k in ('conda-prefix','train-dir'))
    print(json.dumps(build(**vars(p.parse_args()))))
