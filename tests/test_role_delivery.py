"""Failure ordering and inverse ownership for role delivery, without a cluster."""
import copy
import json
from pathlib import Path
import tempfile
import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

from scripts.cicd import roles_deploy
from scripts.cicd.role_manifests import ANNOTATION, CONTRACT, SLOTS
from scripts.cicd.roles_deploy import RolesDelivery, validate_delivery
from scripts.cicd.release import canonical,digest
from scripts.cicd import cd_state
from tests.test_cd_control import MemoryAPI,transaction


class DeliveryOrdering(unittest.TestCase):
    def operator(self,directory):
        op=object.__new__(RolesDelivery)
        op.path=Path(directory)/'receipt.json'; op.private_path=Path(directory)/'private'/'inverse.json'
        op.state={'commit':'a'*40,'patched':[],'guard_held':False}; op.inverses=[]
        return op

    def test_phase_history_records_transitions_once_and_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            with patch('scripts.cicd.roles_deploy.now',return_value='2026-11-10T00:00:00Z'):
                op.save(phase='plan');op.save(completed=False)
                self.assertEqual(len(op.state['phase_history']),1)
                for index in range(40):op.save(phase='phase-'+str(index))
            history=json.loads(op.path.read_text())['phase_history']
            self.assertEqual(len(history),32)
            self.assertEqual(history[-1],{'phase':'phase-39','at':'2026-11-10T00:00:00Z'})

    def test_private_inverse_is_written_before_mutation_but_never_in_public_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            before={'replicas':2,'private_reference':'only-private-file'}
            op.get=Mock(return_value={'metadata':{'uid':'u','resourceVersion':'v'},'spec':before})
            def mutation(*args,**kwargs):
                if kwargs.get('dry'):
                    self.assertFalse(op.private_path.exists())
                    return {'spec':{'replicas':0}}
                self.assertTrue(op.private_path.exists())
                self.assertNotIn('only-private-file',op.path.read_text())
                return {}
            op.patch=Mock(side_effect=mutation)
            op.change('deployment','api',{'replicas':0})
            self.assertEqual(json.loads(op.private_path.read_text())[0]['before'],before)
            self.assertEqual(op.state['patched'],['api'])

    @unittest.skipUnless(hasattr(os,'geteuid') and os.geteuid(),'needs a folder that this user cannot write')
    def test_a_read_only_kubeconfig_folder_moves_the_inverse_to_the_home_of_the_runner(self):
        # Release 188 stopped here: the container of the Linux runner mounts that folder read-only.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);access=root/'access';access.mkdir();kubeconfig=access/'kubeconfig.json'
            kubeconfig.write_text('{}');access.chmod(0o500)
            (root/'binding.json').write_text(json.dumps({'runtime_contract':CONTRACT,'deployments':{role:'same' for role in SLOTS}}))
            rendered={'spec':{'template':{'metadata':{'annotations':{ANNOTATION:'same'}}}}}
            def engine():
                with patch.multiple(roles_deploy,verify=Mock(return_value={'schema':'traffic-release/v2','release_id':'r'}),
                                    validate_delivery=Mock(return_value={'api':{'image':'i'}}),
                                    contract=Mock(),render=Mock(return_value=rendered)), \
                     patch.object(Path,'home',return_value=root/'home'):
                    return RolesDelivery(Mock(),root,root/'binding.json',root/'receipt.json',commit='a'*40,kubeconfig=kubeconfig)
            op=engine()
            op.get=Mock(return_value={'metadata':{'uid':'u','resourceVersion':'v'},'spec':{'replicas':0}})
            op.patch=Mock(return_value={'spec':{'replicas':2}})
            op.change('deployment','api-next',{'replicas':2})
            self.assertEqual([p.name for p in access.iterdir()],['kubeconfig.json'])
            self.assertEqual([p.name for p in (root/'home/role-transactions').iterdir()],['receipt.json'])
            # Verify and Rollback run in new processes and must find the same record.
            self.assertEqual(engine().inverses,op.inverses)
            access.chmod(0o700)

    def test_an_operating_system_error_is_named_without_its_path(self):
        said=roles_deploy.public_reason(OSError(30,'Read-only file system','/run/private/role-transactions'))
        self.assertEqual(said,os.strerror(30))
        self.assertEqual(roles_deploy.public_reason(OSError('no number')),'Details omitted.')
        self.assertEqual(roles_deploy.public_reason(KeyError('private')),'Details omitted.')
        self.assertEqual(roles_deploy.public_reason(RuntimeError('our own sentence')),'our own sentence')

    def test_server_defaulted_spec_is_recorded_and_can_be_rolled_back(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            before={'replicas':0,'template':{'spec':{'volumes':[]}}}
            submitted={'replicas':1,'template':{'spec':{'volumes':[{'name':'source','configMap':{'name':'new'}}]}}}
            admitted=copy.deepcopy(submitted)
            admitted['template']['spec']['volumes'][0]['configMap']['defaultMode']=420
            current={'metadata':{'uid':'u','resourceVersion':'v'},'spec':before}
            op.get=Mock(side_effect=lambda *args:copy.deepcopy(current))
            def patch_resource(kind,value,operations,**kwargs):
                self.assertEqual(value['metadata'],current['metadata'])
                spec=copy.deepcopy(operations[0]['value'])
                if spec==submitted:spec=copy.deepcopy(admitted)
                if not kwargs.get('dry'):
                    self.assertTrue(op.private_path.exists())
                    current['spec']=spec
                return {'spec':spec}
            op.patch=Mock(side_effect=patch_resource)
            op.cluster=Mock();op.pause=Mock();op.resource_proof=Mock();op.wait_retired=Mock()
            op.state.update(dag_was_paused=False,drift_was_paused=False)
            op.change('deployment','airflow-scheduler',submitted)
            self.assertEqual(op.inverses[0]['after'],digest(canonical(admitted)))
            self.assertEqual(current['spec'],admitted)
            op.rollback()
            self.assertEqual(current['spec'],before)
            self.assertTrue(op.state['rolled_back'])

    def test_server_rejection_cannot_create_an_inverse_or_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            op.get=Mock(return_value={'metadata':{'uid':'u','resourceVersion':'v'},'spec':{'replicas':0}})
            op.patch=Mock(side_effect=RuntimeError('Server validation failed'))
            with self.assertRaises(RuntimeError):op.change('deployment','api',{'replicas':2})
            self.assertFalse(op.private_path.exists());self.assertEqual(op.inverses,[])
            self.assertEqual(op.patch.call_args.kwargs,{'dry':True})

    def test_remote_probe_failure_is_preserved_without_private_error_details(self):
        from scripts.cicd.role_probe import run_check,ProbeFailure
        with patch('scripts.cicd.role_probe.check',side_effect=ProbeFailure('model-quality',503)):
            result=run_check('http://internal/api/v1')
        self.assertEqual(result,{'probe_failed':True,'errors':1,'error_type':'ProbeFailure','endpoint':'model-quality','http_status':503})
        with patch('scripts.cicd.role_probe.check',side_effect=RuntimeError('private-token-response-body')):
            generic=run_check('http://internal/api/v1')
        self.assertNotIn('private',json.dumps(generic))
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            with self.assertRaisesRegex(RuntimeError,'model-quality'):
                op.require_probe(result,'api-preview')
            self.assertEqual(op.state['probe_failure']['http_status'],503)

    def test_full_business_check_uses_the_observer_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.api=Mock();op.cluster=Mock()
            lock=op.probe_lock()
            def check(*args):
                self.assertTrue(lock.locked())
                return {'read_only':True,'requests':14,'errors':0}
            op.cluster.remote.side_effect=check
            op.business('api-preview')
            self.assertFalse(lock.locked())

    def test_light_check_asks_every_region_for_a_forecast_but_no_quality_report(self):
        from scripts.cicd import role_probe
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.api=Mock();op.cluster=Mock()
            op.cluster.remote.return_value={'read_only':True,'requests':7,'errors':0}
            op.business('api-preview',light=False);op.business()
            full,light=[call.args[1] for call in op.cluster.remote.call_args_list]
            self.assertTrue(full.endswith("print(json.dumps(run_check('http://api-preview:8000/api/v1')))"))
            self.assertTrue(light.endswith("print(json.dumps(run_check('http://traffic-api:8000/api/v1',light=True,patience=90)))"))
            self.assertEqual([proof['light'] for proof in op.state['business_proofs']],[False,True])
        client=Mock(headers={});client.get.return_value=Mock(status_code=200)
        session=MagicMock();session.__enter__.return_value=client
        db=MagicMock();db.__enter__.return_value.scalars.return_value=[Mock(id='one'),Mock(id='two')]
        def ask(**options):
            client.get.reset_mock()
            with patch('requests.Session',return_value=session),patch('backend.app.db.session.SessionLocal',return_value=db),\
                    patch.object(role_probe,'probe_token',return_value='t'):
                role_probe.check('http://internal/api/v1',**options)
            return [(call.args[0].split('/api/v1')[1],call.kwargs['timeout'][1]) for call in client.get.call_args_list]
        self.assertEqual(ask(light=True,patience=90),[(path,90) for path in (
            '/admin/regions','/admin/training-monitor/capabilities','/regions/one/prediction-window','/regions/two/prediction-window')])
        self.assertEqual({seconds for _,seconds in ask(light=True)},{10})
        paths=ask();self.assertEqual(len(paths),10);self.assertEqual({seconds for _,seconds in paths},{90})
        self.assertIn('/admin/regions/two/model-quality?hours=24',[path for path,_ in paths])

    def test_only_copies_that_nobody_uses_get_the_full_check(self):
        # A copy in use refuses a Model Quality report while it is busy (503). That failed the healthy release of 25/12/2026.
        for target,warmed in (('api-next',[(('api-next',),{})]),('api',[])):   # new API copies; API unchanged, so preview is in use
          with self.subTest(target=target),tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            op.plan=Mock(return_value={'idle':{'active':0,'running':0,'paused':False,'drift_paused':False},'active':'api','target':target,
                'changes':{},'airflow_changed':True,'originals':{},'targets':{'api':target,'tree':'train-tree','neural':'train-neural'}})
            for name in ('pause','api','start_guard','health','route','endpoints','peer','public_health','monitor_start','monitor_check','monitor_stop',
                         'airflow','retire_api','wait_retired','retire_workers','release_guard','resource_proof','business','warm_preview'):
                setattr(op,name,Mock())
            op.remote=Mock(return_value={'active':0,'running':0});op.local_work=Mock(return_value=0)
            op.verify=Mock(side_effect=lambda:op.business() and None)
            with patch('scripts.cicd.roles_deploy.time.sleep'):
                op.apply()
            self.assertTrue(op.state['completed'])
            self.assertEqual([(call.args,call.kwargs) for call in op.business.call_args_list],
                             [((),{}),(('api-preview',),{}),((),{}),((),{})])   # all light
            self.assertEqual([(call.args,call.kwargs) for call in op.warm_preview.call_args_list],warmed)
            op.business.reset_mock(return_value=True,side_effect=True)

    def test_every_new_copy_gets_the_full_check_before_viewers_arrive(self):
        # Through the Service one of the two copies answered; the other met its first viewers cold (5 s, 25/12/2026).
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.api=Mock();op.cluster=MagicMock()
            op.cluster.remote.return_value={'read_only':True,'requests':22,'errors':0}
            pods=[{'metadata':{'name':n},'status':{'podIP':ip}} for n,ip in (('one','10.0.0.1'),('two','10.0.0.2'))]
            with patch('scripts.cicd.roles_deploy.ready_pods',return_value=pods):
                op.warm_preview('api-next')
            for call,ip in zip(op.cluster.remote.call_args_list,('10.0.0.1','10.0.0.2'),strict=True):
                self.assertTrue(call.args[1].endswith("print(json.dumps(run_check('http://"+ip+":8000/api/v1')))"))
            self.assertEqual([(p['target'],p['light']) for p in op.state['business_proofs']],[('api-preview-1',False),('api-preview-2',False)])
            with patch('scripts.cicd.roles_deploy.ready_pods',return_value=pods[:1]),self.assertRaisesRegex(RuntimeError,'replica count'):
                op.warm_preview('api-next')

    def test_checks_run_beside_the_guard_and_not_in_a_copy_that_serves_viewers(self):
        env=[{'name':'AIRFLOW_API_URL','value':'http://airflow'},{'name':'AWS_ACCESS_KEY_ID','valueFrom':{'secretKeyRef':{'name':'s','key':'k'}}}]
        nodes={'requiredDuringSchedulingIgnoredDuringExecution':{'nodeSelectorTerms':['api-nodes']}}
        api={'metadata':{'name':'api'},'spec':{'template':{'spec':{'affinity':{'nodeAffinity':nodes,'podAntiAffinity':{'x':1}},
             'containers':[{'name':'api','image':'registry/api@sha256:1','env':env,'envFrom':[{'configMapRef':{'name':'c'}}]}]}}}}
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.release={'release_id':'r'*12};op.images={'sync':{'image':'registry/sync@sha256:2'}}
            op.api=Mock(return_value=api);op.guard_status=Mock(return_value={'state':'held'});op.cluster=Mock()
            op.cluster.call.side_effect=lambda *args,**options:{'items':[{'metadata':{'name':'guard-pod'},'status':{'phase':'Running'}}]}
            op.run_check('before');op.cluster.remote.assert_called_once_with(api,'before')     # no guard yet
            op.start_guard()
            job=next(c for c in op.cluster.call.call_args_list if c.args[0]=='create').kwargs['value']
            pod=job['spec']['template']['spec'];checks,=pod['initContainers']
            self.assertEqual(checks['restartPolicy'],'Always')      # native sidecar: it cannot keep the Job from completing
            self.assertIn('SIGTERM',' '.join(checks['command']))    # and it ends at once, inside the 20 s given to the release
            self.assertEqual(pod['terminationGracePeriodSeconds'],5)
            self.assertEqual((checks['image'],checks['env']),('registry/api@sha256:1',env))
            self.assertEqual(pod['affinity'],{'nodeAffinity':nodes})     # nodes that hold the image; not the anti-affinity of the API
            self.assertEqual([c['name'] for c in pod['containers']],['guard'])
            op.cluster.remote.reset_mock();op.cluster.call.reset_mock()
            op.run_check('during')
            op.cluster.remote.assert_not_called()
            self.assertEqual(op.cluster.call.call_args.args,('exec','guard-pod','-c','checks','--','python','-B','-c','during'))
            op.cluster.call.side_effect=None;op.cluster.call.return_value={'paused':False}
            op.remote=Mock(return_value={'paused':False})
            op.pause(False);op.remote.assert_not_called();self.assertIn('checks',op.cluster.call.call_args.args)
            op.save(phase='rollback')      # undoing a release must not need this container
            op.pause(False);op.remote.assert_called_once()
            op.save(phase='retire',guard_held=False)
            op.run_check('after');op.cluster.remote.assert_called_once_with(api,'after')

    def link_error(self,category='connection',operation='exec'):
        from scripts.cicd.deploy import ClusterOperationError
        return ClusterOperationError((operation,'pod-name'),category,1)

    def interrupted_rollback(self,directory,answers):
        """One Service to undo; `answers` decides what each patch does: an error, or 'lost' (applied, answer lost)."""
        op=self.operator(directory);before={'selector':{'app':'api'}};live={'metadata':{'uid':'u','name':'traffic-api'},'spec':{'selector':{'app':'api-next'}}}
        op.inverses=[{'kind':'service','name':'traffic-api','uid':'u','before':before,'after':digest(canonical(live['spec']))}]
        op.state.update(dag_was_paused=False,drift_was_paused=False)
        op.cluster=Mock();op.get=Mock(side_effect=lambda *args:copy.deepcopy(live));op.pause=Mock();op.resource_proof=Mock()
        def patch_once(kind,value,operations):
            answer=answers.pop(0) if answers else None
            if answer in (None,'lost'):live['spec']=before
            if answer is not None:raise self.link_error() if answer=='lost' else answer
        op.patch=Mock(side_effect=patch_once)
        return op,live

    def test_rollback_waits_out_a_lost_link_and_never_repeats_a_change_that_was_made(self):
        for answers,patches in (([self.link_error(),self.link_error('timeout')],3),(['lost'],1)):
            with self.subTest(patches=patches),tempfile.TemporaryDirectory() as directory,patch('scripts.cicd.roles_deploy.time.sleep') as sleep:
                op,live=self.interrupted_rollback(directory,answers)
                op.rollback()
                self.assertEqual(live['spec'],{'selector':{'app':'api'}});self.assertEqual(op.patch.call_count,patches)
                self.assertTrue(op.state['rolled_back']);self.assertFalse(op.state['recovery_required'])
                self.assertEqual(len(op.state['rollback_retries']),sleep.call_count)

    def test_rollback_repeats_other_steps_but_not_a_refusal_or_a_slow_rollout(self):
        with tempfile.TemporaryDirectory() as directory,patch('scripts.cicd.roles_deploy.time.sleep') as sleep:
            op=self.operator(directory);op.cluster=Mock();call=op.cluster.call
            call.side_effect=[self.link_error(),self.link_error('exec_transport'),'done']
            op.undo_all=Mock(side_effect=lambda:self.assertEqual(op.cluster.call('exec','p'),'done'))
            op.rollback();self.assertEqual(call.call_count,3);self.assertIs(op.cluster.call,call)
            self.assertEqual([entry.args[0] for entry in sleep.call_args_list],[5,15])
            for error in (self.link_error('forbidden'),self.link_error('remote_exit'),self.link_error('process_timeout','rollout')):
                call.reset_mock();call.side_effect=[error,'done']
                op.undo_all=Mock(side_effect=lambda:op.cluster.call('exec','p'))
                with self.assertRaises(RuntimeError):op.rollback()
                self.assertEqual(call.call_count,1);self.assertIs(op.cluster.call,call)
            call.reset_mock();call.side_effect=self.link_error()
            with self.assertRaises(RuntimeError):op.rollback()
            self.assertEqual(call.call_count,4)

    def test_rollback_stops_when_someone_else_changed_the_object_during_the_outage(self):
        with tempfile.TemporaryDirectory() as directory,patch('scripts.cicd.roles_deploy.time.sleep') as sleep:
            op,live=self.interrupted_rollback(directory,[self.link_error()])
            sleep.side_effect=lambda seconds:live.update(spec={'selector':{'app':'other'}})
            with self.assertRaisesRegex(RuntimeError,'External resource drift'):op.rollback()
            self.assertEqual(op.patch.call_count,1)

    def test_a_failed_rollback_leaves_its_reason_in_the_receipt_and_the_report(self):
        from scripts.cicd import diagnostics
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.path=Path(directory)/('delivery-'+'a'*40+'-7-1.json')
            op.plan=Mock(return_value={'idle':{'active':0,'running':0,'paused':False,'drift_paused':False},'changes':{'api':{}},'active':'api','target':'api-next'})
            op.pause=Mock(side_effect=RuntimeError('Release stopped'));op.monitor_stop=Mock();op.cluster=Mock()
            op.rollback=Mock(side_effect=self.link_error())
            with self.assertRaisesRegex(RuntimeError,'Release stopped'):op.apply()
            self.assertTrue(op.state['recovery_required']);self.assertEqual(op.state['rollback_failure']['category'],'connection')
            text=diagnostics.report(directory,'a'*40,'7','1','failure')
            self.assertIn('Recovery stopped because',text if isinstance(text,str) else chr(10).join(text))

    def test_everything_that_reads_the_secret_also_gets_the_object_store_keys(self):
        # Production mode refuses the default AWS_* values, which a container that
        # only receives MINIO_ROOT_* would report. It then never starts (25/12/2026).
        root=Path(__file__).resolve().parents[1]/'deployment'/'rke2'/'roles'
        for role in ('api','tree','neural'):
            pod=json.loads((root/(role+'.json')).read_text(encoding='utf-8'))['spec']['template']['spec']
            for item in pod.get('initContainers',[])+pod['containers']:
                if not any(source.get('secretRef',{}).get('name')=='traffic-secrets' for source in item.get('envFrom',[])):
                    continue
                keys={entry['name']:entry.get('valueFrom',{}).get('secretKeyRef',{}).get('key') for entry in item.get('env',[])}
                self.assertEqual((keys.get('AWS_ACCESS_KEY_ID'),keys.get('AWS_SECRET_ACCESS_KEY')),
                                 ('MINIO_ROOT_USER','MINIO_ROOT_PASSWORD'),role+'/'+item['name'])

    def test_rollback_does_not_overwrite_external_resource_change(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            op.inverses=[{'kind':'deployment','name':'api','uid':'u','before':{'replicas':0},'after':digest(canonical({'replicas':2}))}]
            op.get=Mock(return_value={'metadata':{'uid':'u'},'spec':{'replicas':3}})
            op.patch=Mock();op.cluster=Mock()
            with self.assertRaisesRegex(RuntimeError,'External resource drift'):
                op.rollback()
            op.patch.assert_not_called()

    def test_rollback_restores_route_then_drains_exposed_candidate_before_scale_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);events=[]
            resources={
                ('deployment','api'):{'metadata':{'uid':'old','name':'api'},'spec':{'replicas':0,'selector':{'matchLabels':{'app':'api'}}}},
                ('deployment','api-next'):{'metadata':{'uid':'new','name':'api-next'},'spec':{'replicas':2}},
                ('service','traffic-api'):{'metadata':{'uid':'svc','name':'traffic-api'},'spec':{'selector':{'app':'api-next'}}}}
            for kind,name,before in [('deployment','api-next',{'replicas':0}),
                                     ('service','traffic-api',{'selector':{'app':'api'}}),
                                     ('deployment','api',{'replicas':2,'selector':{'matchLabels':{'app':'api'}}})]:
                current=resources[kind,name]
                op.inverses.append({'kind':kind,'name':name,'uid':current['metadata']['uid'],
                                    'before':before,'after':digest(canonical(current['spec']))})
            op.state.update(active_before='api',dag_was_paused=False,drift_was_paused=False)
            op.get=Mock(side_effect=lambda kind,name:copy.deepcopy(resources[kind,name]))
            op.cluster=Mock();op.cluster.deployment.side_effect=lambda name:copy.deepcopy(resources['deployment',name])
            op.cluster.call.return_value={'items':[]}
            def apply_inverse(kind,value,operations):
                name=value['metadata']['name'];events.append(('patch',name))
                resources[kind,name]['spec']=copy.deepcopy(operations[0]['value'])
            op.patch=Mock(side_effect=apply_inverse)
            op.drain_managed=Mock(side_effect=lambda name,**kwargs:events.append(('drain',name)))
            op.wait_retired=Mock(side_effect=lambda name:events.append(('retired',name)))
            op.pause=Mock(side_effect=lambda *args,**kwargs:events.append(('pause',None)))
            op.resource_proof=Mock()
            op.rollback()
            op.drain_managed.assert_called_once_with('api-next',scale=False)
            self.assertLess(events.index(('patch','traffic-api')),events.index(('drain','api-next')))
            self.assertLess(events.index(('drain','api-next')),events.index(('patch','api-next')))
            self.assertLess(events.index(('retired','api-next')),events.index(('pause',None)))
            self.assertTrue(op.state['rolled_back'])

    def test_replaced_workers_stop_together_and_both_are_awaited(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);events=[];replicas={'tree':1,'neural':1,'neural-next':0}
            op.cluster=Mock();op.cluster.deployment.side_effect=lambda name:{'spec':{'replicas':replicas[name]}}
            op.scale=Mock(side_effect=lambda name,count:events.append(('scale',name,count)))
            op.wait_retired=Mock(side_effect=lambda name:events.append(('retired',name)))
            op.retire_workers({'originals':{'tree':'tree','neural':'neural'},'targets':{'tree':'tree-next','neural':'neural-next'}})
            self.assertEqual(events,[('scale','tree',0),('scale','neural',0),('retired','tree'),('retired','neural')])
            events.clear()  # A kept worker and an already stopped one are left alone.
            op.retire_workers({'originals':{'tree':'tree','neural':'neural-next'},'targets':{'tree':'tree','neural':'neural'}})
            self.assertEqual(events,[])

    def test_a_worker_that_does_not_stop_fails_the_release(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory);op.cluster=Mock();op.scale=Mock()
            op.cluster.deployment.return_value={'spec':{'replicas':1}}
            op.wait_retired=Mock(side_effect=[None,RuntimeError('Retired cohort has not finished graceful shutdown')])
            with self.assertRaisesRegex(RuntimeError,'graceful shutdown'):
                op.retire_workers({'originals':{'tree':'tree','neural':'neural'},'targets':{'tree':'tree-next','neural':'neural-next'}})
            self.assertEqual(op.scale.call_count,2)

    def test_busy_training_defers_before_pause_or_cluster_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            op.plan=Mock(return_value={'idle':{'active':1,'running':0},'changes':{'api':{}}})
            op.verify=Mock(side_effect=RuntimeError('Old version'))
            op.pause=Mock(); op.change=Mock()
            with patch.dict('os.environ',{'CI_RUN_ID':'123'}):
                op.apply()
            self.assertTrue(op.state['deferred']); self.assertFalse(op.state.get('started',False))
            self.assertEqual(op.state['retry_ci_run_id'],'123')
            op.pause.assert_not_called(); op.change.assert_not_called()

    def test_preview_failure_rolls_back_before_any_public_route_change(self):
        with tempfile.TemporaryDirectory() as directory:
            op=self.operator(directory)
            plan={'idle':{'active':0,'running':0,'paused':False,'drift_paused':False},'active':'traffic-api','target':'api','changes':{'api':{}},'targets':{'api':'api','tree':'train-tree','neural':'train-neural'}}
            op.plan=Mock(return_value=plan); op.verify=Mock(side_effect=RuntimeError('Old'))
            op.pause=Mock(); op.cluster=Mock(); op.remote=Mock(return_value={'active':0,'running':0})
            op.api=Mock(); op.start_guard=Mock(); op.change=Mock(); op.health=Mock(); op.endpoints=Mock()
            op.route=Mock(); op.business=Mock(); op.warm_preview=Mock(side_effect=RuntimeError('Preview failed')); op.rollback=Mock()
            op.monitor_start=Mock(); op.monitor_stop=Mock()
            op.restore_preflight=Mock()  # Budget ordering is exercised separately with the actual candidate source.
            op.public_health=Mock()
            with self.assertRaisesRegex(RuntimeError,'Preview failed'):
                op.apply()
            self.assertEqual(op.route.call_args_list[0].args,('api-preview','api'))
            self.assertEqual(op.route.call_count,1)
            op.rollback.assert_called_once()

    def test_wrong_role_digest_binding_is_rejected(self):
        release={'commit':'a'*40,'release_id':'b'*64,'roles':{r:{'source_id':r} for r in ('api','tree','neural','sync')}}
        images={r:{'role':r,'source_id':r,'commit':'a'*40,'image':'ghcr.io/test/image@sha256:'+'c'*64} for r in release['roles']}
        value={'schema':'traffic-delivery/v2','commit':release['commit'],'release_id':release['release_id'],'images':images,'image':images['api']['image']}
        self.assertEqual(set(validate_delivery(release,value)),set(images))
        images['tree']['source_id']='wrong'
        with self.assertRaises(ValueError):
            validate_delivery(release,value)

    def test_public_probe_requires_https_api_url_without_embedded_credentials(self):
        op=object.__new__(RolesDelivery)
        for value in ('http://api.example/api/v1','https://user:secret@api.example/api/v1','https://api.example/not-api'):
            with patch.dict(os.environ,{'PUBLIC_API_BASE_URL':value}):
                with self.assertRaises(ValueError): op.public_base()
        with patch.dict(os.environ,{'PUBLIC_API_BASE_URL':'https://api.example/api/v1'}):
            self.assertEqual(op.public_base(),'https://api.example/api/v1')


class DeferredPolicy(unittest.TestCase):
    def test_cli_deferral_works_without_repository_pythonpath_and_with_missing_pending_file(self):
        item=transaction(mode='auto'); state=cd_state.initial(); state.update(mode='auto',active=item)
        receipt={'commit':item['commit'],'guard_held':False,'recovery_required':False,'preflight_only':True,
                 'started':False,'patched':[],'completed':False,'deferred':True,'retry_ci_run_id':'123'}
        with tempfile.TemporaryDirectory() as directory:
            name='delivery-'+item['commit']+'-'+item['run_id']+'-1.json'
            (Path(directory)/name).write_text(json.dumps(receipt))
            script=Path(__file__).resolve().parents[1]/'scripts/cicd/cd_state.py'
            wrapper='''import base64,json,runpy,sys,urllib.request,urllib.error
from unittest.mock import patch
state=STATE
pending=None
class Response:
 def __init__(self,value): self.value=value
 def __enter__(self): return self
 def __exit__(self,*args): pass
 def read(self,*args): return json.dumps(self.value).encode()
def request(req,**kwargs):
 global state,pending
 is_pending='cd-pending.json' in req.full_url
 if req.get_method()=='GET':
  value=pending if is_pending else state
  if value is None: raise urllib.error.HTTPError(req.full_url,404,'missing',{},None)
  return Response({'type':'file','sha':'1'*40,'encoding':'base64','content':base64.b64encode(json.dumps(value).encode()).decode()})
 body=json.loads(req.data);value=json.loads(base64.b64decode(body['content']))
 if is_pending: pending=value
 else: state=value
 return Response({})
sys.argv=[SCRIPT,'finish','--receipt-directory',DIRECTORY]
with patch.object(urllib.request,'urlopen',request):
 try: runpy.run_path(SCRIPT,run_name='__main__')
 except SystemExit as e:
  assert e.code==0,e.code
assert state['active'] is None and not state['blocked'] and state['last_success'] is None
assert pending['ci_run_id']=='123'
'''.replace('STATE',repr(state)).replace('SCRIPT',repr(str(script))).replace('DIRECTORY',repr(directory))
            env={**os.environ,'GH_TOKEN':'offline','GITHUB_REPOSITORY':'owner/repo','GITHUB_RUN_ID':item['run_id'],
                 'GITHUB_RUN_ATTEMPT':'1','EXPECTED_COMMIT':item['commit'],'CI_NUMBER':'1','DELIVERY_MODE':'auto',
                 'CONTROL_EPOCH':'0','DELIVERY_RESULT':'success','DELIVERY_BEGAN':'true'}
            env.pop('GITHUB_OUTPUT',None); env.pop('GITHUB_STEP_SUMMARY',None)
            result=subprocess.run([sys.executable,'-I','-B','-c',wrapper],env=env,cwd=directory,capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_safe_deferral_releases_ownership_without_success_or_failure_latch(self):
        state=cd_state.initial(); state['mode']='auto'
        api=MemoryAPI(state); store=cd_state.Store(api); item=transaction(mode='auto')
        cd_state.begin(store,item)
        receipt={'commit':item['commit'],'guard_held':False,'recovery_required':False,'preflight_only':True,
                 'started':False,'patched':[],'completed':False,'deferred':True,'retry_ci_run_id':'123'}
        with patch('scripts.cicd.cd_pending.save') as pending:
            result=cd_state.finish(store,item,'success',receipt,began=True)
        self.assertIn('deferred',result['outcome'])
        self.assertFalse(api.state['blocked']); self.assertIsNone(api.state['active']); self.assertIsNone(api.state['last_success'])
        self.assertEqual(pending.call_args.args[1]['ci_run_id'],'123')

    def test_deferred_flag_cannot_hide_a_partially_mutated_delivery(self):
        state=cd_state.initial(); state['mode']='auto'
        api=MemoryAPI(state); store=cd_state.Store(api); item=transaction(mode='auto')
        cd_state.begin(store,item)
        receipt={'commit':item['commit'],'guard_held':False,'recovery_required':False,'preflight_only':False,
                 'started':True,'patched':['api'],'completed':False,'deferred':True,'retry_ci_run_id':'123'}
        with patch('scripts.cicd.cd_pending.save') as pending:
            result=cd_state.finish(store,item,'success',receipt,began=True)
        self.assertEqual(result['outcome'],'failed'); self.assertTrue(api.state['blocked'])
        pending.assert_not_called()


class RestoreSafety(unittest.TestCase):
    def test_restore_rejects_parent_escape_before_fetch(self):
        from backend.app.services.restore_cache import restore
        client=Mock(); client.get_paginator.return_value.paginate.return_value=[{'Contents':[{'Key':'models/../outside','Size':1}]}]
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ',{'TRAFFIC_API_RUNTIME_BUCKET':'fixture'}), \
                patch('backend.app.services.region_cleanup_uploader.get_upload_client',return_value=client):
            with self.assertRaisesRegex(RuntimeError,'Unsafe artifact'):
                restore(Path(directory))
        client.get_object.assert_not_called()

    def test_size_mismatch_never_replaces_acknowledged_cache_file(self):
        import io
        from backend.app.services.restore_cache import restore
        client=Mock(); client.get_paginator.return_value.paginate.return_value=[{'Contents':[{'Key':'models/m','Size':2}]}]
        client.get_object.return_value={'Body':io.BytesIO(b'oversized')}
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ',{'TRAFFIC_API_RUNTIME_BUCKET':'fixture'}), \
                patch('backend.app.services.region_cleanup_uploader.get_upload_client',return_value=client):
            path=Path(directory)/'models/m'; path.parent.mkdir(); path.write_bytes(b'original')
            with self.assertRaisesRegex(RuntimeError,'exceeded its listed size'):
                restore(Path(directory))
            self.assertEqual(path.read_bytes(),b'original')
            self.assertFalse(path.with_name('m.restore.tmp').exists())


if __name__=='__main__':
    unittest.main()
