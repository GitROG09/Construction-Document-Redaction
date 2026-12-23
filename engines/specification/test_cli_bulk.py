"""Offline regression checks for single-file and bulk redaction CLI routing."""
import csv
import importlib
import json
import logging
import multiprocessing
import unittest
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pymupdf
import yaml
from click.testing import CliRunner

from spec_redaction.cli import cli
from spec_redaction.cli import _initialize_batch_worker as _default_worker_initializer
from spec_redaction.concurrency import atomic_write_text, wait_for_api_retry
from spec_redaction.detection.lexicon import LearnedLexicon
from spec_redaction.llm.client import LLMClient
from spec_redaction.llm.hardening import DiskCache
from spec_redaction.models.enums import EntityType
from spec_redaction.pipeline import run_pipeline as _real_run_pipeline
from spec_redaction.pseudonymize.mapper import Pseudonymizer

_worker_runtime = None


class _OfflineLLMClient:
    def __init__(self, settings):
        self.deployment_name = 'offline'
        self.api_version = 'offline'

    def reset_usage(self):
        pass

    def usage_snapshot(self):
        return {
            'input_tokens': 0, 'output_tokens': 0, 'cached_input_tokens': 0,
            'api_calls': 0, 'missing_usage_responses': 0,
        }

    def call_with_retries(self, *args, **kwargs):
        raise AssertionError('Offline test must not make LLM requests')


def _offline_worker_initializer(state_lock, log_queue, verbose, api_retry_until, *, runtime):
    global _worker_runtime
    _worker_runtime = runtime
    _default_worker_initializer(state_lock, log_queue, verbose, api_retry_until)
    importlib.import_module('spec_redaction.pipeline').LLMClient = _OfflineLLMClient
    importlib.import_module('spec_redaction.cli').run_pipeline = _offline_run_pipeline


def _offline_run_pipeline(input_pdf, output_pdf, mode, config_dir, verbose, use_cache):
    runtime = _worker_runtime
    name = Path(input_pdf).name
    number = int(Path(input_pdf).stem.split('_')[-1])
    mapping = Pseudonymizer(mapping_file_path=runtime['mapping'])
    lexicon = LearnedLexicon(runtime['lexicon'])
    with runtime['guard']:
        runtime['active'].value += 1
        runtime['peak'].value = max(runtime['peak'].value, runtime['active'].value)
    runtime['events'].put(('start', name))
    try:
        if number < runtime['first_wave']:
            runtime['barrier'].wait(timeout=45)
            if number == 0 and runtime['total'] > runtime['first_wave']:
                if not runtime['next_started'].wait(timeout=45):
                    raise RuntimeError('Queued PDF did not start while the first PDF was running')
        else:
            runtime['next_started'].set()
        if name == runtime['fail_name']:
            raise RuntimeError('simulated worker failure')

        mapping.get_pseudonym('Shared Supply LLC', EntityType.NAMED_SUPPLIER)
        mapping.get_pseudonym(f'Unique Supply {number}', EntityType.NAMED_SUPPLIER)
        for text in ('Shared Supply LLC', f'Unique Supply {number}'):
            lexicon.record_decision(
                text, 'named_supplier', 'pseudonymize', source='llm',
                document_text=f'Shared Supply LLC\nUnique Supply {number}', document_id=input_pdf,
            )
        DiskCache(runtime['cache'], enabled=use_cache).put('shared', {'worker': name})
        logging.getLogger('spec_redaction.pipeline').info('Offline worker processing %s', name)
        return _real_run_pipeline(
            input_pdf, output_pdf, mode=mode, config_dir=config_dir,
            verbose=verbose, use_cache=use_cache,
        )
    finally:
        runtime['events'].put(('end', name))
        with runtime['guard']:
            runtime['active'].value -= 1


class UsageAccountingTests(unittest.TestCase):
    def test_batch_preserves_early_failure_diagnostics(self):
        from spec_redaction.cli import _process_batch_pdf

        failure = {
            'success': False, 'errors': ['Visual identity review incomplete'],
            'failed_stage': 'visual_identity', 'outcome': 'failed_before_output_creation',
            'failure_report_path': 'reports/runs/input_failure_example.json',
            'failure_report_error': None,
        }
        with patch('spec_redaction.cli.run_pipeline', return_value=failure):
            result = _process_batch_pdf(Path('input.pdf'), Path('output.pdf'),
                                       'autonomous', 'configs', False, True, 1, 1)
        self.assertFalse(result['success'])
        for field in ('failed_stage', 'outcome', 'failure_report_path', 'failure_report_error'):
            self.assertEqual(result[field], failure[field])

    def test_checkpoints_update_one_row_and_preserve_legacy_records(self):
        from spec_redaction.llm.costing import UsageCostLedger

        with TemporaryDirectory() as directory:
            ledger_path = Path(directory) / 'usage.csv'
            ledger_path.write_text('run_id,timestamp_utc,total_cost,success\nold,2020,1.25,True\n', encoding='utf-8')
            ledger = UsageCostLedger(str(ledger_path), {'input_per_1m_tokens': 2.5, 'output_per_1m_tokens': 10})
            record = dict(input_pdf=str(Path(directory) / 'missing.pdf'), mode='autonomous',
                          operation='process_document', deployment='offline', api_version='test',
                          success=False, run_id='new')
            usage = dict(input_tokens=100, output_tokens=20, cached_input_tokens=0,
                         api_calls=1, missing_usage_responses=0, api_attempts=2, unreported_api_calls=1)
            ledger.append_run(**record, usage=usage, status='in_progress')
            ledger.append_run(**record, usage=usage, status='interrupted')
            with ledger_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['total_cost'], '1.25')
            self.assertEqual(rows[1]['status'], 'interrupted')
            self.assertEqual(rows[1]['usage_complete'], 'False')
            self.assertEqual(rows[1]['total_cost'], '0.00045')
            self.assertNotIn(b'\r\r\n', ledger_path.read_bytes())

    def test_api_checkpoints_capture_attempt_and_reported_usage_before_parsing(self):
        client = LLMClient.__new__(LLMClient)
        client.reset_usage()
        client.deployment_name = 'offline'
        client.max_tokens = 100
        client.temperature = 0
        client.client = MagicMock()
        client.client.chat.completions.create.return_value = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
            choices=[SimpleNamespace(message=SimpleNamespace(content='invalid JSON'))],
        )
        snapshots = []
        client.usage_callback = lambda: snapshots.append(client.usage_snapshot())
        client._make_api_call('test', {})
        self.assertEqual(snapshots[0]['unreported_api_calls'], 1)
        self.assertEqual(snapshots[1]['input_tokens'], 100)
        self.assertEqual(snapshots[1]['unreported_api_calls'], 0)
        client.client.chat.completions.create.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            client._make_api_call('test', {})
        self.assertEqual(snapshots[-1]['api_attempts'], 2)
        self.assertEqual(snapshots[-1]['unreported_api_calls'], 1)

    def test_pipeline_failures_and_interruptions_keep_accrued_usage(self):
        from spec_redaction.pipeline import RedactionPipeline
        from spec_redaction.llm.costing import UsageCostLedger

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            source.touch()
            ledger = UsageCostLedger(str(Path(directory) / 'usage.csv'), {})
            for mode in ('autonomous', 'hitl'):
                for failure in (None, RuntimeError('failed'), KeyboardInterrupt()):
                    pipeline = RedactionPipeline.__new__(RedactionPipeline)
                    pipeline.llm_client = _OfflineLLMClient({})
                    pipeline.usage_ledger = ledger
                    pipeline.settings_config = {'paths': {'reports_dir': str(Path(directory) / 'reports')}}
                    pipeline._run_preflight = MagicMock(return_value={})
                    def ingest(_path):
                        pipeline.llm_client.usage_snapshot = lambda: dict(
                            input_tokens=100, output_tokens=20, cached_input_tokens=0,
                            api_calls=1, missing_usage_responses=0)
                        pipeline.llm_client.usage_callback()
                        if failure is not None:
                            raise failure
                        return {'success': False}
                    pipeline._run_ingestion = ingest
                    if isinstance(failure, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            pipeline.process_document(str(source), str(source), mode=mode)
                    else:
                        pipeline.process_document(str(source), str(source), mode=mode)
            with ledger.csv_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual([row['status'] for row in rows], ['failed', 'failed', 'interrupted'] * 2)
            self.assertTrue(all(row['input_tokens'] == '100' and row['success'] == 'False' for row in rows))


    def test_quarantined_pipeline_keeps_usage_and_outcome(self):
        from spec_redaction.pipeline import RedactionPipeline
        from spec_redaction.llm.costing import UsageCostLedger
        from spec_redaction.models.document import Document, Span

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            source.touch()
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.llm_client = _OfflineLLMClient({})
            pipeline.llm_client.usage_snapshot = lambda: dict(input_tokens=100, output_tokens=20,
                cached_input_tokens=0, api_calls=1, missing_usage_responses=0)
            pipeline.usage_ledger = UsageCostLedger(str(Path(directory) / 'usage.csv'), {})
            pipeline.settings_config = {
                'detection': {'rule_first_enabled': True},
                'paths': {'reports_dir': str(Path(directory) / 'reports')},
            }
            pipeline.policy_engine = MagicMock()
            pipeline.rule_detector = MagicMock()
            pipeline._run_preflight = MagicMock(return_value={})
            document = Document(filename=source.name, page_count=1, spans=[
                Span(text='Specification', start_char=0, end_char=13,
                     page_number=1, bbox=[10, 10, 120, 20]),
            ])
            pipeline._run_ingestion = MagicMock(return_value={'success': True, 'document': document})
            pipeline._run_detection = MagicMock(return_value={'success': True, 'findings': []})
            pipeline._run_policy_application = MagicMock(return_value={'success': True, 'combined_findings': []})
            pipeline._run_clustering = MagicMock(return_value={'success': True, 'clusters': []})
            pipeline._run_review_and_decision = MagicMock(return_value={'success': True, 'decisions': []})
            pipeline._run_application = MagicMock(return_value={'success': True})
            pipeline._run_verification = MagicMock(return_value={'success': False, 'issues': ['residual identity']})
            pipeline._run_autonomous_repair = MagicMock(return_value=dict(
                clusters=[], decisions=[], application={'success': True},
                verification={'success': False, 'issues': ['residual identity']}, attempts=[]))
            pipeline._quarantine_output = MagicMock(return_value=str(Path(directory) / 'quarantine.pdf'))
            with patch('spec_redaction.pipeline.prepare_release_report', return_value='report.json'):
                result = pipeline.process_document(str(source), str(Path(directory) / 'out.pdf'), mode='autonomous')
            self.assertFalse(result['success'])
            self.assertEqual(result['llm_usage_record']['status'], 'quarantined')
            self.assertEqual(result['llm_usage_record']['input_tokens'], 100)
            self.assertIn('Verification failed', result['llm_usage_record']['error'])

    def test_hitl_preparation_and_each_finalization_are_counted_once(self):
        from spec_redaction.pipeline import RedactionPipeline
        from spec_redaction.llm.costing import UsageCostLedger
        from spec_redaction.review.session import ReviewSession

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            source.touch()
            output = Path(directory) / 'out.pdf'
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.llm_client = _OfflineLLMClient({})
            pipeline.llm_client.usage_snapshot = lambda: dict(input_tokens=100, output_tokens=20,
                cached_input_tokens=0, api_calls=1, missing_usage_responses=0)
            pipeline.usage_ledger = UsageCostLedger(str(Path(directory) / 'usage.csv'), {})
            pipeline.settings_config = {
                'detection': {},
                'paths': {'reports_dir': str(Path(directory) / 'reports')},
            }
            preparation = {'success': True, 'pending_review': True}
            record = pipeline._begin_usage_tracking(str(source), 'hitl', 'process_document', preparation)
            session = ReviewSession.create(Path(directory) / 'session', input_path=str(source), output_path=str(output))
            session.save_clusters([])
            session.save_llm_usage(pipeline.llm_client.usage_snapshot(), 'offline', 'offline', run_id=record['run_id'])
            pipeline._finish_usage_tracking(record, preparation)
            pipeline._run_application = MagicMock(return_value={'success': False, 'error': 'application failed'})
            first = pipeline.finalize_session(str(session.directory), defer_cost_recording=True)
            self.assertFalse(first['success'])
            self.assertEqual(first['llm_usage_record']['status'], 'failed')
            output.touch()
            output.write_bytes(b'fixture')
            pipeline._run_application.return_value = {'success': True}
            pipeline._run_verification = MagicMock(return_value={'success': True})
            second = pipeline.finalize_session(str(session.directory), defer_cost_recording=True)
            self.assertTrue(second['success'])
            pipeline.usage_ledger.append_run(**second['llm_cost_record'])
            with pipeline.usage_ledger.csv_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['status'] for row in rows], ['pending_review', 'failed', 'completed'])
            self.assertEqual(sum(int(row['input_tokens']) for row in rows), 300)

    def test_report_summarizes_failed_and_incomplete_rows_and_legacy_statuses(self):
        import importlib.util
        import sys

        specification = importlib.util.spec_from_file_location('usage_report', Path(__file__).parent / 'llm_costing/report.py')
        report = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(report)
        with TemporaryDirectory() as directory:
            ledger = Path(directory) / 'usage.csv'
            ledger.write_text(
                'file_name,input_tokens,output_tokens,total_cost,currency,success,status,usage_complete,unreported_api_calls\n'
                'legacy.pdf,10,2,0.1,USD,True,,True,\n'
                'failed.pdf,100,20,0.2,USD,False,quarantined,True,0\n'
                'stopped.pdf,30,4,0.3,USD,False,in_progress,False,1\n', encoding='utf-8')
            output = StringIO()
            with patch.object(sys, 'argv', ['report.py', '--csv', str(ledger)]), patch('sys.stdout', output):
                self.assertEqual(report.main(), 0)
            text = output.getvalue()
            self.assertIn('Input tokens: 140', text)
            self.assertIn('Recorded cost (USD): 0.6', text)
            self.assertIn('quarantined=1', text)
            self.assertIn('completed=1', text)
            self.assertIn('>=0.3', text)
            self.assertIn('no usage response', text)
            self.assertIn('stopped without cleanup', text)

    def test_legacy_hitl_preparation_is_recovered_once_across_failed_finalizations(self):
        from spec_redaction.pipeline import RedactionPipeline
        from spec_redaction.llm.costing import UsageCostLedger
        from spec_redaction.review.session import ReviewSession

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            source.touch()
            session = ReviewSession.create(Path(directory) / 'session', input_path=str(source), output_path='out.pdf')
            session.save_clusters([])
            session.save_llm_usage(dict(input_tokens=100, output_tokens=20, cached_input_tokens=0,
                                       api_calls=1, missing_usage_responses=0), 'old-deployment', 'old-version')
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.llm_client = _OfflineLLMClient({})
            pipeline.usage_ledger = UsageCostLedger(str(Path(directory) / 'usage.csv'), {})
            pipeline.settings_config = {'paths': {'reports_dir': str(Path(directory) / 'reports')}}
            pipeline._run_application = MagicMock(return_value={'success': False, 'error': 'failed'})
            pipeline.finalize_session(str(session.directory))
            pipeline.finalize_session(str(session.directory))
            with pipeline.usage_ledger.csv_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(sum(int(row['input_tokens']) for row in rows), 100)
            preparation = [row for row in rows if row['operation'] == 'hitl_preparation']
            self.assertEqual(len(preparation), 1)
            self.assertEqual(preparation[0]['deployment'], 'old-deployment')
            self.assertTrue(session.load_metadata()['llm_usage_run_id'])

    def test_force_stopped_process_preserves_last_request_checkpoint(self):
        import subprocess
        import sys

        script = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from spec_redaction.llm.client import LLMClient
from spec_redaction.llm.costing import UsageCostLedger
from spec_redaction.pipeline import RedactionPipeline
root = Path(sys.argv[1])
pipeline = RedactionPipeline.__new__(RedactionPipeline)
client = LLMClient.__new__(LLMClient)
client.deployment_name = 'offline'
client.api_version = 'test'
client.max_tokens = 100
client.temperature = 0
client.client = MagicMock()
client.client.chat.completions.create.return_value = SimpleNamespace(
    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
    choices=[SimpleNamespace(message=SimpleNamespace(content='{}'))])
pipeline.llm_client = client
pipeline.usage_ledger = UsageCostLedger(str(root / 'usage.csv'), {})
pipeline._begin_usage_tracking(str(root / 'source.pdf'), 'autonomous', 'process_document', {'success': False})
client._make_api_call('test', {})
client.client.chat.completions.create.side_effect = lambda **kwargs: os._exit(7)
client._make_api_call('test', {})
"""
        with TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c', script, directory], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 7, result.stderr)
            with (Path(directory) / 'usage.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['status'], 'in_progress')
            self.assertEqual(rows[0]['input_tokens'], '100')
            self.assertEqual(rows[0]['api_attempts'], '2')
            self.assertEqual(rows[0]['unreported_api_calls'], '1')
            self.assertEqual(rows[0]['usage_complete'], 'False')

    def test_independent_processes_preserve_each_others_checkpoints(self):
        import subprocess
        import sys

        script = """
import sys
from spec_redaction.llm.costing import UsageCostLedger
ledger = UsageCostLedger(sys.argv[1], {})
for index in range(5):
    for tokens in (0, 100):
        ledger.append_run(input_pdf='source.pdf', mode='autonomous', operation='process_document',
            deployment='offline', api_version='test', success=tokens == 100,
            run_id=sys.argv[2] + str(index), usage=dict(input_tokens=tokens, output_tokens=0,
                cached_input_tokens=0, api_calls=0, missing_usage_responses=0))
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'usage.csv'
            processes = [subprocess.Popen([sys.executable, '-c', script, str(path), str(number)],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                         for number in range(3)]
            try:
                for process in processes:
                    _output, error = process.communicate(timeout=45)
                    self.assertEqual(process.returncode, 0, error)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
            with path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 15)
            self.assertEqual(len({row['run_id'] for row in rows}), 15)
            self.assertTrue(all(row['input_tokens'] == '100' for row in rows))


class BulkRedactionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input_dir = self.root / 'input'
        self.input_dir.mkdir()
        self.output_dir = self.root / 'new' / 'output'
        self.config_dir = self.root / 'configs'
        self.config_dir.mkdir()
        self.runner = CliRunner()
        self.args = [
            'redact', str(self.input_dir), str(self.output_dir),
            '--mode', 'autonomous', '--config-dir', str(self.config_dir),
        ]
        self.addCleanup(logging.getLogger().setLevel, logging.getLogger().level)

    def test_bulk_sorts_pdfs_and_preserves_options(self):
        for name in ('zeta.pdf', 'alpha.pdf', 'notes.txt'):
            (self.input_dir / name).touch()
        nested = self.input_dir / 'nested'
        nested.mkdir()
        (nested / 'nested.pdf').touch()

        with patch('spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
            result = self.runner.invoke(cli, self.args + ['--verbose', '--no-cache'])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(self.output_dir.is_dir())
        self.assertEqual(pipeline.call_args_list, [
            call(
                input_pdf=str(self.input_dir / name),
                output_pdf=str(self.output_dir / f'{Path(name).stem}_redacted.pdf'),
                mode='autonomous', config_dir=str(self.config_dir),
                verbose=True, use_cache=False,
            )
            for name in ('alpha.pdf', 'zeta.pdf')
        ])

    def test_single_pdf_keeps_exact_output_path(self):
        source = self.input_dir / 'alpha.pdf'
        source.touch()
        destination = self.root / 'custom_name.pdf'
        args = self.args.copy()
        args[1:3] = [str(source), str(destination)]

        with patch('spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
            result = self.runner.invoke(cli, args)

        self.assertEqual(result.exit_code, 0, result.output)
        pipeline.assert_called_once_with(
            input_pdf=str(source), output_pdf=str(destination),
            mode='autonomous', config_dir=str(self.config_dir),
            verbose=False, use_cache=True,
        )

    def test_blackout_option_reaches_single_pdf_pipeline(self):
        source = self.input_dir / 'alpha.pdf'
        source.touch()
        args = self.args.copy()
        args[1:3] = [str(source), str(self.root / 'blackout.pdf')]
        with patch('spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
            result = self.runner.invoke(cli, args + ['--redact', 'blackout'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(pipeline.call_args.kwargs['redaction_style'], 'blackout')

    def test_visual_llm_is_off_by_default_and_explicitly_selectable(self):
        source = self.input_dir / 'alpha.pdf'
        source.touch()
        args = self.args.copy()
        args[1:3] = [str(source), str(self.root / 'selected.pdf')]
        for options, enabled in (([], False), (['--visual_LLM', 'off'], False),
                                 (['--visual_LLM', 'on'], True), (['--visual-llm', 'on'], True)):
            with self.subTest(options=options), patch(
                    'spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
                result = self.runner.invoke(cli, args + options)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(pipeline.call_args.kwargs.get('visual_llm', False), enabled)
        with patch('spec_redaction.cli.run_pipeline') as pipeline:
            result = self.runner.invoke(cli, args + ['--visual_LLM', 'maybe'])
            self.assertEqual(result.exit_code, 2, result.output)
            pipeline.assert_not_called()

    def test_visual_llm_reaches_directory_batch_and_parallel_workers(self):
        for name in ('alpha.pdf', 'beta.pdf'):
            (self.input_dir / name).touch()
        for command in ('redact', 'batch'):
            args = self.args.copy()
            args[0] = command
            with self.subTest(command=command), patch(
                    'spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
                result = self.runner.invoke(cli, args + ['--visual_LLM', 'on'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(pipeline.call_count, 2)
                self.assertTrue(all(item.kwargs['visual_llm'] for item in pipeline.call_args_list))
            with patch('spec_redaction.cli._parallel_batch_results', side_effect=lambda jobs, workers, verbose:
                       ((job[0], {'success': True}) for job in jobs)) as scheduler:
                result = self.runner.invoke(cli, args + ['--visual_LLM', 'on', '--workers', '2',
                                                         '--redact', 'blackout'])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertTrue(all(job[-1] is True and job[-2] == 'blackout'
                                    for job in scheduler.call_args.args[0]))

    def test_pipeline_wrapper_defaults_off_even_with_visual_config(self):
        for options, enabled in (({}, False), ({'visual_llm': False}, False), ({'visual_llm': True}, True)):
            with self.subTest(options=options), patch('spec_redaction.pipeline.RedactionPipeline') as constructor:
                pipeline = constructor.return_value
                pipeline.settings_config = {'detection': {'visual_identity_enabled': True}}
                pipeline.process_document.return_value = {'success': True}
                result = _real_run_pipeline('source.pdf', 'output.pdf', mode='autonomous', **options)
                self.assertTrue(result['success'])
                self.assertIs(pipeline.settings_config['detection']['visual_identity_enabled'], enabled)

    def test_blackout_option_reaches_bulk_pipeline(self):
        (self.input_dir / 'alpha.pdf').touch()
        for command in ('redact', 'batch'):
            args = self.args.copy()
            args[0] = command
            with patch('spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
                result = self.runner.invoke(cli, args + ['--redact', 'blackout'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(pipeline.call_args.kwargs['redaction_style'], 'blackout')

    def test_blackout_option_reaches_parallel_batch_jobs(self):
        for name in ('alpha.pdf', 'beta.pdf'):
            (self.input_dir / name).touch()

        def complete_jobs(jobs, workers, verbose):
            return ((job[0], {'success': True}) for job in jobs)

        with patch('spec_redaction.cli._parallel_batch_results', side_effect=complete_jobs) as scheduler:
            result = self.runner.invoke(cli, self.args + ['--redact', 'blackout', '--workers', '2'])
        self.assertEqual(result.exit_code, 0, result.output)
        jobs, workers, verbose = scheduler.call_args.args
        self.assertEqual(workers, 2)
        self.assertTrue(all(job[-1] == 'blackout' for job in jobs))

    def test_blackout_option_rejects_hitl_before_processing(self):
        (self.input_dir / 'alpha.pdf').touch()
        args = self.args.copy()
        args[4] = 'hitl'
        for command in ('redact', 'batch'):
            args[0] = command
            with patch('spec_redaction.cli.run_pipeline') as pipeline:
                result = self.runner.invoke(cli, args + ['--redact', 'blackout'])
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertIn('autonomous', result.output)
            pipeline.assert_not_called()

    def test_workers_are_forwarded_for_all_seven_jobs(self):
        for number in range(7):
            (self.input_dir / f'file_{number:02d}.pdf').touch()

        def complete_jobs(jobs, workers, verbose):
            return ((job[0], {'success': True}) for job in jobs)

        for command in ('redact', 'batch'):
            args = self.args.copy()
            args[0] = command
            with patch('spec_redaction.cli._parallel_batch_results', side_effect=complete_jobs) as scheduler:
                result = self.runner.invoke(cli, args + ['--workers', '4', '--verbose', '--no-cache'])
            self.assertEqual(result.exit_code, 0, result.output)
            jobs, workers, verbose = scheduler.call_args.args
            self.assertEqual(len(jobs), 7)
            self.assertEqual(workers, 4)
            self.assertTrue(verbose)
            self.assertEqual([job[-2] for job in jobs], list(range(1, 8)))
            self.assertTrue(all(job[2] == 'autonomous' and job[5] and job[-1] == 7 for job in jobs))

    def test_invalid_worker_counts_are_rejected(self):
        with patch('spec_redaction.cli.run_pipeline') as pipeline:
            for workers in ('0', '-1', '62', 'invalid'):
                result = self.runner.invoke(cli, self.args + ['--workers', workers])
                self.assertEqual(result.exit_code, 2, result.output)
            pipeline.assert_not_called()

    def test_single_pdf_is_not_split_with_multiple_workers(self):
        source = self.input_dir / 'alpha.pdf'
        source.touch()
        args = self.args.copy()
        args[1] = str(source)
        args[2] = str(self.root / 'single.pdf')
        with patch('spec_redaction.cli.run_pipeline', return_value={'success': True}) as pipeline:
            result = self.runner.invoke(cli, args + ['--workers', '5'])
        self.assertEqual(result.exit_code, 0, result.output)
        pipeline.assert_called_once()
        self.assertEqual(pipeline.call_args.kwargs['input_pdf'], str(source))

    def test_bulk_continues_after_exceptions_and_failed_results(self):
        for name in ('alpha.pdf', 'beta.pdf', 'gamma.pdf'):
            (self.input_dir / name).touch()
        results = [
            RuntimeError('simulated exception'),
            {'success': False, 'errors': ['simulated rejection']},
            {'success': True},
        ]

        with patch('spec_redaction.cli.run_pipeline', side_effect=results) as pipeline:
            result = self.runner.invoke(cli, self.args)

        self.assertEqual(result.exit_code, 1)
        self.assertEqual(pipeline.call_count, 3)
        self.assertIn('failed for 2 of 3 files', result.output)

    def test_bulk_logs_identify_each_file_and_restore_formatting(self):
        for name in ('alpha 100%.pdf', 'beta.pdf'):
            (self.input_dir / name).touch()
        output = StringIO()
        handler = logging.StreamHandler(output)
        formatter = logging.Formatter('%(levelname)s - %(name)s - %(message)s')
        handler.setFormatter(formatter)
        logging.getLogger().addHandler(handler)
        self.addCleanup(logging.getLogger().removeHandler, handler)

        def process_pdf(**kwargs):
            logging.getLogger('spec_redaction.pipeline').info('Extracting %d pages', 3)
            logging.getLogger('httpx').info('HTTP request completed')
            if Path(kwargs['input_pdf']).name == 'alpha 100%.pdf':
                raise RuntimeError('simulated exception')
            return {'success': True}

        with patch('spec_redaction.cli.run_pipeline', side_effect=process_pdf):
            result = self.runner.invoke(cli, self.args)

        self.assertEqual(result.exit_code, 1)
        messages = output.getvalue().splitlines()
        pipeline_messages = [line for line in messages if 'Extracting 3 pages' in line]
        request_messages = [line for line in messages if 'HTTP request completed' in line]
        for lines in (pipeline_messages, request_messages):
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith('[1/2: alpha 100%.pdf] INFO - '))
            self.assertTrue(lines[1].startswith('[2/2: beta.pdf] INFO - '))
        failure = next(line for line in messages if 'Unhandled failure' in line)
        self.assertTrue(failure.startswith('[1/2: alpha 100%.pdf] ERROR - '))
        summary = next(line for line in messages if 'Batch redaction complete:' in line)
        self.assertTrue(summary.startswith('INFO - '))
        self.assertIs(handler.formatter, formatter)

    def test_empty_pdf_folder_does_not_call_pipeline(self):
        (self.input_dir / 'notes.txt').touch()
        with patch('spec_redaction.cli.run_pipeline') as pipeline:
            result = self.runner.invoke(cli, self.args)

        self.assertEqual(result.exit_code, 1)
        self.assertIn('No PDF files found', result.output)
        pipeline.assert_not_called()

    def test_folder_input_rejects_existing_output_file(self):
        (self.input_dir / 'alpha.pdf').touch()
        destination = self.root / 'existing.pdf'
        destination.touch()
        args = self.args.copy()
        args[2] = str(destination)

        with patch('spec_redaction.cli.run_pipeline') as pipeline:
            result = self.runner.invoke(cli, args)

        self.assertEqual(result.exit_code, 1)
        self.assertIn('requires an output directory', result.output)
        pipeline.assert_not_called()

    def test_bulk_hitl_prepares_each_pdf_without_releasing_outputs(self):
        for name in ('alpha.pdf', 'beta.pdf'):
            (self.input_dir / name).touch()
        args = self.args.copy()
        args[4] = 'hitl'
        prepared = {'success': True, 'pending_review': True, 'session_dir': 'session'}

        with patch('spec_redaction.cli.run_pipeline', return_value=prepared) as pipeline:
            result = self.runner.invoke(cli, args)

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(pipeline.call_count, 2)
        self.assertTrue(all(entry.kwargs['mode'] == 'hitl' for entry in pipeline.call_args_list))
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_atomic_write_preserves_existing_data_on_lock_failure(self):
        destination = self.root / 'state.json'
        destination.write_text('{"original": true}', encoding='utf-8')
        with patch('spec_redaction.concurrency.os.replace', side_effect=PermissionError('locked')) as replace:
            with patch('spec_redaction.concurrency.time.sleep') as delay:
                with self.assertRaises(PermissionError):
                    atomic_write_text(destination, '{"replacement": true}')
        self.assertEqual(destination.read_text(encoding='utf-8'), '{"original": true}')
        self.assertEqual(replace.call_count, 4)
        self.assertEqual(delay.call_count, 3)
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_corrupt_mapping_is_not_overwritten(self):
        destination = self.root / 'mapping.json'
        destination.write_text('invalid JSON', encoding='utf-8')
        mapping = Pseudonymizer(mapping_file_path=str(destination))
        with self.assertRaises(json.JSONDecodeError):
            mapping.get_pseudonym('Alpha Supply', EntityType.NAMED_SUPPLIER)
        self.assertEqual(destination.read_text(encoding='utf-8'), 'invalid JSON')

    def test_azure_throttling_publishes_a_shared_cooldown(self):
        import httpx
        from openai import RateLimitError

        response = httpx.Response(
            429, request=httpx.Request('POST', 'https://offline.invalid'),
            headers={'retry-after-ms': '3000'},
        )
        client = LLMClient.__new__(LLMClient)
        client.client = MagicMock()
        client.deployment_name = 'offline'
        client.max_tokens = 100
        client.temperature = 0
        client.client.chat.completions.create.side_effect = RateLimitError(
            'offline rate-limit test', response=response, body=None,
        )
        cooldown = SimpleNamespace(value=0.0)
        with patch('spec_redaction.concurrency._api_retry_until', cooldown):
            with patch('spec_redaction.concurrency.time.monotonic', return_value=100):
                with self.assertRaises(RateLimitError):
                    client._make_api_call('test', {})
            self.assertEqual(cooldown.value, 103)
            with patch('spec_redaction.concurrency.time.monotonic', side_effect=[100, 103]):
                with patch('spec_redaction.concurrency.time.sleep') as delay:
                    wait_for_api_retry()
                    delay.assert_called_once_with(3)

    def _check_real_spawn_pool(self, total, workers, fail_name=None, mode='autonomous'):
        project_root = Path(__file__).resolve().parent
        for filename in ('policy.yaml', 'rules.yaml'):
            (self.config_dir / filename).write_text(
                (project_root / 'configs' / filename).read_text(encoding='utf-8'),
                encoding='utf-8',
            )
        settings = yaml.safe_load((project_root / 'configs' / 'settings.yaml').read_text(encoding='utf-8'))
        intermediate = self.root / 'intermediate'
        settings['paths'].update({
            'intermediate_dir': str(intermediate),
            'learned_lexicon': str(intermediate / 'learned_lexicon.jsonl'),
            'reports_dir': str(self.root / 'reports'),
            'llm_costing_csv': str(self.root / 'usage.csv'),
            'sessions_dir': str(self.root / 'sessions'),
        })
        settings['detection']['rule_first_enabled'] = True
        settings['detection']['semantic_identity_enabled'] = False
        settings['detection']['visual_identity_enabled'] = False
        (self.config_dir / 'settings.yaml').write_text(yaml.safe_dump(settings), encoding='utf-8')
        names = [f'file_{number:02d}.pdf' for number in range(total)]
        for number, name in enumerate(names):
            with pymupdf.open() as document:
                page = document.new_page()
                page.insert_text((72, 72), 'Minimum dry film thickness shall be 50 microns.')
                page.insert_text((72, 96), f'Email: contact{number}@example.com')
                page.insert_text((72, 125), 'ASTM C 840')
                document.save(str(self.input_dir / name))

        context = multiprocessing.get_context('spawn')
        events = context.Queue()
        self.addCleanup(events.close)
        first_wave = min(total, workers)
        runtime = {
            'mapping': str(intermediate / 'pseudonym_mapping.json'),
            'lexicon': str(intermediate / 'learned_lexicon.jsonl'),
            'cache': str(intermediate / 'llm_cache'),
            'guard': context.RLock(), 'active': context.Value('i', 0),
            'peak': context.Value('i', 0), 'events': events,
            'barrier': context.Barrier(first_wave), 'next_started': context.Event(),
            'first_wave': first_wave, 'total': total, 'fail_name': fail_name,
        }
        output = StringIO()
        handler = logging.StreamHandler(output)
        logging.getLogger().addHandler(handler)
        self.addCleanup(logging.getLogger().removeHandler, handler)
        initializer = partial(_offline_worker_initializer, runtime=runtime)
        args = self.args.copy()
        args[4] = mode
        with patch('spec_redaction.cli._initialize_batch_worker', initializer):
            result = self.runner.invoke(cli, args + ['--workers', str(workers)])

        self.assertEqual(result.exit_code, 1 if fail_name else 0, (result.output, result.exception, output.getvalue()))
        self.assertTrue((self.root / 'reports' / 'candidates').is_dir())
        self.assertTrue((self.root / 'reports' / 'mappings').is_dir())
        self.assertEqual(runtime['peak'].value, first_wave)
        self.assertEqual(runtime['active'].value, 0)
        history = [events.get(timeout=5) for _ in range(total * 2)]
        self.assertEqual(sorted(name for stage, name in history if stage == 'start'), names)
        if total > first_wave:
            self.assertLess(history.index(('start', names[first_wave])), history.index(('end', names[0])))

        successful = [name for name in names if name != fail_name]
        expected_outputs = (
            sorted(f'{Path(name).stem}_redacted.pdf' for name in successful)
            if mode == 'autonomous' else []
        )
        self.assertEqual(sorted(path.name for path in self.output_dir.glob('*.pdf')), expected_outputs)
        for name in expected_outputs:
            with pymupdf.open(self.output_dir / name) as document:
                self.assertEqual(len(document), 1)
                self.assertIn('50 microns', document[0].get_text())
                self.assertIn('ASTM C 840', document[0].get_text())
                self.assertNotIn('@example.com', document[0].get_text())
        mapping = json.loads(Path(runtime['mapping']).read_text(encoding='utf-8'))
        self.assertEqual(len(mapping['forward_map']), len(successful) + 1)
        self.assertEqual(len(set(mapping['forward_map'].values())), len(successful) + 1)
        entries = LearnedLexicon(runtime['lexicon']).entries
        shared = next(entry for entry in entries if entry['text'] == 'Shared Supply LLC')
        self.assertEqual(shared['support'], len(successful))
        self.assertEqual(len(entries), len(successful) + 1)
        self.assertIn(json.loads((Path(runtime['cache']) / 'shared.json').read_text())['worker'], successful)
        if mode == 'autonomous':
            with (self.root / 'usage.csv').open(encoding='utf-8', newline='') as ledger:
                rows = list(csv.DictReader(ledger))
            self.assertEqual(sorted(row['file_name'] for row in rows), successful)
            self.assertTrue(all(row['api_calls'] == '0' for row in rows))
        else:
            sessions = list((self.root / 'sessions').iterdir())
            self.assertEqual(len(sessions), len(successful))
            self.assertTrue(all((session / 'session.json').is_file() for session in sessions))
            with (self.root / 'usage.csv').open(encoding='utf-8', newline='') as ledger:
                rows = list(csv.DictReader(ledger))
            self.assertEqual(sorted(row['file_name'] for row in rows), successful)
            self.assertTrue(all(row['status'] == 'pending_review' and row['success'] == 'False' for row in rows))
        for number, name in enumerate(names, start=1):
            self.assertIn(f'[{number}/{total}: {name}]', output.getvalue())

    def test_real_process_pool_refills_four_workers_for_seven_pdfs(self):
        self._check_real_spawn_pool(total=7, workers=4)

    def test_real_process_pool_continues_after_a_failed_pdf(self):
        self._check_real_spawn_pool(total=3, workers=2, fail_name='file_01.pdf')

    def test_more_workers_than_pdfs_uses_only_needed_workers(self):
        self._check_real_spawn_pool(total=1, workers=5)

    def test_real_parallel_hitl_prepares_separate_sessions_without_release(self):
        self._check_real_spawn_pool(total=2, workers=2, mode='hitl')


class QuarantineReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.quarantined = self.root / 'output' / 'quarantine' / 'sample.pdf'
        self.quarantined.parent.mkdir(parents=True)
        self.original = self.root / 'original.pdf'
        self.output = self.root / 'output' / 'released.pdf'
        self.report_path = self.quarantined.with_suffix('.review.json')
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), 'ordinary specification text')
            document.save(self.original)
            document.save(self.quarantined)
        self.runner = CliRunner()
        initializer = patch('spec_redaction.cli.RedactionPipeline', side_effect=AssertionError('Release must work without Azure'))
        initializer.start()
        self.addCleanup(initializer.stop)
        self._prepare()

    def _prepare(self):
        result = self.runner.invoke(cli, [
            'prepare-release', str(self.quarantined), '--original-pdf', str(self.original),
            '--output-pdf', str(self.output), '--report', str(self.report_path),
        ])
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        self.report = json.loads(self.report_path.read_text(encoding='utf-8'))

    def _approve(self):
        self.report['approval'].update(
            approved=True, accept_remaining_issues=True, reviewer='Fixture Reviewer',
            notes='Compared the exact PDF with its original and accepted the recorded remaining issues.',
        )

    def _release(self):
        atomic_write_text(self.report_path, json.dumps(self.report))
        return self.runner.invoke(cli, ['release', str(self.report_path)])

    def _assert_blocked(self):
        result = self._release()
        self.assertNotEqual(result.exit_code, 0, result.output)
        self.assertTrue(self.quarantined.exists())
        self.assertFalse(self.output.exists())
        return result

    def test_unapproved_and_non_boolean_approvals_do_not_release(self):
        self._assert_blocked()
        for field in ('approved', 'accept_remaining_issues'):
            for value in (False, 0, 1, 'true', None, []):
                with self.subTest(field=field, value=value):
                    self._approve()
                    self.report['approval'][field] = value
                    self._assert_blocked()

    def test_reviewer_and_notes_are_required(self):
        for field in ('reviewer', 'notes'):
            for value in ('', '  ', None, True):
                with self.subTest(field=field, value=value):
                    self._approve()
                    self.report['approval'][field] = value
                    self._assert_blocked()

    def test_successful_release_retains_failed_machine_result_and_exact_bytes(self):
        expected = self.quarantined.read_bytes()
        original = self.original.read_bytes()
        self._approve()
        result = self._release()
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        self.assertIn('NOT an automated verification pass', result.output)
        audit = json.loads(self.report_path.read_text(encoding='utf-8'))
        self.assertEqual(audit['status'], 'released_with_human_override')
        self.assertFalse(audit['machine_verification_passed'])
        self.assertFalse(audit['verification']['success'])
        self.assertEqual(audit['release']['reviewer'], 'Fixture Reviewer')
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(self.original.read_bytes(), original)
        self.assertFalse(self.quarantined.exists())
        self.assertNotEqual(self.runner.invoke(cli, ['release', str(self.report_path)]).exit_code, 0)

    def test_pdf_hash_changes_and_missing_files_are_rejected(self):
        self._approve()
        for path in (self.quarantined, self.original):
            with self.subTest(path=path):
                expected = path.read_bytes()
                path.write_bytes(expected + b'\n% changed fixture\n')
                self.assertIn('hash mismatch', self._assert_blocked().output)
                path.write_bytes(expected)
        self.quarantined.unlink()
        result = self._release()
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(self.output.exists())

    def test_changed_evidence_machine_results_and_legacy_reports_are_rejected(self):
        self._approve()
        for field, value in (
            ('output_pdf', str(self.output.with_name('different.pdf'))),
            ('verification', {'success': True}), ('machine_verification_passed', True),
        ):
            with self.subTest(field=field):
                previous = self.report[field]
                self.report[field] = value
                self._assert_blocked()
                self.report[field] = previous
        self.report = {'success': True, 'release_ready': True}
        self.assertIn('legacy', self._assert_blocked().output)

    def test_existing_destination_is_never_overwritten(self):
        self._approve()
        self.output.write_bytes(b'previous approved output')
        result = self._release()
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.output.read_bytes(), b'previous approved output')
        self.assertTrue(self.quarantined.exists())

    def test_metadata_and_page_count_checks_cannot_be_overridden(self):
        for fault in ('metadata', 'page_count', 'invalid_pdf'):
            with self.subTest(fault=fault):
                replacement = self.root / 'replacement.pdf'
                if fault == 'invalid_pdf':
                    replacement.write_bytes(b'not a PDF')
                else:
                    with pymupdf.open(self.original) as document:
                        if fault == 'metadata':
                            document.set_metadata({'author': 'PRIVATE AUTHOR'})
                        else:
                            document.new_page()
                        document.save(replacement)
                replacement.replace(self.quarantined)
                self.report_path.unlink()
                self._prepare()
                self._approve()
                self._assert_blocked()

    def test_audit_or_copy_write_failure_rolls_back_without_losing_quarantine(self):
        self._approve()
        atomic_write_text(self.report_path, json.dumps(self.report))
        for target in ('atomic_write_text', 'shutil.copyfileobj'):
            with self.subTest(target=target), patch(
                f'spec_redaction.review.quarantine.{target}', side_effect=OSError('simulated disk failure'),
            ):
                result = self.runner.invoke(cli, ['release', str(self.report_path)])
                self.assertNotEqual(result.exit_code, 0)
                self.assertTrue(self.quarantined.exists())
                self.assertFalse(self.output.exists())
                self.assertEqual(json.loads(self.report_path.read_text())['status'], 'quarantined')

    def test_preparation_rejects_stale_diagnostics_and_existing_report(self):
        stale = self.root / 'stale.json'
        atomic_write_text(stale, json.dumps({'quarantine_path': str(self.quarantined.with_name('older.pdf'))}))
        args = ['prepare-release', str(self.quarantined), '--original-pdf', str(self.original),
                '--output-pdf', str(self.output), '--verification-report', str(stale)]
        result = self.runner.invoke(cli, args)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('different quarantine file', result.output)
        result = self.runner.invoke(cli, args[:-2])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('new .json file', result.output)
        self.assertFalse(self.output.exists())

    def test_failed_autonomous_pipeline_automatically_saves_unapproved_report(self):
        from spec_redaction.pipeline import RedactionPipeline

        config_dir = self.root / 'configs'
        config_dir.mkdir()
        for name in ('policy', 'rules', 'settings'):
            config = yaml.safe_load((Path(__file__).parent / 'configs' / f'{name}.yaml').read_text(encoding='utf-8'))
            if name == 'settings':
                config['paths'] = {key: str(self.root / key) for key in (
                    'intermediate_dir', 'reports_dir', 'sessions_dir', 'input_dir', 'output_dir',
                )}
                config['paths']['llm_costing_csv'] = str(self.root / 'usage.csv')
                config['detection']['rule_first_enabled'] = True
                config['detection']['visual_identity_enabled'] = False
                config['safety']['autonomous_repair_max_attempts'] = 0
            (config_dir / f'{name}.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        failed = {'success': False, 'release_ready': False, 'issues': ['fixture residual entity']}
        with patch('spec_redaction.pipeline.LLMClient', _OfflineLLMClient), patch.object(
            RedactionPipeline, '_run_detection', return_value={'success': True, 'findings': []},
        ), patch.object(RedactionPipeline, '_run_verification', return_value=failed):
            result = _real_run_pipeline(str(self.original), str(self.output), mode='autonomous', config_dir=str(config_dir))
        self.assertFalse(result['success'])
        self.assertIn('release_report_path', result, result)
        self.assertEqual(Path(result['release_report_path']).parent, self.root / 'reports_dir' / 'quarantine_reviews')
        self.assertEqual(Path(result['candidate_csv_path']).parent, self.root / 'reports_dir' / 'candidates')
        self.assertEqual(Path(result['pseudonym_csv_path']).parent, self.root / 'reports_dir' / 'mappings')
        self.assertEqual(result['llm_usage_record']['status'], 'quarantined')
        self.assertTrue((self.root / 'usage.csv').exists())
        report = json.loads(Path(result['release_report_path']).read_text(encoding='utf-8'))
        self.assertFalse(report['approval']['approved'])
        self.assertEqual(Path(report['quarantine_path']), Path(result['quarantine_output']))
        self.assertEqual(report['verification']['stages']['verification'], failed)
        self.assertIn('Verification failed', report['verification']['errors'])
        self.assertNotIn('ingestion', report['verification']['stages'])
        self.assertNotIn('detection', report['verification']['stages'])


if __name__ == '__main__':
    import os

    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in ('AZURE_OPENAI_API_KEY', 'OPENAI_API_KEY'):
        os.environ.pop(name, None)
    with patch('socket.socket.connect', side_effect=AssertionError('Offline tests must not use the network')), \
            patch('socket.socket.connect_ex', side_effect=AssertionError('Offline tests must not use the network')):
        unittest.main()