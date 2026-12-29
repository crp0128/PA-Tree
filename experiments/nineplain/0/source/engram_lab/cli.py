"""Configuration, training and fresh online evaluation commands."""
import argparse
import json
from pathlib import Path
from .registry import import_inventory, records, register
from .spec import load, plan

def main():
    parser = argparse.ArgumentParser(prog='engram-lab')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('plan', help='Validate a fully resolved configuration')
    inspect.add_argument('config', type=Path)
    create = commands.add_parser('register', help='Freeze a planned run from committed sources; does not submit jobs')
    create.add_argument('config', type=Path)
    create.add_argument('--directory', type=Path, default=Path('runs'))
    create.add_argument('--repository', type=Path, default=Path.cwd())
    listing = commands.add_parser('runs')
    listing.add_argument('--directory', type=Path, default=Path('runs'))
    catalog = commands.add_parser('catalog')
    catalog.add_argument('--file', type=Path, default=Path('catalog/legacy-20261201.json'))
    importer = commands.add_parser('import-legacy')
    importer.add_argument('snapshot', type=Path)
    importer.add_argument('destination', type=Path)
    training = commands.add_parser('train', help='Train from a resolved config; supports torchrun')
    training.add_argument('config', type=Path)
    training.add_argument('--environment', type=Path, required=True)
    training.add_argument('--output', type=Path, required=True)
    training.add_argument('--max-steps', type=int, default=0, help='Engineering limit; zero runs configured epochs')
    training.add_argument('--log-every', type=int, default=100)
    training.add_argument('--check-only', action='store_true', help='Verify inputs without creating a run or initializing devices')
    prepare = commands.add_parser('prepare-data', help='Build node-local seven-token cache from existing teacher safetensors')
    prepare.add_argument('config', type=Path)
    prepare.add_argument('--environment', type=Path, required=True)
    conversion = commands.add_parser('convert-checkpoint', help='Convert legacy numeric-branch weights with explicit layout checks')
    conversion.add_argument('config', type=Path)
    conversion.add_argument('--input', type=Path, required=True)
    conversion.add_argument('--sha256', required=True)
    conversion.add_argument('--output', type=Path, required=True)
    validation = commands.add_parser('validate-online', help='Certify the new online adapter and selector on allocated idle NPUs')
    evaluation = commands.add_parser('evaluate', help='Paired native/Engram fresh target verification; two NPUs per worker')
    for command in (validation, evaluation):
        command.add_argument('config', type=Path)
        command.add_argument('--environment', type=Path, required=True)
        command.add_argument('--checkpoint', type=Path, required=True, help='Verified .pt.json marker, not the .pt file')
        command.add_argument('--output', type=Path, required=True)
    evaluation.add_argument('--certificate', type=Path)
    evaluation.add_argument('--worker', type=int, default=0)
    evaluation.add_argument('--workers', type=int, default=1)
    evaluation.add_argument('--engineering-count', type=int, default=0, help='Short cap128 check; excluded from formal ranking')
    aggregation = commands.add_parser('aggregate', help='Require all paired online64 worker directories and produce one report')
    aggregation.add_argument('directories', type=Path, nargs='+')
    aggregation.add_argument('--output', type=Path, required=True)
    best = commands.add_parser('select-best', help='Rank all configured epochs; record best and cleanup candidates without deleting')
    best.add_argument('reports', type=Path, nargs='+')
    best.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'plan':
            result = plan(load(args.config))
        elif args.command == 'register':
            result = register(args.config, args.directory, args.repository)
        elif args.command == 'runs':
            result = [{'run_id': r['run_id'], 'name': r['config']['name'], 'stage': r['stage'], 'source': r['source']} for r in records(args.directory)]
        elif args.command == 'catalog':
            result = json.loads(args.file.read_text(encoding='utf-8'))
        elif args.command == 'import-legacy':
            result = import_inventory(args.snapshot, args.destination)
        elif args.command == 'prepare-data':
            from .data import Blocks, prepare_file
            from .environment import load_environment
            config, env = load(args.config), load_environment(args.environment)
            data = Blocks(env['paths']['dataset_manifest'], env['paths']['block_cache'], config['data']['manifest_sha256'])
            if not env['paths'].get('raw_teacher_data'):
                raise ValueError('Cache preparation requires paths.raw_teacher_data')
            for entry in data.meta['files']:
                prepare_file(env['paths']['raw_teacher_data'], entry, data.cache)
            result = {'prepared_files': len(data.files), 'blocks': data.meta['blocks']}
        elif args.command == 'convert-checkpoint':
            from .checkpoints import convert_legacy
            result = convert_legacy(args.input, args.sha256, load(args.config), args.output)
        elif args.command == 'validate-online':
            from .evaluation import validate_online
            result = validate_online(args.config, args.environment, args.checkpoint, args.output)
        elif args.command == 'evaluate':
            from .evaluation import evaluate
            result = evaluate(args.config, args.environment, args.checkpoint, args.output,
                              args.certificate, args.worker, args.workers, args.engineering_count)
        elif args.command == 'aggregate':
            from .reports import aggregate
            result = aggregate(args.directories, args.output)
        elif args.command == 'select-best':
            from .reports import select_best
            result = select_best(args.reports, args.output)
        else:
            from .environment import load_environment, preflight
            if args.check_only:
                data = preflight(load(args.config), load_environment(args.environment))
                result = {'preflight_passed': True, 'blocks': data.meta['blocks'], 'response_positions': data.meta['response_tokens']}
            else:
                from .training import train
                train(args.config, args.environment, args.output, args.max_steps, args.log_every)
                return
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(2, str(exc) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
