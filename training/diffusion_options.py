"""Shared lightweight CLI options for standalone and pipeline training."""

def add_training_arguments(parser):
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument('--epochs', type=int, help='Total completed-epoch target, including resumed epochs')
    limits.add_argument('--steps', type=int, help='Use a total optimizer-step target instead of epochs')
    parser.add_argument('--batch-size', type=int, help='Effective optimizer batch size')
    parser.add_argument('--microbatch-size', type=int, help='Maximum images processed on the GPU at once')
    parser.add_argument('--patience', type=int, help='Validation checks without significant improvement; 0 disables stopping')
    parser.add_argument('--min-delta', type=float, help='Minimum absolute validation-loss improvement')
    parser.add_argument('--max-hours', type=float, help='Wall-time budget per invocation; saves a resumable checkpoint at the next batch boundary')
    parser.add_argument('--precision', choices=['auto', 'float32', 'bfloat16'], help='Forward-pass precision')
    parser.add_argument('--min-epochs', type=int, help='Minimum completed epochs before stopping')


def training_overrides(args):
    result = {key: getattr(args, key) for key in ('epochs', 'steps', 'batch_size', 'microbatch_size',
                                                'patience', 'min_delta', 'min_epochs', 'max_hours', 'precision') if getattr(args, key) is not None}
    if 'epochs' in result:
        result['steps'] = None
    if 'steps' in result and result['steps'] is not None:
        result['epochs'] = None
    return result
