"""Shape-derived workload of the declared dense LeNet variant; no torch import."""
from mfedflas.contracts.specs import ModelProfile, Partition, PathProfile


def lenet_regions(count):
    if type(count) is not int or not 1 <= count <= 5:
        raise ValueError('LeNet supports 1..5 pooled row stripes')
    bounds = [i*5//count for i in range(count+1)]
    return tuple((a, b, 2*a, 2*b+4) for a, b in zip(bounds, bounds[1:]))


def lenet_profile(batch_size=4, dtype='float32'):
    if type(batch_size) is not int or batch_size < 1 or dtype not in ('float32', 'float64'):
        raise ValueError('positive integer batch and float32/float64 required')
    n = batch_size
    scalar = 4 if dtype == 'float32' else 8
    local_params, shared_params = 59290, 2416
    # Declared convention: dense convolution/linear MAC=2; backward=2*forward
    # MAC work (dX and dW); bias/activation/pool/loss excluded, SGD=2/parameter.
    prefix_fp = 2*n*6*28*28*25
    suffix_fp = 2*n*(400*120 + 120*84 + 84*10)
    partitions = []
    for count in (1, 2, 3, 4, 5):
        paths = []
        for a, b, lo, hi in lenet_regions(count):
            cut_elements = n*6*(hi-lo)*14
            conv_elements = n*16*(2*(b-a))*10
            fusion_elements = n*16*(b-a)*5
            fp = 2*conv_elements*6*25
            paths.append(PathProfile((a,b), (lo,hi), float(fp), float(2*fp),
                cut_elements*scalar, fusion_elements*scalar,
                # Conservative tensors + gradients + transfer copies, not allocator peak.
                4*scalar*(cut_elements+2*conv_elements+fusion_elements)))
        partitions.append(Partition(count, tuple(paths)))
    client_tensors = n*(32*32 + 6*28*28 + 6*14*14 + 400 + 120 + 84 + 10)
    return ModelProfile(
        schema_version='2', profile_id=f'lenet-dense-tanh-avg-n{n}-{dtype}-v1',
        source_type='model_derived',
        description='LeNet-5-style dense C3, Tanh, fixed average pooling, linear logits/CE; 61706 parameters. Not exact 1998 LeNet-5 or prior-work implementation.',
        input_shape=(n,32,32,1), dtype=dtype,
        flop_convention='Dense conv/linear MAC=2 FLOP; BP=2x MAC FP for dX+dW. Excludes bias, Tanh, pooling, loss, reconstruction and kernel/transfer overhead; SGD=2 FLOP/parameter. Shape-derived only, not measured device latency. NHWC metadata, NCHW implementation. Conservative memory reservation, not allocator peak.',
        prefix_fp_flops=float(prefix_fp), prefix_bp_flops=float(2*prefix_fp),
        suffix_fp_bp_flops=float(3*suffix_fp),
        local_update_flops=float(2*local_params), middle_update_flops=float(2*shared_params),
        middle_parameters_bytes=shared_params*scalar,
        client_state_bytes=4*scalar*client_tensors+2*scalar*local_params,
        partitions=tuple(partitions), cut_shape=(n,14,14,6), fusion_shape=(n,5,5,16))
