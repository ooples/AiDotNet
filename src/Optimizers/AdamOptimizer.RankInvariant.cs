using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using System.Runtime.CompilerServices;

namespace AiDotNet.Optimizers;

public partial class AdamOptimizer<T, TInput, TOutput>
{
    [ThreadStatic] private static TapeStepContext<T>? _rankInvariantContext;

    internal bool SupportsRankInvariantUpdate => typeof(T) == typeof(float) && !_options.UseAMSGrad
        && (Engine is DirectGpuTensorEngine direct
            ? direct.GetBackend() is IGpuFloat64Elementwise { SupportsFloat64Elementwise: true } fp64
                && (fp64 is not IGpuFloat64UnaryAvailability capabilities ||
                    capabilities.SupportsFloat64Unary(GpuFloat64UnaryOperation.Sqrt))
            : !Engine.SupportsGpu);

    internal void StepRankInvariant(TapeStepContext<T> context)
    {
        var previous = _rankInvariantContext;
        _rankInvariantContext = context;
        try { ((IGradientBasedOptimizer<T, TInput, TOutput>)this).Step(context); }
        finally { _rankInvariantContext = previous; }
    }

    private void ApplyRankInvariantUpdate(TapeStepContext<T> context, float beta1, float beta2,
        float oneMinusBeta1, float oneMinusBeta2, float inverseBias1, float inverseBias2, float lr, float epsilon)
    {
        var device = Engine is DirectGpuTensorEngine gpu
            ? gpu.GetBackend() ?? throw new InvalidOperationException("The requested Adam GPU is unavailable.")
            : null;
        // Finish every device operation before publishing any of the parameter or moment writes.
        var updates = new List<(Tensor<T> Tensor, float[] Values)>();
        foreach (var parameter in context.Parameters)
        {
            // No gradient on any rank: neither the weights nor the state change.
            if (!context.Gradients.TryGetValue(parameter, out var parameterGradient) || parameterGradient is null) continue;
            var m = GetOrCreateShapedOptimizerStateTensor(_tapeM, parameter, createStateOnDevice: false);
            var v = GetOrCreateShapedOptimizerStateTensor(_tapeV, parameter, createStateOnDevice: false);
            var weights = (float[])(object)parameter.ToArray();
            var first = (float[])(object)m.ToArray();
            var second = (float[])(object)v.ToArray();
            var gradient = (float[])(object)parameterGradient.ToArray();
            if (device is null)
            {
                for (int i = 0; i < weights.Length; i++)
                {
                    float g = gradient[i];
                    float square = g * g;
                    first[i] = RoundedProduct(beta1, first[i]) + RoundedProduct(oneMinusBeta1, g);
                    second[i] = RoundedProduct(beta2, second[i]) + RoundedProduct(oneMinusBeta2, square);
                    float correctedM = first[i] * inverseBias1;
                    float correctedV = second[i] * inverseBias2;
                    float denominator = (float)Math.Sqrt(correctedV) + epsilon;
                    float ratio = (float)((double)correctedM / denominator);
                    weights[i] -= RoundedProduct(lr, ratio);
                }
            }
            else
            {
                int n = weights.Length;
                using var p = device.AllocateBuffer(weights);
                using var mark = device.AllocateBuffer(first);
                using var variance = device.AllocateBuffer(second);
                using var g = device.AllocateBuffer(gradient);
                using var a = device.AllocateBuffer(n);
                using var b = device.AllocateBuffer(n);
                using var scratch = device.AllocateBuffer(n);

                device.Scale(mark, a, beta1, n);
                device.Scale(g, b, oneMinusBeta1, n);
                device.Add(a, b, mark, n);
                device.Multiply(g, g, scratch, n);
                device.Scale(scratch, a, oneMinusBeta2, n);
                device.Scale(variance, b, beta2, n);
                device.Add(a, b, variance, n);
                device.Scale(mark, a, inverseBias1, n);
                device.Scale(variance, b, inverseBias2, n);

                // Some FP32 GPU divide/sqrt kernels use approximate instructions. Widen
                // their FP32 operands exactly and round each result once back to FP32.
                var fp64 = (IGpuFloat64Elementwise)device;
                using var wideLeft = CreateDoubleBuffer(device, n);
                using var wideRight = CreateDoubleBuffer(device, n);
                using var wideResult = CreateDoubleBuffer(device, n);
                var doubles = new double[n];
                var bytes = new byte[checked(n * sizeof(double))];
                var floats = new float[n];
                void Widen(IGpuBuffer input, IGpuBuffer output)
                {
                    device.DownloadBuffer(input, floats);
                    for (int i = 0; i < n; i++) doubles[i] = floats[i];
                    Buffer.BlockCopy(doubles, 0, bytes, 0, bytes.Length);
                    device.UploadByteBuffer(output, bytes);
                }
                void Narrow(IGpuBuffer input, IGpuBuffer output)
                {
                    var data = device.DownloadByteBuffer(input, bytes.Length);
                    Buffer.BlockCopy(data, 0, doubles, 0, bytes.Length);
                    for (int i = 0; i < n; i++) floats[i] = (float)doubles[i];
                    device.UploadBufferInPlace(floats, output);
                }
                Widen(b, wideLeft);
                fp64.UnaryFloat64(GpuFloat64UnaryOperation.Sqrt, wideLeft, wideResult, n);
                Narrow(wideResult, scratch);
                device.AddScalar(scratch, b, epsilon, n);
                Widen(a, wideLeft);
                Widen(b, wideRight);
                fp64.BinaryFloat64(GpuFloat64BinaryOperation.Divide, wideLeft, wideRight, wideResult, n);
                Narrow(wideResult, scratch);
                device.Scale(scratch, b, lr, n);
                device.Subtract(p, b, a, n);
                device.DownloadBuffer(a, weights);
                device.DownloadBuffer(mark, first);
                device.DownloadBuffer(variance, second);
            }
            updates.Add((parameter, weights));
            updates.Add((m, first));
            updates.Add((v, second));
        }
        foreach (var update in updates)
            ((T[])(object)update.Values).AsSpan().CopyTo(update.Tensor.AsWritableSpan());
    }

    // A multiply feeding an add must round exactly as it does in separate device kernels.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float RoundedProduct(float left, float right) => left * right;

    private static IGpuBuffer CreateDoubleBuffer(IDirectGpuBackend device, int length)
    {
        var buffer = device.AllocateByteBuffer(checked(length * sizeof(double)));
        try
        {
            ((IElementTypedByteBuffer)buffer).DeclareElements(GpuElementType.Float64, length);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }
}
