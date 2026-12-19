using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Multi-scale feature helpers shared by the segmentation models whose papers read several backbone
/// resolutions: kMaX-DeepLab's pixel decoder and the FPN under CUPS's Cascade Mask R-CNN.
/// </summary>
internal static class FeaturePyramidOps
{
    /// <summary>
    /// Runs <c>layers[start..end)</c> on <paramref name="input"/> and taps the backbone stages: for every spatial
    /// resolution the run passes through, the last feature map produced at that resolution.
    /// </summary>
    /// <returns>The final output and the stage outputs, in the order the run reached them (finest first for a
    /// downsampling backbone).</returns>
    internal static (Tensor<T> Output, List<Tensor<T>> Stages) RunAndTapStages<T>(
        IReadOnlyList<ILayer<T>> layers, int start, int end, Tensor<T> input)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (input is null) throw new ArgumentNullException(nameof(input));
        var stages = new List<Tensor<T>>();
        var x = input;
        for (int i = start; i < end; i++)
        {
            x = layers[i].Forward(x);
            if (x.Rank != 4) continue;
            if (stages.Count > 0 && stages[stages.Count - 1].Shape[2] == x.Shape[2] && stages[stages.Count - 1].Shape[3] == x.Shape[3])
                stages[stages.Count - 1] = x;
            else
                stages.Add(x);
        }

        return (x, stages);
    }

    /// <summary>
    /// The FPN top-down pathway (Lin et al. 2017): <c>P_coarsest = L(C_coarsest)</c>, then
    /// <c>P_i = L_i(C_i) + Upsample(P_{i+1})</c> (nearest), and every level is smoothed by its output convolution.
    /// </summary>
    /// <param name="stages">Backbone stages, finest first.</param>
    /// <param name="lateral">One lateral (1x1) convolution per stage.</param>
    /// <param name="output">One output (3x3) convolution per stage.</param>
    /// <returns>The pyramid levels, finest first.</returns>
    internal static List<Tensor<T>> TopDown<T>(
        IReadOnlyList<Tensor<T>> stages, IReadOnlyList<Func<Tensor<T>, Tensor<T>>> lateral,
        IReadOnlyList<Func<Tensor<T>, Tensor<T>>> output)
    {
        if (stages is null) throw new ArgumentNullException(nameof(stages));
        if (lateral is null) throw new ArgumentNullException(nameof(lateral));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (stages.Count == 0 || lateral.Count != stages.Count || output.Count != stages.Count)
            throw new ArgumentException("Give one lateral and one output convolution per backbone stage.", nameof(stages));

        var engine = AiDotNetEngine.Current;
        bool canDirect = engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
        var levels = new List<Tensor<T>>(stages.Count);
        for (int i = 0; i < stages.Count; i++)
        {
            levels.Add(stages[i]);
        }

        Tensor<T>? coarser = null;
        for (int i = stages.Count - 1; i >= 0; i--)
        {
            var merged = lateral[i](stages[i]);
            if (coarser is not null)
            {
                if (canDirect
                    && merged.Rank == 4 && coarser.Rank == 4
                    && merged.Shape[0] == coarser.Shape[0]
                    && merged.Shape[1] == coarser.Shape[1]
                    && merged.Shape[0] > 0 && merged.Shape[1] > 0
                    && merged.Shape[2] > 0 && merged.Shape[3] > 0
                    && coarser.Shape[2] > 0 && coarser.Shape[3] > 0
                    && merged is not SparseTensor<T> && merged.IsContiguous && !merged.HasPendingGpuData
                    && coarser is not SparseTensor<T> && coarser.IsContiguous && !coarser.HasPendingGpuData)
                {
                    merged = AddNearestUpsampledDirectCpu(merged, coarser);
                }
                else
                {
                    var size = new[] { merged.Shape[2], merged.Shape[3] };
                    merged = engine.TensorAdd(merged, engine.Interpolate(coarser, size, InterpolateMode.Nearest, false));
                }
            }

            coarser = merged;
            levels[i] = output[i](merged);
        }

        return levels;
    }

    private static Tensor<T> AddNearestUpsampledDirectCpu<T>(Tensor<T> lateral, Tensor<T> coarser)
    {
        int batch = lateral.Shape[0];
        int channels = lateral.Shape[1];
        int outH = lateral.Shape[2];
        int outW = lateral.Shape[3];
        int inH = coarser.Shape[2];
        int inW = coarser.Shape[3];
        var result = new Tensor<T>(new[] { batch, channels, outH, outW });

        int[] xMap = System.Buffers.ArrayPool<int>.Shared.Rent(outW);
        int[] yMap = System.Buffers.ArrayPool<int>.Shared.Rent(outH);
        try
        {
            ref int xMapRef = ref MemoryMarshal.GetReference(xMap.AsSpan());
            ref int yMapRef = ref MemoryMarshal.GetReference(yMap.AsSpan());
            // floor(y * inH / outH) in exact integer arithmetic: matches the engine's nearest kernel
            // ((double)y * in / out, floored), whereas y * (in / out) rounds below integral
            // boundaries (30 -> 44 at y = 22 gives 14.999... instead of 15).
            for (int y = 0; y < outH; y++)
            {
                int sy = (int)((long)y * inH / outH);
                if (sy >= inH) sy = inH - 1;
                Unsafe.Add(ref yMapRef, y) = sy * inW;
            }

            for (int x = 0; x < outW; x++)
            {
                int sx = (int)((long)x * inW / outW);
                if (sx >= inW) sx = inW - 1;
                Unsafe.Add(ref xMapRef, x) = sx;
            }

            int bc = batch * channels;
            int outPlane = outH * outW;
            int inPlane = inH * inW;

            if (typeof(T) == typeof(double))
            {
                ref double latRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lateral.AsSpan()));
                ref double crsRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coarser.AsSpan()));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int p = 0; p < bc; p++)
                {
                    int outBase = p * outPlane;
                    int inBase = p * inPlane;
                    for (int y = 0; y < outH; y++)
                    {
                        int outRow = outBase + y * outW;
                        int inRow = inBase + Unsafe.Add(ref yMapRef, y);
                        for (int x = 0; x < outW; x++)
                        {
                            Unsafe.Add(ref dstRef, outRow + x) =
                                Unsafe.Add(ref latRef, outRow + x) + Unsafe.Add(ref crsRef, inRow + Unsafe.Add(ref xMapRef, x));
                        }
                    }
                }
            }
            else
            {
                ref float latRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lateral.AsSpan()));
                ref float crsRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coarser.AsSpan()));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int p = 0; p < bc; p++)
                {
                    int outBase = p * outPlane;
                    int inBase = p * inPlane;
                    for (int y = 0; y < outH; y++)
                    {
                        int outRow = outBase + y * outW;
                        int inRow = inBase + Unsafe.Add(ref yMapRef, y);
                        for (int x = 0; x < outW; x++)
                        {
                            Unsafe.Add(ref dstRef, outRow + x) =
                                Unsafe.Add(ref latRef, outRow + x) + Unsafe.Add(ref crsRef, inRow + Unsafe.Add(ref xMapRef, x));
                        }
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(xMap);
            System.Buffers.ArrayPool<int>.Shared.Return(yMap);
        }

        return result;
    }
}
