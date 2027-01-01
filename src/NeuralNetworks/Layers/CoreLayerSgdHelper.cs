using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Zero-allocation in-place SGD parameter update helper for core neural network layers.
/// Fuses <c>param -= learningRate * gradient</c> into a single SIMD-accelerated pass over memory
/// without allocating an intermediate scaled-gradient tensor.
/// </summary>
internal static class CoreLayerSgdHelper
{
    /// <summary>
    /// Updates <paramref name="parameter"/> in place: <c>parameter[i] -= learningRate * gradient[i]</c>,
    /// then invalidates any persistent GPU copy of <paramref name="parameter"/>.
    /// </summary>
    internal static void SgdStepInPlace<T>(
        IEngine engine,
        Tensor<T> parameter,
        Tensor<T> gradient,
        T learningRate,
        INumericOperations<T> numOps)
    {
        _ = numOps;

        if (parameter.IsContiguous && gradient.IsContiguous && parameter.Length == gradient.Length
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            int length = parameter.Length;
            if (length > 0)
            {
                var paramSpan = parameter.AsWritableSpan();
                var gradSpan = gradient.AsSpan();

                if (typeof(T) == typeof(float))
                {
                    ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(paramSpan));
                    ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradSpan));
                    float lr = Unsafe.As<T, float>(ref learningRate);
                    SgdStepFloat(ref pRef, ref gRef, length, lr);
                }
                else
                {
                    ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(paramSpan));
                    ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradSpan));
                    double lr = Unsafe.As<T, double>(ref learningRate);
                    SgdStepDouble(ref pRef, ref gRef, length, lr);
                }
            }
        }
        else
        {
            var scaled = engine.TensorMultiplyScalar(gradient, learningRate);
            engine.TensorSubtractInPlace(parameter, scaled);
        }

        engine.InvalidatePersistentTensor(parameter);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SgdStepFloat(ref float pRef, ref float gRef, int length, float lr)
    {
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int vecSize = System.Numerics.Vector<float>.Count;
            int vecLimit = length - vecSize;
            var lrVec = new System.Numerics.Vector<float>(lr);
            for (; i <= vecLimit; i += vecSize)
            {
                var p = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                var g = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref gRef, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)), p - g * lrVec);
            }
        }

        for (; i < length; i++)
        {
            Unsafe.Add(ref pRef, i) -= Unsafe.Add(ref gRef, i) * lr;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SgdStepDouble(ref double pRef, ref double gRef, int length, double lr)
    {
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int vecSize = System.Numerics.Vector<double>.Count;
            int vecLimit = length - vecSize;
            var lrVec = new System.Numerics.Vector<double>(lr);
            for (; i <= vecLimit; i += vecSize)
            {
                var p = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                var g = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)), p - g * lrVec);
            }
        }

        for (; i < length; i++)
        {
            Unsafe.Add(ref pRef, i) -= Unsafe.Add(ref gRef, i) * lr;
        }
    }
}
