using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Zero-allocation in-place SGD parameter update helper for CPU tensors.
/// </summary>
internal static class LayerParameterUpdateHelper
{
    /// <summary>
    /// Computes <c>param[i] -= learningRate * grad[i]</c> in place with zero heap allocations
    /// for <see cref="float"/> and <see cref="double"/> using SIMD vectorization.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SgdUpdateInPlace<T>(
        Tensor<T> param,
        Tensor<T> grad,
        T learningRate,
        IEngine engine)
    {
        if (param.IsContiguous && grad.IsContiguous && typeof(T) == typeof(float))
        {
            var pf = Unsafe.As<Tensor<T>, Tensor<float>>(ref param).AsWritableSpan();
            var gf = Unsafe.As<Tensor<T>, Tensor<float>>(ref grad).AsSpan();
            float lr = Unsafe.As<T, float>(ref learningRate);
            int len = pf.Length;
            int i = 0;

            if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<float>.Count)
            {
                int vecSize = System.Numerics.Vector<float>.Count;
                int vecEnd = len - vecSize;
                var vLr = new System.Numerics.Vector<float>(lr);
                ref float pRef = ref MemoryMarshal.GetReference(pf);
                ref float gRef = ref MemoryMarshal.GetReference(gf);
                for (; i <= vecEnd; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref gRef, i)));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)),
                        vp - (vg * vLr));
                }
            }

            for (; i < len; i++)
            {
                pf[i] -= gf[i] * lr;
            }
            return;
        }

        if (param.IsContiguous && grad.IsContiguous && typeof(T) == typeof(double))
        {
            var pd = Unsafe.As<Tensor<T>, Tensor<double>>(ref param).AsWritableSpan();
            var gd = Unsafe.As<Tensor<T>, Tensor<double>>(ref grad).AsSpan();
            double lr = Unsafe.As<T, double>(ref learningRate);
            int len = pd.Length;
            int i = 0;

            if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<double>.Count)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                int vecEnd = len - vecSize;
                var vLr = new System.Numerics.Vector<double>(lr);
                ref double pRef = ref MemoryMarshal.GetReference(pd);
                ref double gRef = ref MemoryMarshal.GetReference(gd);
                for (; i <= vecEnd; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, i)));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)),
                        vp - (vg * vLr));
                }
            }

            for (; i < len; i++)
            {
                pd[i] -= gd[i] * lr;
            }
            return;
        }

        var scaledGrad = engine.TensorMultiplyScalar(grad, learningRate);
        engine.TensorSubtractInPlace(param, scaledGrad);
    }
}
