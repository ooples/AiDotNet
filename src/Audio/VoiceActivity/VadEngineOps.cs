using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.VoiceActivity;

/// <summary>
/// Whole-tensor helpers shared by the voice activity detectors.
/// </summary>
internal static class VadEngineOps
{
    /// <summary>
    /// 1 for every frame whose probability is at least <paramref name="threshold"/>, else 0 (NaN is 0). The
    /// comparison is made in double, against the threshold itself: rounding the threshold to T first moves it
    /// (Half holds 0.2 as 0.19995), so a frame just below the threshold would count as speech.
    /// </summary>
    internal static int[] SpeechMask<T>(T[] probabilities, double threshold)
    {
        if (probabilities.Length == 0)
        {
            return Array.Empty<int>();
        }

        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = probabilities.Length;
            var mask = new int[n];
            ref int dst = ref MemoryMarshal.GetReference(mask.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) >= threshold ? 1 : 0;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dst, i) = (double)Unsafe.Add(ref src, i) >= threshold ? 1 : 0;
                }
            }

            return mask;
        }
        var probs = new Tensor<T>((T[])probabilities.Clone(), [probabilities.Length]).Cast<double>();
        var limit = new Tensor<double>([probabilities.Length]);
        limit.Fill(threshold);
        return engine.TensorGreaterEqual(probs, limit).Cast<int>().ToArray();
    }

    /// <summary>
    /// A new <c>[frameSamples]</c> tensor holding <paramref name="audio"/> (read flat) from
    /// <paramref name="start"/>, zero padded past the end of the audio.
    /// </summary>
    internal static Tensor<T> Frame<T>(Tensor<T> audio, int start, int frameSamples)
    {
        var frame = new Tensor<T>([frameSamples]);
        int available = Math.Max(0, Math.Min(frameSamples, audio.Length - start));
        if (available > 0)
        {
            audio.AsSpan().Slice(start, available).CopyTo(frame.AsWritableSpan());
        }

        return frame;
    }
}
