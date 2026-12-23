using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.Audio;

/// <summary>Options, weights and a recording that the audio paper tests share.</summary>
internal static partial class BandSplitRNNReference
{
    internal static TOptions Changed<TOptions>(TOptions options, (string Option, object Value)[] changes) where TOptions : class
    {
        foreach (var (option, value) in changes) typeof(TOptions).GetProperty(option)!.SetValue(options, value);
        return options;
    }

    internal static double[] Weight(string name, int count, bool gain)
    {
        long h = 0;
        foreach (char ch in name) h = ((h * 131) + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, count).Select(k => (gain ? 1.0 : 0.0) + ((gain ? 0.2 : 0.12)
            * Math.Sin(phase + (0.7548776662466927 * k) + (0.0137 * k * (k % 97))))).ToArray();
    }

    internal static Tensor<double> Recording(int samples)
    {
        var x = new Tensor<double>(new[] { samples });
        for (int t = 0; t < samples; t++) x[t] = (0.4 * Math.Sin(0.05 * t)) + (0.2 * Math.Sin((0.7 * t) + 1) * Math.Cos(0.01 * t));
        return x;
    }
}
