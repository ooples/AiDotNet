namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// The per-channel initialization ramps of the RWKV-5 and RWKV-6 reference implementation (BlinkDL RWKV-LM,
/// <c>RWKV_TimeMix_RWKV5</c> and <c>RWKV_Tmix_x060</c>), evaluated in double precision.
/// </summary>
/// <remarks>
/// The reference ramps depend on the layer's depth through <c>ratio_0_to_1 = layer_id / (n_layer - 1)</c> and
/// <c>ratio_1_to_almost0 = 1 - layer_id / n_layer</c>. A block does not receive its layer index, so these are the
/// first-layer values (ratio_0_to_1 = 0, ratio_1_to_almost0 = 1).
/// </remarks>
internal sealed class RwkvInitialization
{
    private RwkvInitialization(int channels)
    {
        var ddd = new double[channels];
        var dddSqrt = new double[channels];
        var oneMinusDdd = new double[channels];
        var oneMinusDddSqrt = new double[channels];
        var decay = new double[channels];
        var bonus = new double[channels];
        for (int n = 0; n < channels; n++)
        {
            double fraction = (double)n / channels;
            ddd[n] = fraction;
            dddSqrt[n] = Math.Sqrt(fraction);
            oneMinusDdd[n] = 1.0 - fraction;
            oneMinusDddSqrt[n] = 1.0 - Math.Sqrt(fraction);
            double position = channels > 1 ? (double)n / (channels - 1) : 0.0;
            decay[n] = -6.0 + 5.0 * Math.Pow(position, 0.7);
            bonus[n] = ((n + 1) % 3 - 1) * 0.1;
        }

        Ddd = ToTensor(ddd);
        DddSqrt = ToTensor(dddSqrt);
        OneMinusDdd = ToTensor(oneMinusDdd);
        OneMinusDddSqrt = ToTensor(oneMinusDddSqrt);
        DecaySpeed = ToTensor(decay);
        Bonus = ToTensor(bonus);
    }

    /// <summary>ddd[n] = n / C.</summary>
    internal Tensor<double> Ddd { get; }

    /// <summary>ddd[n]^0.5.</summary>
    internal Tensor<double> DddSqrt { get; }

    /// <summary>1 - ddd[n].</summary>
    internal Tensor<double> OneMinusDdd { get; }

    /// <summary>1 - ddd[n]^0.5.</summary>
    internal Tensor<double> OneMinusDddSqrt { get; }

    /// <summary>time_decay[n] = -6 + 5 (n / (C - 1))^0.7.</summary>
    internal Tensor<double> DecaySpeed { get; }

    /// <summary>time_faaaa[n] = ((n + 1) mod 3 - 1) * 0.1.</summary>
    internal Tensor<double> Bonus { get; }

    /// <summary>Builds the ramps for <paramref name="channels"/> channels.</summary>
    internal static RwkvInitialization Create(int channels) => new RwkvInitialization(channels);

    /// <summary>
    /// Values drawn uniformly from [-<paramref name="bound"/>, <paramref name="bound"/>], the reference
    /// initialization of the second LoRA factors (<c>time_maa_w2</c>, <c>time_decay_w2</c>).
    /// </summary>
    internal static Tensor<double> Uniform(int[] shape, double bound, Random random)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        var values = new double[count];
        for (int i = 0; i < count; i++)
            values[i] = (random.NextDouble() * 2.0 - 1.0) * bound;
        return new Tensor<double>(shape, new Vector<double>(values));
    }

    private static Tensor<double> ToTensor(double[] values) => new Tensor<double>(new[] { values.Length }, new Vector<double>(values));
}
