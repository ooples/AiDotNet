using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Strategies;

/// <summary>
/// QTIP quantizer: incoherence processing (random sign flips + orthonormal Hadamard transform) followed by
/// trellis-coded quantization with a bitshift trellis, encoded with the Viterbi algorithm.
/// </summary>
/// <remarks>
/// <para><b>Bitshift trellis:</b> the code state is an L-bit register. Each weight shifts k new bits in:
/// s_t = ((s_{t-1} &lt;&lt; k) | b_t) mod 2^L, and is reconstructed as c(s_t). A group of T weights is stored as the
/// initial L-bit state plus (T - 1) k-bit symbols, i.e. about k bits per weight. Encoding picks the state path that
/// minimizes squared error with Viterbi dynamic programming; decoding just replays the shifts.</para>
/// <para><b>Code:</b> c(s) is the "1MAD" computed Gaussian code from the paper: an LCG step on the state followed by
/// the sum of the four bytes, standardized - so no codebook needs to be stored.</para>
/// <para><b>Incoherence processing:</b> per group, the weights are multiplied by deterministic random signs and an
/// orthonormal Hadamard matrix, which makes them approximately i.i.d. Gaussian; the group is normalized by its RMS
/// before trellis coding and the inverse transform is applied after decoding.</para>
/// <para><b>Reference:</b> Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing"
/// (NeurIPS 2024, arXiv:2406.11235)</para>
/// </remarks>
public sealed class QTIPTrellisQuantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private const int DefaultGroupSize = 256;
    private const int StateBitsOverK = 6;
    private const int SignSeed = 0x51D;

    private readonly QuantizationConfiguration _config;
    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly int _groupSize;
    private double[] _codeTable = Array.Empty<double>();
    private int _tableStateBits = -1;

    /// <summary>
    /// Creates a QTIP trellis quantizer. Both arguments are optional: the defaults are the paper's 2 bits per weight
    /// with 256-weight Hadamard groups.
    /// </summary>
    /// <param name="config">Optional configuration; <see cref="QuantizationConfiguration.EffectiveBitWidth"/> is
    /// clamped to the 1-4 bits per weight the trellis encodes.</param>
    /// <param name="groupSize">Weights per Hadamard group (rounded up to a power of two).</param>
    public QTIPTrellisQuantizer(QuantizationConfiguration? config = null, int groupSize = DefaultGroupSize)
    {
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 2,
            UseSymmetricQuantization = true
        };
        _config.Strategy = QuantizationStrategy.QTIPTrellis;
        _groupSize = Math.Max(2, TransformQuantizationHelper.NextPowerOfTwo(groupSize));
    }

    /// <inheritdoc />
    public QuantizationMode Mode => _config.Mode;

    /// <inheritdoc />
    public int BitWidth => BitsPerWeight(_config.EffectiveBitWidth);

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    internal bool IsCalibrated { get; private set; }

    /// <summary>Bits shifted into the trellis per weight (the configured bit width clamped to 1..4).</summary>
    internal static int BitsPerWeight(int configuredBits) => Math.Max(1, Math.Min(4, configuredBits));

    /// <summary>Trellis state width L for k bits per weight.</summary>
    internal static int StateBits(int k) => k + StateBitsOverK;

    /// <inheritdoc />
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (config == null) throw new ArgumentNullException(nameof(config));
        var parameterizable = InterfaceGuard.Parameterizable(model);
        var quantized = QuantizeParameters(parameterizable.GetParameters(), BitsPerWeight(config.EffectiveBitWidth));
        return parameterizable.WithParameters(quantized);
    }

    /// <inheritdoc />
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (calibrationData == null) throw new ArgumentNullException(nameof(calibrationData));
        // The trellis code is data-free (computed code + incoherence processing); calibration only records the
        // global RMS of the parameters for GetScaleFactor.
        var parameters = TransformQuantizationHelper.ToDoubles(InterfaceGuard.Parameterizable(model).GetParameters());
        double sumSq = 0;
        for (int i = 0; i < parameters.Length; i++) sumSq += parameters[i] * parameters[i];
        _scaleFactors["global"] = parameters.Length > 0 ? Math.Sqrt(sumSq / parameters.Length) : 1.0;
        IsCalibrated = true;
    }

    /// <inheritdoc />
    public double GetScaleFactor(string layerName)
    {
        if (_scaleFactors.TryGetValue(layerName, out var s)) return s;
        return _scaleFactors.TryGetValue("global", out var g) ? g : 1.0;
    }

    /// <inheritdoc />
    public int GetZeroPoint(string layerName) => 0;

    /// <summary>
    /// 1MAD computed code: x = (34038481 * s + 76625530) mod 2^32, value = (sum of the 4 bytes of x - 510) / 147.8.
    /// </summary>
    internal static double OneMadCode(int state)
    {
        uint x = unchecked(34038481u * (uint)state + 76625530u);
        int sum = (int)(x & 0xFF) + (int)((x >> 8) & 0xFF) + (int)((x >> 16) & 0xFF) + (int)((x >> 24) & 0xFF);
        return (sum - 510) / 147.8;
    }

    /// <summary>Fake-quantizes a flat parameter vector with incoherence processing + trellis coding.</summary>
    internal Vector<T> QuantizeParameters(Vector<T> parameters, int k)
    {
        int length = parameters.Length;
        if (length > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return QuantizeParametersDirectCpu(parameters, k);
        }

        // Cap before rounding: rounding a vector longer than 2^30 up to a power of two overflows int.
        int group = length >= _groupSize ? _groupSize : Math.Min(_groupSize, TransformQuantizationHelper.NextPowerOfTwo(Math.Max(2, length)));
        var data = TransformQuantizationHelper.ToPaddedRows(parameters, group, out int groupCount);
        var signs = RandomSigns(group);
        double scaleSum = 0;

        var buffer = new double[group];
        for (int g = 0; g < groupCount; g++)
        {
            int offset = g * group;
            for (int i = 0; i < group; i++) buffer[i] = data[offset + i] * signs[i];
            TransformQuantizationHelper.OrthonormalHadamardBlocks(buffer, group);

            double sumSq = 0;
            for (int i = 0; i < group; i++) sumSq += buffer[i] * buffer[i];
            double rms = Math.Sqrt(sumSq / group);
            if (rms <= 0)
            {
                continue; // all-zero group stays zero
            }

            for (int i = 0; i < group; i++) buffer[i] /= rms;
            var code = Encode(buffer, k);
            var decoded = Decode(code);
            for (int i = 0; i < group; i++) buffer[i] = decoded[i] * rms;

            TransformQuantizationHelper.OrthonormalHadamardBlocks(buffer, group);
            for (int i = 0; i < group; i++) data[offset + i] = buffer[i] * signs[i];
            scaleSum += rms;
        }

        _scaleFactors["global"] = groupCount > 0 ? scaleSum / groupCount : 1.0;
        return TransformQuantizationHelper.FromPadded<T>(data, length);
    }

    /// <summary>
    /// Viterbi encoding of a (normalized) sequence on the bitshift trellis with k bits per step.
    /// </summary>
    internal TrellisCode Encode(double[] values, int k)
    {
        int stateBits = StateBits(k);
        var table = CodeTable(stateBits);
        int numStates = 1 << stateBits;
        int t = values.Length;
        if (t == 0) return new TrellisCode(k, stateBits, 0, Array.Empty<int>(), Array.Empty<double>());

        int symbolMask = (1 << k) - 1;
        int predShift = stateBits - k;
        var cost = new double[numStates];
        var next = new double[numStates];
        var backPointer = new int[t * numStates];

        for (int s = 0; s < numStates; s++)
        {
            double d = values[0] - table[s];
            cost[s] = d * d;
        }

        for (int step = 1; step < t; step++)
        {
            double x = values[step];
            int bpBase = step * numStates;
            for (int s = 0; s < numStates; s++)
            {
                // Predecessors of s: s' = (s >> k) | (u << (L - k)) for u in [0, 2^k)
                int low = s >> k;
                double best = double.PositiveInfinity;
                int bestPred = low;
                for (int u = 0; u <= symbolMask; u++)
                {
                    int pred = low | (u << predShift);
                    double c = cost[pred];
                    if (c < best)
                    {
                        best = c;
                        bestPred = pred;
                    }
                }

                double d = x - table[s];
                next[s] = best + d * d;
                backPointer[bpBase + s] = bestPred;
            }
            (cost, next) = (next, cost);
        }

        int finalState = 0;
        for (int s = 1; s < numStates; s++)
        {
            if (cost[s] < cost[finalState]) finalState = s;
        }

        var states = new int[t];
        states[t - 1] = finalState;
        for (int step = t - 1; step > 0; step--)
        {
            states[step - 1] = backPointer[step * numStates + states[step]];
        }

        var symbols = new int[t - 1];
        var reconstruction = new double[t];
        reconstruction[0] = table[states[0]];
        for (int step = 1; step < t; step++)
        {
            symbols[step - 1] = states[step] & symbolMask;
            reconstruction[step] = table[states[step]];
        }

        return new TrellisCode(k, stateBits, states[0], symbols, reconstruction);
    }

    /// <summary>Decodes a trellis code by replaying the bit shifts from the initial state.</summary>
    internal double[] Decode(TrellisCode code)
    {
        // An empty sequence encodes to an empty reconstruction and decodes to one.
        if (code.Reconstruction.Length == 0)
            return Array.Empty<double>();
        var table = CodeTable(code.StateBits);
        int mask = (1 << code.StateBits) - 1;
        var result = new double[code.Symbols.Length + 1];
        int state = code.InitialState & mask;
        result[0] = table[state];
        for (int i = 0; i < code.Symbols.Length; i++)
        {
            state = ((state << code.BitsPerStep) | code.Symbols[i]) & mask;
            result[i + 1] = table[state];
        }
        return result;
    }

    private double[] CodeTable(int stateBits)
    {
        if (_tableStateBits != stateBits)
        {
            var table = new double[1 << stateBits];
            for (int s = 0; s < table.Length; s++) table[s] = OneMadCode(s);
            _codeTable = table;
            _tableStateBits = stateBits;
        }
        return _codeTable;
    }

    private static double[] RandomSigns(int n)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(SignSeed);
        var signs = new double[n];
        for (int i = 0; i < n; i++) signs[i] = rng.Next(2) == 0 ? -1.0 : 1.0;
        return signs;
    }

    private Vector<T> QuantizeParametersDirectCpu(Vector<T> parameters, int k)
    {
        int length = parameters.Length;
        int group = length >= _groupSize ? _groupSize : Math.Min(_groupSize, TransformQuantizationHelper.NextPowerOfTwo(Math.Max(2, length)));
        int groupCount = (length + group - 1) / group;
        int stateBits = StateBits(k);
        var table = CodeTable(stateBits);
        int numStates = 1 << stateBits;
        double norm = 1.0 / Math.Sqrt(group);

        var dPool = ArrayPool<double>.Shared;
        var iPool = ArrayPool<int>.Shared;
        double[] signs = dPool.Rent(group);
        double[] buffer = dPool.Rent(group);
        double[] cost = dPool.Rent(numStates);
        double[] next = dPool.Rent(numStates);
        // The backpointer table (group x numStates) is only needed once a group actually runs the trellis; an
        // all-zero model skips Encode like the fallback and must not size (or overflow) this rental.
        int[]? backPointer = null;
        var result = new T[length];
        try
        {
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(SignSeed);
            ref double signsRef = ref MemoryMarshal.GetReference(signs.AsSpan());
            for (int i = 0; i < group; i++)
            {
                Unsafe.Add(ref signsRef, i) = rng.Next(2) == 0 ? -1.0 : 1.0;
            }

            bool isDouble = typeof(T) == typeof(double);
            var srcSpan = parameters.AsSpan();
            ref double bufRef = ref MemoryMarshal.GetReference(buffer.AsSpan());
            double scaleSum = 0.0;

            for (int g = 0; g < groupCount; g++)
            {
                int offset = g * group;
                int copyLen = Math.Min(group, length - offset);
                if (isDouble)
                {
                    ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < copyLen; i++)
                    {
                        Unsafe.Add(ref bufRef, i) = Unsafe.Add(ref srcRef, offset + i) * Unsafe.Add(ref signsRef, i);
                    }
                }
                else
                {
                    ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < copyLen; i++)
                    {
                        Unsafe.Add(ref bufRef, i) = Unsafe.Add(ref srcRef, offset + i) * Unsafe.Add(ref signsRef, i);
                    }
                }

                for (int i = copyLen; i < group; i++) Unsafe.Add(ref bufRef, i) = 0.0;

                TransformQuantizationHelper.FastWalshHadamard(buffer, 0, group);
                double sumSq = 0.0;
                for (int i = 0; i < group; i++)
                {
                    double v = Unsafe.Add(ref bufRef, i) * norm;
                    Unsafe.Add(ref bufRef, i) = v;
                    sumSq += v * v;
                }

                double rms = Math.Sqrt(sumSq / group);
                if (rms <= 0.0)
                {
                    continue;
                }

                // Divide like the fallback: the reciprocal of a subnormal rms overflows to infinity.
                for (int i = 0; i < group; i++) Unsafe.Add(ref bufRef, i) /= rms;

                backPointer ??= iPool.Rent(checked(group * numStates));
                ViterbiRoundTripInPlace(buffer, group, k, stateBits, table, numStates, cost, next, backPointer);

                for (int i = 0; i < group; i++) Unsafe.Add(ref bufRef, i) *= rms;
                TransformQuantizationHelper.FastWalshHadamard(buffer, 0, group);

                if (isDouble)
                {
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsSpan()));
                    for (int i = 0; i < copyLen; i++)
                    {
                        Unsafe.Add(ref dstRef, offset + i) = Unsafe.Add(ref bufRef, i) * norm * Unsafe.Add(ref signsRef, i);
                    }
                }
                else
                {
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsSpan()));
                    for (int i = 0; i < copyLen; i++)
                    {
                        Unsafe.Add(ref dstRef, offset + i) = (float)(Unsafe.Add(ref bufRef, i) * norm * Unsafe.Add(ref signsRef, i));
                    }
                }

                scaleSum += rms;
            }

            _scaleFactors["global"] = groupCount > 0 ? scaleSum / groupCount : 1.0;
            return new Vector<T>(result);
        }
        finally
        {
            dPool.Return(signs);
            dPool.Return(buffer);
            dPool.Return(cost);
            dPool.Return(next);
            if (backPointer is not null)
            {
                iPool.Return(backPointer);
            }
        }
    }

    private static void ViterbiRoundTripInPlace(
        double[] values, int t, int k, int stateBits, double[] table, int numStates,
        double[] cost, double[] next, int[] backPointer)
    {
        int symbolMask = (1 << k) - 1;
        int predShift = stateBits - k;
        ref double valRef = ref MemoryMarshal.GetReference(values.AsSpan());
        ref double tabRef = ref MemoryMarshal.GetReference(table.AsSpan());
        ref int bpRef = ref MemoryMarshal.GetReference(backPointer.AsSpan());
        ref double costRef = ref MemoryMarshal.GetReference(cost.AsSpan());
        ref double nextRef = ref MemoryMarshal.GetReference(next.AsSpan());

        double v0 = valRef;
        for (int s = 0; s < numStates; s++)
        {
            double d = v0 - Unsafe.Add(ref tabRef, s);
            Unsafe.Add(ref costRef, s) = d * d;
        }

        for (int step = 1; step < t; step++)
        {
            double x = Unsafe.Add(ref valRef, step);
            int bpBase = step * numStates;
            for (int s = 0; s < numStates; s++)
            {
                int low = s >> k;
                double best = Unsafe.Add(ref costRef, low);
                int bestPred = low;
                for (int u = 1; u <= symbolMask; u++)
                {
                    int pred = low | (u << predShift);
                    double c = Unsafe.Add(ref costRef, pred);
                    if (c < best)
                    {
                        best = c;
                        bestPred = pred;
                    }
                }

                double d = x - Unsafe.Add(ref tabRef, s);
                Unsafe.Add(ref nextRef, s) = best + d * d;
                Unsafe.Add(ref bpRef, bpBase + s) = bestPred;
            }

            (cost, next) = (next, cost);
            costRef = ref MemoryMarshal.GetReference(cost.AsSpan());
            nextRef = ref MemoryMarshal.GetReference(next.AsSpan());
        }

        int finalState = 0;
        double bestFinal = costRef;
        for (int s = 1; s < numStates; s++)
        {
            double c = Unsafe.Add(ref costRef, s);
            if (c < bestFinal)
            {
                bestFinal = c;
                finalState = s;
            }
        }

        int state = finalState;
        for (int step = t - 1; step > 0; step--)
        {
            Unsafe.Add(ref valRef, step) = Unsafe.Add(ref tabRef, state);
            state = Unsafe.Add(ref bpRef, step * numStates + state);
        }

        valRef = Unsafe.Add(ref tabRef, state);
    }
}

/// <summary>A bitshift-trellis code for one group: initial state plus one k-bit symbol per subsequent weight.</summary>
internal sealed class TrellisCode
{
    internal TrellisCode(int bitsPerStep, int stateBits, int initialState, int[] symbols, double[] reconstruction)
    {
        BitsPerStep = bitsPerStep;
        StateBits = stateBits;
        InitialState = initialState;
        Symbols = symbols;
        Reconstruction = reconstruction;
    }

    internal int BitsPerStep { get; }

    internal int StateBits { get; }

    internal int InitialState { get; }

    internal int[] Symbols { get; }

    /// <summary>Reconstruction chosen by the encoder (must equal the decoder's output).</summary>
    internal double[] Reconstruction { get; }
}
