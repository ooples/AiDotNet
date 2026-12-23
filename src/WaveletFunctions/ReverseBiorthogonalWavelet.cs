namespace AiDotNet.WaveletFunctions;

/// <summary>
/// The reverse biorthogonal wavelets: the biorthogonal wavelets with the filters that take a signal apart and the filters
/// that rebuild it in exchanged roles.
/// </summary>
/// <remarks>
/// <para>
/// The filters are those of PyWavelets' <c>rbioNr.Nd</c>. PyWavelets has no <c>rbio4.6</c> and <c>rbio4.8</c>: these two are
/// the cubic-spline pairs with 6 and 8 vanishing moments of Cohen, Daubechies and Feauveau (1992), built like the 1.x, 2.x
/// and 3.x pairs. <see cref="Decompose"/> and <see cref="Reconstruct"/> give the coefficients of PyWavelets' <c>dwt</c> and
/// <c>idwt</c>, and rebuild the signal for every type and boundary.
/// </para>
/// <para><b>For Beginners:</b> A wavelet transform splits a signal into a smooth half and a half with the details. These
/// wavelets are symmetric, so a feature in the signal keeps its place and its shape, which is useful for images and for
/// signals where the position of a feature matters. Putting the two halves together again gives the signal you started with.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
public class ReverseBiorthogonalWavelet<T> : WaveletFunctionBase<T>
{
    // The long low-pass filters of the 4.6 and 4.8 cubic-spline pairs, and the spline they belong to: sqrt(2) ((1 + z) / 2)^4.
    private static readonly double[] Spline46 =
    {
        0.0, 0.006042172202521769, -0.024168688810087074, -0.009494842032534208, 0.1588228121805722,
        -0.09615685476584644, -0.5061613970798235, 0.45316291518913265, 1.4501213286052246, 0.45316291518913265,
        -0.5061613970798235, -0.09615685476584644, 0.1588228121805722, -0.009494842032534208, -0.024168688810087074,
        0.006042172202521769
    };

    private static readonly double[] Spline48 =
    {
        0.0, -0.001359488745567398, 0.005437954982269592, 0.004682683456954371, -0.04592050873916544,
        0.01769493287881375, 0.18057463210965058, -0.15597435957081196, -0.48440957715074523, 0.488509622573885,
        1.3957417787825286, 0.488509622573885, -0.48440957715074523, -0.15597435957081196, 0.18057463210965058,
        0.01769493287881375, -0.04592050873916544, 0.004682683456954371, 0.005437954982269592, -0.001359488745567398
    };

    private static readonly double[] CubicSpline =
    {
        0.08838834764831845, 0.3535533905932738, 0.5303300858899107, 0.3535533905932738, 0.08838834764831845
    };

    // The filters that take the signal apart are stored backwards, so that applying them is a correlation.
    private readonly Vector<T> _decompositionLowPass;
    private readonly Vector<T> _decompositionHighPass;
    private readonly Vector<T> _reconstructionLowPass;
    private readonly Vector<T> _reconstructionHighPass;

    private readonly BoundaryHandlingMethod _boundaryMethod;
    private readonly int _chunkSize;
    private readonly WaveletType _waveletType;

    /// <summary>
    /// The wavelet as a function, made at the first call of <see cref="Calculate(T)"/>.
    /// </summary>
    private CompactWavelet? _function;

    /// <summary>
    /// Initializes a new instance of the <see cref="ReverseBiorthogonalWavelet{T}"/> class.
    /// </summary>
    /// <param name="waveletType">The wavelet. The default is <see cref="WaveletType.ReverseBior22"/>.</param>
    /// <param name="boundaryMethod">
    /// What the filters read outside the signal. <see cref="BoundaryHandlingMethod.Periodic"/>, the default, gives the fewest
    /// coefficients: half the length of the signal in each part (PyWavelets' <c>periodization</c>). The other two,
    /// <see cref="BoundaryHandlingMethod.Symmetric"/> (<c>reflect</c>) and <see cref="BoundaryHandlingMethod.ZeroPadding"/>
    /// (<c>zero</c>), need some more coefficients at the ends to rebuild the signal.
    /// </param>
    /// <param name="chunkSize">
    /// How many samples are filtered at a time. It limits the memory a long signal needs and doesn't change the result. The
    /// default is 1024.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">An argument has no valid value.</exception>
    public ReverseBiorthogonalWavelet(
        WaveletType waveletType = WaveletType.ReverseBior22,
        BoundaryHandlingMethod boundaryMethod = BoundaryHandlingMethod.Periodic,
        int chunkSize = 1024)
    {
        if (boundaryMethod is not (BoundaryHandlingMethod.Periodic or BoundaryHandlingMethod.Symmetric or BoundaryHandlingMethod.ZeroPadding))
        {
            throw new ArgumentOutOfRangeException(nameof(boundaryMethod), boundaryMethod, "Unknown boundary handling method.");
        }

        if (chunkSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(chunkSize), chunkSize, "The chunk size must be at least 1.");
        }

        _boundaryMethod = boundaryMethod;
        _chunkSize = chunkSize;
        _waveletType = waveletType;
        (_decompositionLowPass, _decompositionHighPass, _reconstructionLowPass, _reconstructionHighPass) = Filters(waveletType);
    }

    /// <summary>
    /// Calculates the value of the wavelet function that rebuilds a signal at point x.
    /// </summary>
    /// <param name="x">The point at which to evaluate the wavelet function.</param>
    /// <returns>The value of the wavelet function at point x; zero outside the support, which starts at 0.</returns>
    /// <remarks>
    /// <para>
    /// The value is exact up to rounding: it is the function that PyWavelets' <c>wavefun</c> (<c>psi_r</c>) approaches when
    /// its level grows, except that <c>wavefun</c> turns the sign of some of these wavelets around. The functions of the 2.2, 3.1 and 3.3 wavelets are not continuous and have no value at a single
    /// point; for them the result is what <c>wavefun</c> draws at its default level 8.
    /// </para>
    /// <para><b>For Beginners:</b> This gives the height of the wavelet at one point, for example to draw it.</para>
    /// </remarks>
    public override T Calculate(T x)
    {
        _function ??= new CompactWavelet(
            HostDoubles.Of(_reconstructionLowPass),
            HostDoubles.Of(_reconstructionHighPass),
            _waveletType is not (WaveletType.ReverseBior22 or WaveletType.ReverseBior31 or WaveletType.ReverseBior33));
        return NumOps.FromDouble(_function.Value(Convert.ToDouble(x)));
    }

    /// <summary>
    /// Splits a signal into its approximation (the smooth part) and its detail coefficients.
    /// </summary>
    /// <param name="input">The signal. It is not changed.</param>
    /// <returns>
    /// The two parts, each of half the signal's length for the periodic boundary and of
    /// <c>(input.Length + filter length - 1) / 2</c> values for the other two. A periodic signal of odd length is first
    /// continued by its last value, as in PyWavelets.
    /// </returns>
    /// <exception cref="ArgumentException">The signal is empty.</exception>
    public override (Vector<T> approximation, Vector<T> detail) Decompose(Vector<T> input)
    {
        if (input.Length == 0) throw new ArgumentException("The signal is empty.", nameof(input));

        int taps = _decompositionLowPass.Length;
        bool periodic = _boundaryMethod == BoundaryHandlingMethod.Periodic;
        int count = periodic ? (input.Length + 1) / 2 : (input.Length + taps - 1) / 2;
        var (extended, start) = Extend(input, taps);
        return (Filter(extended, _decompositionLowPass, start, count), Filter(extended, _decompositionHighPass, start, count));
    }

    /// <summary>
    /// One period of the signal continued beyond its ends, and the place in it where the first filter window starts.
    /// </summary>
    private (Vector<T> signal, int start) Extend(Vector<T> input, int taps)
    {
        var engine = AiDotNetEngine.Current;
        int n = input.Length;
        var signal = Tensor<T>.FromVector(input);
        switch (_boundaryMethod)
        {
            case BoundaryHandlingMethod.Periodic:
                return (n % 2 == 0 ? input : Join(signal, engine.TensorSlice(signal, new[] { n - 1 }, new[] { 1 })), 1 - taps / 2);

            case BoundaryHandlingMethod.Symmetric:
                // The mirror image without the two ends: they are not repeated.
                return (n <= 2 ? input : Join(signal, engine.TensorFlip(
                    engine.TensorSlice(signal, new[] { 1 }, new[] { n - 2 }), new[] { 0 })), 2 - taps);

            default:
                return (Join(new Tensor<T>(new[] { taps - 1 }), signal, new Tensor<T>(new[] { taps })), 1);
        }
    }

    private static Vector<T> Join(params Tensor<T>[] parts) => AiDotNetEngine.Current.TensorConcatenate(parts, 0).ToVector();

    private Vector<T> Filter(Vector<T> signal, Vector<T> filter, int start, int count)
    {
        int step = Math.Max(1, _chunkSize / 2);
        if (count <= step) return WaveletEngineOps<T>.PeriodicCorrelate(signal, filter, 2, count, start);

        var result = new Vector<T>(count);
        for (int first = 0; first < count; first += step)
        {
            var part = WaveletEngineOps<T>.PeriodicCorrelate(signal, filter, 2, Math.Min(step, count - first), start + 2 * first);
            AiDotNetEngine.Current.StridedScatter(result, part, first, 1);
        }

        return result;
    }

    /// <summary>
    /// Rebuilds the signal from the two parts that <see cref="Decompose"/> returned.
    /// </summary>
    /// <param name="approximation">The approximation coefficients.</param>
    /// <param name="detail">The detail coefficients.</param>
    /// <returns>The signal. When its length was odd, the result has one more value at the end, as in PyWavelets.</returns>
    /// <exception cref="ArgumentException">
    /// The parts have different lengths, or fewer values than this wavelet and boundary give for any signal.
    /// </exception>
    public Vector<T> Reconstruct(Vector<T> approximation, Vector<T> detail)
    {
        if (approximation.Length != detail.Length)
        {
            throw new ArgumentException(
                $"Approximation ({approximation.Length}) and detail ({detail.Length}) coefficients must have the same length.",
                nameof(detail));
        }

        int taps = _reconstructionLowPass.Length;
        bool periodic = _boundaryMethod == BoundaryHandlingMethod.Periodic;
        int length = periodic ? 2 * approximation.Length : 2 * approximation.Length - taps + 2;
        if (length <= 0)
        {
            throw new ArgumentException($"{approximation.Length} coefficients are too few for this wavelet and boundary.", nameof(approximation));
        }

        if (periodic)
        {
            // Decompose reads its windows from 1 - taps / 2 on, so the rebuilt signal starts that much later.
            var rotated = WaveletEngineOps<T>.PeriodicSynthesis(approximation, detail, _reconstructionLowPass, _reconstructionHighPass);
            var one = new Vector<T>(1) { [0] = NumOps.One };
            return WaveletEngineOps<T>.PeriodicCorrelate(rotated, one, 1, length, taps / 2 - 1);
        }

        // With enough zeros behind the coefficients the periodic synthesis can't wrap around.
        var zeros = new Tensor<T>(new[] { taps / 2 });
        return WaveletEngineOps<T>.PeriodicSynthesis(
            Join(Tensor<T>.FromVector(approximation), zeros), Join(Tensor<T>.FromVector(detail), zeros),
            _reconstructionLowPass, _reconstructionHighPass).GetSubVector(taps - 2, length);
    }

    /// <summary>
    /// Splits the signal, then the approximation again, and so on.
    /// </summary>
    /// <param name="input">The signal. It is not changed.</param>
    /// <param name="levels">How many times to split.</param>
    /// <returns>The last approximation and the details of every level, the finest first.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="levels"/> is negative.</exception>
    /// <remarks>
    /// <para>
    /// All levels are computed. When an approximation is shorter than the filters, the coefficients of the next levels are
    /// mostly made of what was assumed outside the signal; they still rebuild it.
    /// </para>
    /// <para><b>For Beginners:</b> Every level looks at slower changes than the one before, like looking at a landscape from
    /// further and further away.</para>
    /// </remarks>
    public (Vector<T> approximation, List<Vector<T>> details) DecomposeMultiLevel(Vector<T> input, int levels)
    {
        if (levels < 0) throw new ArgumentOutOfRangeException(nameof(levels), levels, "The number of levels can't be negative.");

        var details = new List<Vector<T>>();
        var approximation = input;
        for (int level = 0; level < levels; level++)
        {
            (approximation, var detail) = Decompose(approximation);
            details.Add(detail);
        }

        return (approximation, details);
    }

    /// <summary>
    /// Rebuilds the signal from the result of <see cref="DecomposeMultiLevel"/>.
    /// </summary>
    /// <param name="approximation">The last approximation.</param>
    /// <param name="details">The details of every level, the finest first.</param>
    /// <returns>The signal. When its length was odd, the result has one more value at the end, as in PyWavelets.</returns>
    /// <exception cref="ArgumentException">The lengths of the levels don't belong together.</exception>
    public Vector<T> ReconstructMultiLevel(Vector<T> approximation, List<Vector<T>> details)
    {
        for (int level = details.Count - 1; level >= 0; level--)
        {
            // A level of odd length comes back with one value too many.
            if (approximation.Length == details[level].Length + 1) approximation = approximation.GetSubVector(0, details[level].Length);
            approximation = Reconstruct(approximation, details[level]);
        }

        return approximation;
    }

    /// <summary>
    /// Gets the low-pass filter that rebuilds a signal, PyWavelets' <c>rec_lo</c>.
    /// </summary>
    /// <returns>A copy of the filter.</returns>
    public override Vector<T> GetScalingCoefficients() => _reconstructionLowPass.Clone();

    /// <summary>
    /// Gets the high-pass filter that rebuilds a signal, PyWavelets' <c>rec_hi</c>.
    /// </summary>
    /// <returns>A copy of the filter.</returns>
    public override Vector<T> GetWaveletCoefficients() => _reconstructionHighPass.Clone();

    /// <summary>
    /// The four filters of a wavelet: <c>dec_lo</c> and <c>dec_hi</c> backwards, <c>rec_lo</c> and <c>rec_hi</c>.
    /// </summary>
    private static (Vector<T> decLow, Vector<T> decHigh, Vector<T> recLow, Vector<T> recHigh) Filters(WaveletType type)
    {
        (int reconstruction, int decomposition) = type switch
        {
            WaveletType.ReverseBior11 => (1, 1),
            WaveletType.ReverseBior13 => (1, 3),
            WaveletType.ReverseBior22 => (2, 2),
            WaveletType.ReverseBior24 => (2, 4),
            WaveletType.ReverseBior26 => (2, 6),
            WaveletType.ReverseBior28 => (2, 8),
            WaveletType.ReverseBior31 => (3, 1),
            WaveletType.ReverseBior33 => (3, 3),
            WaveletType.ReverseBior35 => (3, 5),
            WaveletType.ReverseBior37 => (3, 7),
            WaveletType.ReverseBior39 => (3, 9),
            WaveletType.ReverseBior44 => (4, 4),
            WaveletType.ReverseBior46 => (4, 6),
            WaveletType.ReverseBior48 => (4, 8),
            WaveletType.ReverseBior55 => (5, 5),
            WaveletType.ReverseBior68 => (6, 8),
            _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unknown reverse biorthogonal wavelet."),
        };

        if (type is WaveletType.ReverseBior46 or WaveletType.ReverseBior48) return SplineFilters(type == WaveletType.ReverseBior46 ? Spline46 : Spline48);

        // The filters of rbioNr.Nd are those of biorNr.Nd backwards, with the two pairs exchanged.
        var pair = BiorthogonalWavelet<T>.GetFilterTaps(reconstruction, decomposition)
            ?? throw new InvalidOperationException($"bior{reconstruction}.{decomposition} has no filters.");
        return (pair.RecLo, pair.RecHi, WaveletEngineOps<T>.Reverse(pair.DecLo), WaveletEngineOps<T>.Reverse(pair.DecHi));
    }

    /// <summary>
    /// The filters of a cubic-spline pair from its long low-pass filter, with the signs and positions of the other pairs.
    /// </summary>
    private static (Vector<T> decLow, Vector<T> decHigh, Vector<T> recLow, Vector<T> recHigh) SplineFilters(double[] dual)
    {
        int taps = dual.Length;
        var spline = new double[taps];
        Array.Copy(CubicSpline, 0, spline, taps / 2 - 3, CubicSpline.Length);
        double[] recHigh = dual.Select((v, k) => k % 2 == 0 ? v : -v).ToArray();
        double[] decHighBackwards = spline.Select((v, k) => k % 2 == 0 ? -v : v).Reverse().ToArray();
        return (HostDoubles.ToVector<T>(spline), HostDoubles.ToVector<T>(recHigh),
            HostDoubles.ToVector<T>(Enumerable.Reverse(dual).ToArray()), HostDoubles.ToVector<T>(decHighBackwards));
    }
}
