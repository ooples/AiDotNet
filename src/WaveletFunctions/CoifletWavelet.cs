namespace AiDotNet.WaveletFunctions;

/// <summary>
/// Implements Coiflet wavelets, which are compactly supported wavelets with a high number of vanishing moments
/// for both the wavelet and scaling functions.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Coiflet wavelets were designed by Ingrid Daubechies at the request of Ronald Coifman. They are distinguished
/// by having vanishing moments for both the wavelet and scaling functions, which makes them more symmetric
/// than Daubechies wavelets and better suited for certain applications.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Coiflet wavelets are special mathematical tools designed to analyze signals with particular properties.
/// 
/// Key features of Coiflet wavelets:
/// - They're nearly symmetric (more symmetric than Daubechies wavelets)
/// - They have vanishing moments for both the wavelet and scaling functions
/// - They have compact support (affect only a limited region)
/// 
/// "Vanishing moments" means the wavelet can ignore certain polynomial trends in the data.
/// For example, a wavelet with 3 vanishing moments will be "blind" to constant, linear, and
/// quadratic trends, allowing it to focus on more complex patterns.
/// 
/// These properties make Coiflet wavelets particularly useful for:
/// - Signal compression
/// - Feature extraction
/// - Numerical analysis
/// - Applications where symmetry is important
/// 
/// The order parameter (1-5) controls how many vanishing moments the wavelet has,
/// with higher orders providing more vanishing moments but wider support.
/// </para>
/// </remarks>
public class CoifletWavelet<T> : WaveletFunctionBase<T>
{
    /// <summary>
    /// The order of the Coiflet wavelet.
    /// </summary>
    private readonly int _order;

    /// <summary>
    /// The wavelet as a function, made at the first call of <see cref="Calculate(T)"/>.
    /// </summary>
    private CompactWavelet? _function;

    /// <summary>
    /// Initializes a new instance of the CoifletWavelet class with the specified order.
    /// </summary>
    /// <param name="order">The order of the Coiflet wavelet. Default is 2.</param>
    /// <exception cref="ArgumentException">Thrown when the order is less than 1 or greater than 5.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The order parameter determines the properties of the Coiflet wavelet.
    /// 
    /// For Coiflet wavelets, the order N (1-5) means:
    /// - The wavelet has 2N vanishing moments
    /// - The scaling function has 2N-1 vanishing moments
    /// - The support width is 6N-1
    /// 
    /// In practical terms:
    /// - Order 1: Simplest, with 2 vanishing moments, support width of 5
    /// - Order 2: More vanishing moments (4), support width of 11
    /// - Order 3: Even more vanishing moments (6), support width of 17
    /// - And so on...
    /// 
    /// Higher orders create wavelets that:
    /// - Can ignore more complex polynomial trends
    /// - Are smoother
    /// - Have wider support (affect more neighboring points)
    /// 
    /// The default order of 2 provides a good balance for most applications.
    /// </para>
    /// </remarks>
    public CoifletWavelet(int order = 2)
    {
        if (order < 1 || order > 5)
            throw new ArgumentException("Order must be between 1 and 5.", nameof(order));

        _order = order;
    }

    /// <summary>
    /// Calculates the value of the Coiflet wavelet function at point x.
    /// </summary>
    /// <param name="x">The point at which to evaluate the wavelet function.</param>
    /// <returns>The value of the wavelet function at point x; zero outside the support, which starts at 0.</returns>
    /// <remarks>
    /// <para>
    /// The wavelet is <c>psi(x) = sqrt(2) * sum_k g[k] * phi(2x - k)</c>, with <c>g</c> the filter of
    /// <see cref="GetWaveletCoefficients"/> and <c>phi</c> the scaling function that the filter of
    /// <see cref="GetScalingCoefficients"/> defines. The value is exact up to rounding: it is the function that
    /// PyWavelets' <c>wavefun</c> approaches when its level grows.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This wavelet has no simple formula. It is defined by its filters, and this method works out its height at one
    /// point from them, for example to draw the wavelet or to use it as a kernel.
    /// </para>
    /// </remarks>
    public override T Calculate(T x)
    {
        _function ??= new CompactWavelet(HostDoubles.Of(GetScalingCoefficients()), HostDoubles.Of(GetWaveletCoefficients()));
        return NumOps.FromDouble(_function.Value(Convert.ToDouble(x)));
    }

    /// <summary>
    /// Decomposes an input signal into approximation and detail coefficients using the Coiflet wavelet.
    /// </summary>
    /// <param name="input">The input signal vector to decompose.</param>
    /// <returns>A tuple containing the approximation coefficients and detail coefficients.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method performs one level of wavelet decomposition on your signal, splitting it into:
    /// 
    /// - Approximation coefficients: Represent the low-frequency components (the overall shape)
    /// - Detail coefficients: Represent the high-frequency components (the fine details)
    /// 
    /// The process works like this:
    /// 1. The input signal is convolved (filtered) with a low-pass filter to get the approximation
    /// 2. The input signal is convolved with a high-pass filter to get the details
    /// 3. Both results are downsampled (every other value is kept)
    /// 
    /// What makes Coiflet wavelets special for this task is:
    /// - Their near symmetry reduces phase distortion
    /// - Their vanishing moments allow them to ignore polynomial trends
    /// - Their compact support makes computation efficient
    /// 
    /// The result has half the length of the original signal (due to downsampling),
    /// which makes wavelet decomposition efficient for compression and multi-resolution analysis.
    /// </para>
    /// </remarks>
    public override (Vector<T> approximation, Vector<T> detail) Decompose(Vector<T> input)
    {
        var lowPass = GetScalingCoefficients();
        var highPass = GetWaveletCoefficients();

        // Periodic analysis, as in DaubechiesWavelet/SymletWavelet (pywt mode='periodization'):
        // a[i] = sum_j h[j] x[(2i + j) mod n], d[i] = sum_j g[j] x[(2i + j) mod n]. Linear convolution with
        // truncation lost the filter delay and the edges, so Reconstruct could not invert it. An odd-length
        // signal gets its last sample repeated first, as PyWavelets does.
        if (input.Length % 2 != 0)
        {
            var padded = new Vector<T>(input.Length + 1);
            input.AsSpan().CopyTo(padded.AsWritableSpan());
            padded.AsWritableSpan()[input.Length] = input.AsSpan()[input.Length - 1];
            input = padded;
        }

        int halfLength = input.Length / 2;
        var approximation = WaveletEngineOps<T>.PeriodicCorrelate(input, lowPass, 2, halfLength);
        var detail = WaveletEngineOps<T>.PeriodicCorrelate(input, highPass, 2, halfLength);
        return (approximation, detail);
    }

    /// <summary>
    /// Reconstructs the original signal from approximation and detail coefficients.
    /// </summary>
    /// <param name="approximation">The approximation coefficients from decomposition.</param>
    /// <param name="detail">The detail coefficients from decomposition.</param>
    /// <returns>The reconstructed signal.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method reverses the decomposition process to get back the original signal.
    ///
    /// The reconstruction process for Coiflet wavelets:
    /// 1. Upsample the approximation and detail coefficients by inserting zeros
    /// 2. Convolve with the time-reversed reconstruction filters
    /// 3. Add the results together
    ///
    /// For orthogonal wavelets like Coiflets, perfect reconstruction is guaranteed when:
    /// - The filters satisfy the orthogonality conditions
    /// - The signal length is compatible with the filter length
    ///
    /// This is the inverse of the Decompose method, so:
    /// Reconstruct(Decompose(signal)) should equal the original signal.
    /// </para>
    /// </remarks>
    public Vector<T> Reconstruct(Vector<T> approximation, Vector<T> detail)
    {
        if (approximation.Length != detail.Length)
        {
            throw new ArgumentException(
                $"Approximation ({approximation.Length}) and detail ({detail.Length}) bands must have the same length.",
                nameof(detail));
        }

        // The orthogonal inverse is the adjoint of the periodic analysis in Decompose.
        return WaveletEngineOps<T>.PeriodicSynthesis(approximation, detail, GetScalingCoefficients(), GetWaveletCoefficients());
    }

    /// <summary>
    /// Gets the scaling function coefficients for the Coiflet wavelet.
    /// </summary>
    /// <returns>A vector of scaling function coefficients.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The scaling coefficients are the filter weights used to extract the low-frequency
    /// components (approximation) from a signal.
    ///
    /// For Coiflet wavelets, these coefficients:
    /// - Are carefully designed to have specific vanishing moments
    /// - Are nearly symmetric (more symmetric than Daubechies wavelets)
    /// - Create a low-pass filter that captures the overall shape of the signal
    /// 
    /// These coefficients are pre-calculated for each order and have been designed to
    /// satisfy specific mathematical properties that make Coiflet wavelets useful for
    /// signal analysis.
    /// 
    /// Their squares add up to 1, so the decomposition preserves the energy of the signal.
    /// </para>
    /// </remarks>
    public override Vector<T> GetScalingCoefficients()
    {
        // The table holds PyWavelets' dec_lo. As in the other classes, the filter is its rec_lo, the same values backwards.
        return WaveletEngineOps<T>.Reverse(HostDoubles.ToVector<T>(GetCoifletCoefficients(_order)));
    }

    /// <summary>
    /// Gets the wavelet function coefficients for the Coiflet wavelet.
    /// </summary>
    /// <returns>A vector of wavelet function coefficients.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The wavelet coefficients are the filter weights used to extract the high-frequency
    /// components (details) from a signal.
    /// 
    /// For Coiflet wavelets, these coefficients are derived from the scaling coefficients using
    /// the quadrature mirror filter relationship:
    /// 
    /// g[n] = (-1)^n * h[L-1-n]
    /// 
    /// Where:
    /// - g[n] are the wavelet coefficients
    /// - h[n] are the scaling coefficients
    /// - L is the length of the filter
    /// - n is the index
    /// 
    /// This relationship ensures that:
    /// - The wavelet filter captures frequencies that the scaling filter misses
    /// - Together, they cover the entire frequency spectrum without gaps
    /// - The decomposition preserves the energy of the signal
    /// 
    /// The alternating signs ((-1)^n) create the oscillating nature that is characteristic of wavelets.
    /// </para>
    /// </remarks>
    public override Vector<T> GetWaveletCoefficients()
    {
        return WaveletEngineOps<T>.QuadratureMirror(GetScalingCoefficients());
    }

    /// <summary>
    /// Gets the pre-calculated coefficients for the Coiflet wavelet of the specified order.
    /// </summary>
    /// <param name="order">The order of the Coiflet wavelet (1-5).</param>
    /// <returns>An array of Coiflet coefficients.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the order is not supported.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides the pre-calculated coefficients for Coiflet wavelets of different orders.
    /// 
    /// These coefficients were derived by Ingrid Daubechies to satisfy specific mathematical
    /// properties, particularly having vanishing moments for both the wavelet and scaling functions.
    /// 
    /// The number of coefficients depends on the order:
    /// - Order 1: 6 coefficients
    /// - Order 2: 12 coefficients
    /// - Order 3: 18 coefficients
    /// - Order 4: 24 coefficients
    /// - Order 5: 30 coefficients
    /// 
    /// The general pattern is 6N coefficients for order N.
    /// 
    /// These coefficients are the foundation of the Coiflet wavelet transform and determine
    /// the wavelet's properties like smoothness, symmetry, and frequency response.
    /// </para>
    /// </remarks>
    private static double[] GetCoifletCoefficients(int order)
    {
        return order switch
        {
            1 => [
                    -0.015655728135791993, -0.07273261951252645, 0.3848648468648578,
                    0.8525720202116004, 0.3378976624574818, -0.07273261951252645
                ],
            2 => [
                    -0.000720549445520347, -0.0018232088709110323, 0.005611434819368834,
                    0.02368017194684777, -0.05943441864643109, -0.07648859907828076,
                    0.4170051844232391, 0.8127236354494135, 0.3861100668227629,
                    -0.0673725547237256, -0.04146493678687178, 0.01638733646320364
                ],
            3 => [
                    -3.459977319727278e-05, -7.0983302506379e-05, 0.0004662169598204029,
                    0.0011175187708306303, -0.0025745176881367972, -0.009007976136730624,
                    0.015880544863669452, 0.03455502757329774, -0.08230192710629983,
                    -0.07179982161915484, 0.42848347637737, 0.7937772226260872,
                    0.40517690240911824, -0.06112339000297255, -0.06577191128146936,
                    0.023452696142077168, 0.007782596425672746, -0.003793512864380802
                ],
            4 => [
                    -1.7849909144933469e-06, -3.259647940030751e-06, 3.1229861599195265e-05,
                    6.233885431278719e-05, -0.0002599743371222568, -0.0005890202246332165,
                    0.0012665610789256603, 0.0037514346971460866, -0.0056582838001308835,
                    -0.015211728187697211, 0.02508225333794961, 0.03933442260558915,
                    -0.09622042453595264, -0.06662747236681717, 0.43438603311435653,
                    0.7822389344242826, 0.41530842700068227, -0.05607731960356926,
                    -0.08126671024919373, 0.02668230466960483, 0.01606894713157503,
                    -0.007346167936268051, -0.001629492425226786, 0.000892313902537003
                ],
            5 => [
                    -9.604010112767894e-08, -1.6237995172048338e-07, 2.0612203985788783e-06,
                    3.7007277113394796e-06, -2.1270221672515614e-05, -4.12198619242655e-05,
                    0.00014035632812373243, 0.0003018579416682448, -0.0006375589261258812,
                    -0.0016616273039298788, 0.0024315754425382886, 0.006761520220620417,
                    -0.009159507338676163, -0.019758391600965465, 0.032674799467057355,
                    0.041287530472117834, -0.10556315130733723, -0.06203775157498196,
                    0.4379823066591634, 0.7742936228603274, 0.42157126673075435,
                    -0.052046670253554764, -0.09192158806008609, 0.028169744270532353,
                    0.023408322118927783, -0.010131584846900276, -0.00415931262757864,
                    0.0021782943778456947, 0.0003585777411617577, -0.000212081862067494
                ],
            _ => throw new ArgumentOutOfRangeException(nameof(order), "Unsupported Coiflet order."),
        };
    }
}
