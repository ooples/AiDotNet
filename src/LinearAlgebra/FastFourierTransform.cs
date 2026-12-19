namespace AiDotNet.LinearAlgebra;

/// <summary>
/// Implements the Fast Fourier Transform (FFT) algorithm for converting between time domain and frequency domain representations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> The Fast Fourier Transform is a mathematical technique that breaks down a signal (like sound or image data)
/// into its component frequencies. Think of it like analyzing a musical chord to identify which individual notes are being played.
/// 
/// For example, if you have audio data that represents a recording of multiple instruments playing together,
/// the FFT can help separate the different frequencies that make up that sound. This is useful in many applications
/// like audio processing, image compression, and pattern recognition.
/// </remarks>
public readonly struct FastFourierTransform<T>
{
    /// <summary>
    /// Provides operations for the numeric type T (addition, multiplication, etc.).
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the FastFourierTransform struct.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor prepares the FFT calculator by setting up the necessary
    /// mathematical operations for the specific number type you're using (like double or float).
    /// </remarks>
    public FastFourierTransform()
    {
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Performs a forward Fast Fourier Transform, converting from time domain to frequency domain.
    /// </summary>
    /// <param name="input">The input vector in time domain.</param>
    /// <returns>A vector of complex numbers representing the frequency domain.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes your original data (like a sound wave over time) and
    /// converts it to show which frequencies are present and how strong each frequency is.
    /// 
    /// For example, if your input represents a sound recording, the output will tell you which
    /// musical notes (frequencies) are present in that recording and how loud each note is.
    /// </remarks>
    public Vector<Complex<T>> Forward(Vector<T> input)
    {
        int n = input.Length;
        var real = input.AsSpan().ToArray();
        if (n <= 1)
        {
            return ToComplex(real, Zeros(n));
        }

        // The engine's complex FFT (radix-2 for powers of two, Bluestein otherwise), with a zero imaginary part.
        AiDotNetEngine.Current.FFT(new Tensor<T>(real, new[] { n }), new Tensor<T>(Zeros(n), new[] { n }),
            out Tensor<T> outReal, out Tensor<T> outImag);
        return ToComplex(outReal.ToArray(), outImag.ToArray());
    }

    /// <summary>
    /// Performs an inverse Fast Fourier Transform, converting from frequency domain back to time domain.
    /// </summary>
    /// <param name="input">The input vector in frequency domain (complex numbers).</param>
    /// <returns>A vector representing the time domain.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method does the opposite of the Forward method. It takes frequency information
    /// (which frequencies are present and how strong they are) and converts it back to the original form.
    /// 
    /// For example, if you have information about which musical notes are in a chord and how loud each note is,
    /// this method can reconstruct the actual sound wave of that chord.
    /// </remarks>
    public Vector<T> Inverse(Vector<Complex<T>> input)
    {
        // The real part of the normalised inverse transform.
        var (real, _) = InverseParts(input);
        return new Vector<T>(real);
    }

    /// <summary>
    /// The inverse transform with its complex result: x[t] = (1/N) Σ_k X[k] e^{2πikt/N}. <see cref="Inverse"/>
    /// keeps only the real part, which is all a spectrum with conjugate symmetry has; a spectrum without it (such as
    /// a reweighted one) needs the imaginary part too.
    /// </summary>
    /// <param name="input">The frequency-domain values.</param>
    /// <returns>The time-domain values, complex.</returns>
    internal Vector<Complex<T>> InverseComplex(Vector<Complex<T>> input)
    {
        var (real, imaginary) = InverseParts(input);
        return ToComplex(real, imaginary);
    }

    // x[t] = (1/N) Σ_k X[k] e^{2πikt/N}, split into real and imaginary parts.
    private (T[] Real, T[] Imaginary) InverseParts(Vector<Complex<T>> input)
    {
        int n = input.Length;
        var values = input.AsSpan();
        var real = new T[n];
        var imaginary = new T[n];
        for (int i = 0; i < n; i++)
        {
            real[i] = values[i].Real;
            imaginary[i] = values[i].Imaginary;
        }

        if (n <= 1)
        {
            // A length-1 transform is the identity, and 1/N = 1.
            return (real, imaginary);
        }

        // The engine's inverse FFT applies the 1/N normalisation.
        AiDotNetEngine.Current.IFFT(new Tensor<T>(real, new[] { n }), new Tensor<T>(imaginary, new[] { n }),
            out Tensor<T> outReal, out Tensor<T> outImag);
        return (outReal.ToArray(), outImag.ToArray());
    }

    // n numeric zeros. An empty result returns before _numOps is read, so a default instance can still transform an
    // empty input, as the earlier fill loop (which never ran for n = 0) allowed.
    private T[] Zeros(int n)
    {
        if (n == 0) return Array.Empty<T>();
        var zeros = new T[n];
        zeros.AsSpan().Fill(_numOps.Zero);
        return zeros;
    }

    private static Vector<Complex<T>> ToComplex(T[] real, T[] imaginary)
    {
        var values = new Complex<T>[real.Length];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = new Complex<T>(real[i], imaginary[i]);
        }

        return new Vector<Complex<T>>(values);
    }
}
