using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Extensions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Helper class for noise sampling operations in diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This static helper provides common noise sampling operations used throughout diffusion models,
/// ensuring consistent implementations and avoiding code duplication.
/// </para>
/// <para>
/// <b>For Beginners:</b> Diffusion models work by adding and removing noise from data.
/// This helper provides the mathematical operations needed for that process:
/// - Sampling Gaussian (bell-curve) noise
/// - Computing noise schedules
/// - Scaling noise for different timesteps
/// </para>
/// </remarks>
public static class DiffusionNoiseHelper<T>
{
    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Samples Gaussian noise from a standard normal distribution N(0, 1).
    /// </summary>
    /// <param name="shape">The shape of the noise tensor to generate.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <returns>A tensor filled with Gaussian noise.</returns>
    /// <remarks>
    /// <para>
    /// Uses the Box-Muller transform to convert uniform random numbers to Gaussian.
    /// The existing RandomHelper is used for thread-safe random number generation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This creates random "static" like you might see on an old TV.
    /// Each value is drawn from a bell curve (Gaussian distribution) centered at 0.
    /// Most values will be close to 0, with occasional larger positive or negative values.
    /// </para>
    /// </remarks>
    public static Tensor<T> SampleGaussian(int[] shape, int? seed = null)
    {
        var rng = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        return SampleGaussian(shape, rng);
    }

    /// <summary>
    /// Samples Gaussian noise using a provided random number generator.
    /// </summary>
    /// <param name="shape">The shape of the noise tensor to generate.</param>
    /// <param name="rng">The random number generator to use.</param>
    /// <returns>A tensor filled with Gaussian noise.</returns>
    public static Tensor<T> SampleGaussian(int[] shape, Random rng)
    {
        if (shape == null || shape.Length == 0)
            throw new ArgumentException("Shape must be a non-empty array.", nameof(shape));
        if (rng == null)
            throw new ArgumentNullException(nameof(rng));

        var tensor = new Tensor<T>(shape);
        FillGaussian(tensor.AsWritableSpan(), rng);
        return tensor;
    }

    /// <summary>
    /// Samples Gaussian noise as a Vector.
    /// </summary>
    /// <param name="length">The length of the vector to generate.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <returns>A vector filled with Gaussian noise.</returns>
    public static Vector<T> SampleGaussianVector(int length, int? seed = null)
    {
        var rng = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        return SampleGaussianVector(length, rng);
    }

    /// <summary>
    /// Samples Gaussian noise as a Vector using a provided random number generator.
    /// </summary>
    /// <param name="length">The length of the vector to generate.</param>
    /// <param name="rng">The random number generator to use.</param>
    /// <returns>A vector filled with Gaussian noise.</returns>
    public static Vector<T> SampleGaussianVector(int length, Random rng)
    {
        if (length <= 0)
            throw new ArgumentOutOfRangeException(nameof(length), "Length must be positive.");
        if (rng == null)
            throw new ArgumentNullException(nameof(rng));

        var vector = new Vector<T>(length);
        FillGaussian(vector.AsWritableSpan(), rng);
        return vector;
    }

    private static void FillGaussian(Span<T> destination, Random rng)
    {
        if (destination.IsEmpty)
            return;

        if (typeof(T) == typeof(double))
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i += 2)
            {
                var (z0, z1) = BoxMullerTransform(rng);
                Unsafe.Add(ref dst, i) = z0;
                if (i + 1 < destination.Length)
                    Unsafe.Add(ref dst, i + 1) = z1;
            }
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i += 2)
            {
                var (z0, z1) = BoxMullerTransform(rng);
                Unsafe.Add(ref dst, i) = (float)z0;
                if (i + 1 < destination.Length)
                    Unsafe.Add(ref dst, i + 1) = (float)z1;
            }
            return;
        }

        int chunkCapacity = ConversionsHelper.ConversionChunkSize & ~1;
        var buffer = new double[Math.Min(destination.Length, chunkCapacity)];
        for (int offset = 0; offset < destination.Length; offset += buffer.Length)
        {
            int count = Math.Min(buffer.Length, destination.Length - offset);
            for (int i = 0; i < count; i += 2)
            {
                var (z0, z1) = BoxMullerTransform(rng);
                buffer[i] = z0;
                if (i + 1 < count)
                    buffer[i + 1] = z1;
            }
            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(buffer, 0, count), destination.Slice(offset, count));
        }
    }

    /// <summary>
    /// Scales noise by a given factor.
    /// </summary>
    /// <param name="noise">The noise tensor to scale.</param>
    /// <param name="scale">The scaling factor.</param>
    /// <returns>Scaled noise tensor.</returns>
    public static Tensor<T> ScaleNoise(Tensor<T> noise, double scale)
    {
        var scaleT = NumOps.FromDouble(scale);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.TensorMultiplyScalar(noise, scaleT);
    }

    /// <summary>
    /// Adds noise to a signal at a specified timestep using the scheduler's noise schedule.
    /// </summary>
    /// <param name="signal">The clean signal.</param>
    /// <param name="noise">The noise to add.</param>
    /// <param name="sqrtAlphaCumprod">The square root of cumulative alpha at this timestep.</param>
    /// <param name="sqrtOneMinusAlphaCumprod">The square root of (1 - cumulative alpha) at this timestep.</param>
    /// <returns>The noisy signal: sqrt(alpha_cumprod) * signal + sqrt(1 - alpha_cumprod) * noise.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how we add noise during training:
    /// - At timestep 0: Almost no noise (mostly signal)
    /// - At timestep T: Almost all noise (almost no signal)
    /// - The alphas control this blend based on timestep
    /// </para>
    /// </remarks>
    public static Tensor<T> AddNoise(Tensor<T> signal, Tensor<T> noise, T sqrtAlphaCumprod, T sqrtOneMinusAlphaCumprod)
    {
        // noisy = sqrt(alpha_cumprod) * signal + sqrt(1 - alpha_cumprod) * noise, in the signal's shape
        var engine = AiDotNetEngine.Current;
        if (TryLinearBlend(engine, signal, noise, sqrtAlphaCumprod, sqrtOneMinusAlphaCumprod, out var fast))
        {
            return fast;
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var scaledSignal = engine.TensorMultiplyScalar(signal, sqrtAlphaCumprod);
        var scaledNoise = engine.TensorMultiplyScalar(noise.Reshape(signal._shape), sqrtOneMinusAlphaCumprod);
        return engine.TensorAdd(scaledSignal, scaledNoise);
    }

    /// <summary>
    /// Computes sinusoidal timestep embeddings (like in Transformers).
    /// </summary>
    /// <param name="timesteps">Array of timesteps to embed.</param>
    /// <param name="embeddingDim">The dimension of each embedding.</param>
    /// <returns>Tensor of shape [batchSize, embeddingDim] containing the embeddings.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This converts timestep numbers (like 100, 500, 999) into
    /// high-dimensional vectors that the neural network can understand. The sinusoidal
    /// pattern helps the network distinguish between nearby and distant timesteps.
    /// </para>
    /// </remarks>
    public static Tensor<T> ComputeTimestepEmbeddings(int[] timesteps, int embeddingDim)
    {
        if (timesteps == null || timesteps.Length == 0)
            throw new ArgumentException("Timesteps must be a non-empty array.", nameof(timesteps));
        if (embeddingDim <= 0 || embeddingDim % 2 != 0)
            throw new ArgumentException("Embedding dimension must be positive and even.", nameof(embeddingDim));

        var halfDim = embeddingDim / 2;
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ComputeTimestepEmbeddingsCpu(timesteps, embeddingDim, halfDim);
        }

        var steps = new Tensor<int>((int[])timesteps.Clone(), new[] { timesteps.Length }).Cast<double>();

        // [batch, embeddingDim] = [sin(t * freq) | cos(t * freq)]
        return SinusoidalEmbedding(steps, halfDim);
    }

    /// <summary>
    /// Computes sinusoidal embedding for a single timestep.
    /// </summary>
    /// <param name="timestep">The timestep to embed.</param>
    /// <param name="embeddingDim">The dimension of the embedding.</param>
    /// <returns>Vector of length embeddingDim containing the embedding.</returns>
    public static Vector<T> ComputeTimestepEmbedding(int timestep, int embeddingDim)
    {
        if (embeddingDim <= 0 || embeddingDim % 2 != 0)
            throw new ArgumentException("Embedding dimension must be positive and even.", nameof(embeddingDim));

        var halfDim = embeddingDim / 2;
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(embeddingDim);
            double logScale = Math.Log(10000.0) / (halfDim - 1);
            double stepVal = timestep;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < halfDim; i++)
                {
                    double angle = stepVal * Math.Exp(i * -logScale);
                    Unsafe.Add(ref dst, i) = Math.Sin(angle);
                    Unsafe.Add(ref dst, halfDim + i) = Math.Cos(angle);
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < halfDim; i++)
                {
                    double angle = stepVal * Math.Exp(i * -logScale);
                    Unsafe.Add(ref dst, i) = (float)Math.Sin(angle);
                    Unsafe.Add(ref dst, halfDim + i) = (float)Math.Cos(angle);
                }
            }
            return result;
        }

        var step = new Tensor<double>(new[] { 1 });
        step.SetFlat(0, timestep);

        return SinusoidalEmbedding(step, halfDim).ToVector();
    }

    /// <summary>
    /// Sinusoidal embeddings of the given timesteps: row b is
    /// [sin(t_b * f_0), ..., sin(t_b * f_{h-1}), cos(t_b * f_0), ..., cos(t_b * f_{h-1})] with
    /// f_i = exp(-i * ln(10000) / (h - 1)). The angles are formed in double and only the sines and cosines are
    /// converted to <typeparamref name="T"/>: in a narrow T such as Half, t * f_i is off by up to half a radian.
    /// </summary>
    private static Tensor<T> SinusoidalEmbedding(Tensor<double> steps, int halfDim)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var engine = AiDotNetEngine.Current;
        var logScale = Math.Log(10000.0) / (halfDim - 1);
        var exponents = engine.TensorMultiplyScalar(engine.TensorArange<double>(0, halfDim, 1), -logScale);
        var angles = engine.TensorOuter(steps, engine.TensorExp(exponents));
        return engine.TensorConcatenate(new[] { engine.TensorSin(angles), engine.TensorCos(angles) }, 1).Cast<T>();
    }

    /// <summary>
    /// Computes the signal-to-noise ratio (SNR) for a given timestep.
    /// </summary>
    /// <param name="alphaCumprod">The cumulative alpha product at this timestep.</param>
    /// <returns>The SNR value: alpha / (1 - alpha).</returns>
    public static T ComputeSNR(T alphaCumprod)
    {
        var oneMinusAlpha = NumOps.Subtract(NumOps.One, alphaCumprod);
        if (!NumOps.GreaterThan(oneMinusAlpha, NumOps.Zero))
        {
            // Avoid division by zero
            return NumOps.FromDouble(1e10);
        }
        return NumOps.Divide(alphaCumprod, oneMinusAlpha);
    }

    /// <summary>
    /// Linearly interpolates between two noise tensors.
    /// </summary>
    /// <param name="noise1">First noise tensor.</param>
    /// <param name="noise2">Second noise tensor.</param>
    /// <param name="t">Interpolation factor (0 = noise1, 1 = noise2).</param>
    /// <returns>Interpolated noise tensor.</returns>
    public static Tensor<T> LerpNoise(Tensor<T> noise1, Tensor<T> noise2, double t)
    {
        t = MathPolyfill.Clamp(t, 0.0, 1.0);
        var engine = AiDotNetEngine.Current;
        if (TryLinearBlendDouble(engine, noise1, noise2, 1.0 - t, t, out var fast))
        {
            return fast;
        }

        var tVal = NumOps.FromDouble(t);
        var oneMinusT = NumOps.FromDouble(1.0 - t);

        // result = (1 - t) * noise1 + t * noise2, in noise1's shape
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return engine.TensorAdd(
            engine.TensorMultiplyScalar(noise1, oneMinusT),
            engine.TensorMultiplyScalar(noise2.Reshape(noise1._shape), tVal));
    }

    /// <summary>
    /// Spherical linear interpolation between two noise tensors.
    /// </summary>
    /// <param name="noise1">First noise tensor.</param>
    /// <param name="noise2">Second noise tensor.</param>
    /// <param name="t">Interpolation factor (0 = noise1, 1 = noise2).</param>
    /// <returns>Spherically interpolated noise tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> SLERP is like traveling on the surface of a sphere instead of
    /// cutting through it. For noise interpolation, this often gives smoother transitions
    /// between different random seeds.
    /// </para>
    /// </remarks>
    public static Tensor<T> SlerpNoise(Tensor<T> noise1, Tensor<T> noise2, double t)
    {
        t = MathPolyfill.Clamp(t, 0.0, 1.0);
        var engine = AiDotNetEngine.Current;

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && noise1 is not SparseTensor<T> && noise2 is not SparseTensor<T>
            && noise1.IsContiguous && noise2.IsContiguous
            && !noise1.HasPendingGpuData && !noise2.HasPendingGpuData
            && noise1.Length == noise2.Length)
        {
            return SlerpNoiseCpu(noise1, noise2, t);
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

        // Compute norms and dot product over the flattened tensors
        var flat2 = noise2.Reshape(noise1._shape);
        // A narrow T (Half, BFloat16) is reduced in float: its sums overflow past 65504.
        var (squared1, squared2, dot) = typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)
            ? Products(engine, noise1.Cast<float>(), flat2.Cast<float>())
            : Products(engine, noise1, flat2);
        double norm1 = Math.Sqrt(squared1);
        double norm2 = Math.Sqrt(squared2);

        // Normalize dot product
        dot = dot / (norm1 * norm2 + 1e-10);
        dot = MathPolyfill.Clamp(dot, -1.0, 1.0);

        // Nearly parallel or nearly opposite noise falls back to linear interpolation
        if (!TrySlerpScales(dot, t, out var scale1, out var scale2))
        {
            return LerpNoise(noise1, noise2, t);
        }

        return engine.TensorAdd(
            engine.TensorMultiplyScalar(noise1, NumOps.FromDouble(scale1)),
            engine.TensorMultiplyScalar(flat2, NumOps.FromDouble(scale2)));
    }

    /// <summary>The sums a.a, b.b and a.b over the flattened tensors.</summary>
    private static (double AA, double BB, double AB) Products<TValue>(IEngine engine, Tensor<TValue> a, Tensor<TValue> b)
    {
        var ops = MathHelper.GetNumericOperations<TValue>();
        return (
            ops.ToDouble(engine.TensorSum(engine.TensorMultiply(a, a))),
            ops.ToDouble(engine.TensorSum(engine.TensorMultiply(b, b))),
            ops.ToDouble(engine.TensorSum(engine.TensorMultiply(a, b))));
    }

    /// <summary>
    /// Box-Muller transform to convert uniform random numbers to Gaussian.
    /// </summary>
    /// <param name="rng">The random number generator.</param>
    /// <returns>A pair of independent standard normal random values.</returns>
    private static (double z0, double z1) BoxMullerTransform(Random rng)
    {
        return (rng.NextGaussian(), rng.NextGaussian());
    }

    private static bool TryLinearBlend(IEngine engine, Tensor<T> a, Tensor<T> b, T weightA, T weightB, out Tensor<T> result)
    {
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive
            && a is not SparseTensor<T> && b is not SparseTensor<T>
            && a.IsContiguous && b.IsContiguous
            && !a.HasPendingGpuData && !b.HasPendingGpuData
            && a.Length == b.Length)
        {
            if (typeof(T) == typeof(double))
            {
                result = LinearBlendDouble(a, b, Unsafe.As<T, double>(ref weightA), Unsafe.As<T, double>(ref weightB));
                return true;
            }
            if (typeof(T) == typeof(float))
            {
                result = LinearBlendFloat(a, b, Unsafe.As<T, float>(ref weightA), Unsafe.As<T, float>(ref weightB));
                return true;
            }
        }

        result = a;
        return false;
    }

    private static bool TryLinearBlendDouble(IEngine engine, Tensor<T> a, Tensor<T> b, double weightA, double weightB, out Tensor<T> result)
    {
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive
            && a is not SparseTensor<T> && b is not SparseTensor<T>
            && a.IsContiguous && b.IsContiguous
            && !a.HasPendingGpuData && !b.HasPendingGpuData
            && a.Length == b.Length)
        {
            if (typeof(T) == typeof(double))
            {
                result = LinearBlendDouble(a, b, weightA, weightB);
                return true;
            }
            if (typeof(T) == typeof(float))
            {
                result = LinearBlendFloat(a, b, (float)weightA, (float)weightB);
                return true;
            }
        }

        result = a;
        return false;
    }

    private static Tensor<T> LinearBlendDouble(Tensor<T> a, Tensor<T> b, double wa, double wb)
    {
        var result = new Tensor<T>((int[])a._shape.Clone());
        int n = a.Length;
        if (n > 0)
        {
            ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
            ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref rd, i) = wa * Unsafe.Add(ref ra, i) + wb * Unsafe.Add(ref rb, i);
            }
        }
        return result;
    }

    private static Tensor<T> LinearBlendFloat(Tensor<T> a, Tensor<T> b, float wa, float wb)
    {
        var result = new Tensor<T>((int[])a._shape.Clone());
        int n = a.Length;
        if (n > 0)
        {
            ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
            ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref rd, i) = wa * Unsafe.Add(ref ra, i) + wb * Unsafe.Add(ref rb, i);
            }
        }
        return result;
    }

    /// <summary>
    /// The spherical weights for a normalized dot product, or false when the angle is within 1e-6 of 0 or of
    /// pi: there sin(theta) is too small to divide by (at theta = pi it is about 1.2e-16, which would scale the
    /// noise by ~1e16), so the caller interpolates linearly. Both the CPU and the engine path use this rule.
    /// </summary>
    private static bool TrySlerpScales(double dot, double t, out double scale1, out double scale2)
    {
        double theta = Math.Acos(dot);
        if (theta < 1e-6 || Math.PI - theta < 1e-6)
        {
            scale1 = 0.0;
            scale2 = 0.0;
            return false;
        }

        double sinTheta = Math.Sin(theta);
        scale1 = Math.Sin((1.0 - t) * theta) / sinTheta;
        scale2 = Math.Sin(t * theta) / sinTheta;
        return true;
    }

    private static Tensor<T> SlerpNoiseCpu(Tensor<T> noise1, Tensor<T> noise2, double t)
    {
        int n = noise1.Length;
        double aa = 0.0;
        double bb = 0.0;
        double ab = 0.0;
        if (n > 0)
        {
            if (typeof(T) == typeof(double))
            {
                ref double r1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(noise1.AsSpan()));
                ref double r2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(noise2.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v1 = Unsafe.Add(ref r1, i);
                    double v2 = Unsafe.Add(ref r2, i);
                    aa += v1 * v1;
                    bb += v2 * v2;
                    ab += v1 * v2;
                }
            }
            else
            {
                ref float r1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(noise1.AsSpan()));
                ref float r2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(noise2.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v1 = Unsafe.Add(ref r1, i);
                    double v2 = Unsafe.Add(ref r2, i);
                    aa += v1 * v1;
                    bb += v2 * v2;
                    ab += v1 * v2;
                }
            }
        }

        double dot = ab / (Math.Sqrt(aa) * Math.Sqrt(bb) + 1e-10);
        dot = MathPolyfill.Clamp(dot, -1.0, 1.0);
        if (!TrySlerpScales(dot, t, out double scale1, out double scale2))
        {
            scale1 = 1.0 - t;
            scale2 = t;
        }

        return typeof(T) == typeof(double)
            ? LinearBlendDouble(noise1, noise2, scale1, scale2)
            : LinearBlendFloat(noise1, noise2, (float)scale1, (float)scale2);
    }

    private static Tensor<T> ComputeTimestepEmbeddingsCpu(int[] timesteps, int embeddingDim, int halfDim)
    {
        int batch = timesteps.Length;
        var result = new Tensor<T>(new[] { batch, embeddingDim });
        double logScale = Math.Log(10000.0) / (halfDim - 1);
        double[] freqs = ArrayPool<double>.Shared.Rent(halfDim);
        try
        {
            for (int i = 0; i < halfDim; i++)
            {
                freqs[i] = Math.Exp(i * -logScale);
            }

            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < batch; b++)
                {
                    double stepVal = timesteps[b];
                    int rowOffset = b * embeddingDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        double angle = stepVal * freqs[i];
                        Unsafe.Add(ref dst, rowOffset + i) = Math.Sin(angle);
                        Unsafe.Add(ref dst, rowOffset + halfDim + i) = Math.Cos(angle);
                    }
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < batch; b++)
                {
                    double stepVal = timesteps[b];
                    int rowOffset = b * embeddingDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        double angle = stepVal * freqs[i];
                        Unsafe.Add(ref dst, rowOffset + i) = (float)Math.Sin(angle);
                        Unsafe.Add(ref dst, rowOffset + halfDim + i) = (float)Math.Cos(angle);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(freqs);
        }

        return result;
    }
}
