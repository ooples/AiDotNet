namespace AiDotNet.Initialization;

/// <summary>
/// Base class for initialization strategies providing common functionality.
/// </summary>
/// <remarks>
/// <para>
/// This abstract base class provides shared implementation for all initialization strategies,
/// including common helper methods for weight initialization patterns like Xavier/Glorot
/// and He initialization.
/// </para>
/// <para><b>For Beginners:</b> This base class contains the shared code that all initialization
/// strategies need, avoiding duplication and ensuring consistent behavior across different
/// initialization methods.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class InitializationStrategyBase<T> : IInitializationStrategy<T>
{
    /// <summary>
    /// The numeric operations helper for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Random number generator used for sampling weights. By default this is
    /// <see cref="RandomHelper.ThreadSafeRandom"/> (non-deterministic across
    /// process instances) — pass a seeded <see cref="Random"/> to the
    /// constructor when reproducible initialization is required.
    /// </summary>
    /// <remarks>
    /// Not <c>readonly</c> so <see cref="WithSeededRandom"/> can swap it on a CLONE. It is never
    /// reassigned on a live instance.
    /// </remarks>
    protected Random Random;

    /// <summary>Fixed work size used by deterministic parallel initialization.</summary>
    internal const int ParallelInitializationThreshold = 1 << 18;

    /// <summary>Computes a ceiling division without overflowing near <see cref="int.MaxValue"/>.</summary>
    internal static int GetParallelChunkCount(int length) =>
        1 + ((length - 1) / ParallelInitializationThreshold);

    /// <summary>Caps a chunk's exclusive end using widened addition.</summary>
    internal static int GetParallelChunkEnd(int chunkStart, int length) =>
        (int)Math.Min((long)chunkStart + ParallelInitializationThreshold, length);

    /// <summary>
    /// Initializes a new instance of the <see cref="InitializationStrategyBase{T}"/> class
    /// using the framework's default thread-safe non-deterministic RNG. Use the
    /// other overload when reproducibility is required.
    /// </summary>
    protected InitializationStrategyBase()
        : this(rng: null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="InitializationStrategyBase{T}"/> class
    /// using the supplied <see cref="Random"/> (for reproducible / seeded
    /// initialization). Pass <c>null</c> to fall back to the framework's
    /// default non-deterministic RNG.
    /// </summary>
    protected InitializationStrategyBase(Random? rng)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Random = rng ?? RandomHelper.ThreadSafeRandom;
    }

    /// <summary>
    /// Returns an instance of this strategy that samples from the supplied
    /// (typically seeded) <see cref="Random"/>, preserving the strategy's
    /// distribution. Used by <c>LayerBase.InitializeLayerWeights</c> to make a
    /// non-lazy strategy (e.g. He) reproducible when the layer has a pinned
    /// <c>RandomSeed</c>. The base returns <c>this</c> (no re-seed support);
    /// strategies whose constructor accepts a <see cref="Random"/> override this
    /// to return a fresh seeded copy.
    /// </summary>
    public virtual IInitializationStrategy<T> WithSeededRandom(Random rng)
    {
        if (rng is null) throw new ArgumentNullException(nameof(rng));

        // THE DEFAULT USED TO BE `=> this`, WHICH SILENTLY THREW THE SEED AWAY.
        //
        // Callers ask for this when they need reproducible initialization -- LayerBase's
        // InitializeLayerWeights does exactly that whenever a layer carries a RandomSeed:
        //
        //     seeded = sb.WithSeededRandom(rng)
        //
        // and then initializes from the result. Returning `this` unchanged meant the strategy kept
        // drawing from RandomHelper.ThreadSafeRandom, a per-thread generator whose position depends
        // on every draw made before it. Weight init therefore depended on how much unrelated work
        // ran first on the same thread, so the SAME architecture at the SAME seed produced
        // DIFFERENT weights -- the reproducibility the seed was requested for, silently absent.
        //
        // Only 3 of the 13 strategies overrode it (Eager, He, Normal), so the other ten inherited
        // the no-op. Measured on Dessurt: initial parameter sums of 3.27575872 running alone versus
        // 0.739498765 with a single sibling fixture ahead of it, which moved its training loss from
        // 4.80392122 to 0.0138604036 and flipped a passing invariant to failing purely on ordering.
        // That is the same signature recorded across the codebase for GLaMM, TemplateNER, WavLMSER,
        // SeACo, SAM2 and TOTEM, each of which was worked around individually by pinning an init
        // seed in the test scaffold. They share this one cause.
        //
        // Cloning rather than mutating: a strategy instance can be shared by several layers, and
        // reseeding in place would change initialization for whichever layers happen to run later.
        // MemberwiseClone carries each strategy's own configuration (fan-in mode, gain, bounds)
        // across without this base needing to know what any of them are, so a derived strategy that
        // adds state keeps working and cannot silently lose the seed by forgetting to override.
        var seeded = (InitializationStrategyBase<T>)MemberwiseClone();
        seeded.Random = rng;
        return seeded;
    }

    /// <inheritdoc />
    public abstract bool IsLazy { get; }

    /// <inheritdoc />
    public abstract bool LoadFromExternal { get; }

    /// <inheritdoc />
    public abstract void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize);

    /// <inheritdoc />
    public abstract void InitializeBiases(Tensor<T> biases);

    /// <summary>
    /// Initializes weights using Xavier/Glorot uniform initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Xavier initialization is designed to keep the variance of activations roughly the same
    /// across layers during forward propagation. It works well with sigmoid and tanh activations.
    /// </para>
    /// <para>
    /// Formula: W ~ U(-sqrt(6/(fan_in + fan_out)), sqrt(6/(fan_in + fan_out)))
    /// </para>
    /// </remarks>
    /// <param name="weights">The weights tensor to initialize.</param>
    /// <param name="fanIn">The number of input units (fan-in).</param>
    /// <param name="fanOut">The number of output units (fan-out).</param>
    protected void XavierUniformInitialize(Tensor<T> weights, int fanIn, int fanOut)
    {
        var limit = Math.Sqrt(6.0 / (fanIn + fanOut));
        var span = weights.AsWritableSpan();
        var rng = Random;

        // Fast path: avoid NumOps.FromDouble virtual dispatch and per-element Unsafe.As for double/float
        if (typeof(T) == typeof(double))
        {
            if (span.IsEmpty) return;
            double range = 2.0 * limit;
            ref double dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = rng.NextDouble() * range - limit;
            }
            return;
        }

        if (typeof(T) == typeof(float))
        {
            if (span.IsEmpty) return;
            double range = 2.0 * limit;
            ref float dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = (float)(rng.NextDouble() * range - limit);
            }
            return;
        }

        ConversionsHelper.FillFromSamples(span, () => rng.NextDouble() * 2 * limit - limit);
    }

    /// <summary>
    /// Initializes weights using Xavier/Glorot normal initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Similar to Xavier uniform but samples from a normal distribution instead.
    /// </para>
    /// <para>
    /// Formula: W ~ N(0, sqrt(2/(fan_in + fan_out)))
    /// </para>
    /// </remarks>
    /// <param name="weights">The weights tensor to initialize.</param>
    /// <param name="fanIn">The number of input units (fan-in).</param>
    /// <param name="fanOut">The number of output units (fan-out).</param>
    protected void XavierNormalInitialize(Tensor<T> weights, int fanIn, int fanOut)
    {
        var stddev = Math.Sqrt(2.0 / (fanIn + fanOut));
        var clipBound = 2.0 * stddev;
        var span = weights.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            // GetDataArray() may materialize a COPY for an ArrayPool-padded tensor.
            // Prefer the actual zero-offset live backing so foundation-scale
            // initialization keeps its parallel array fill without allocating a
            // second model-sized buffer. Views fall back to a temporary followed
            // by the tensor's stride-aware CopyFromArray contract.
            var rawArr = (double[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new double[weights.Length];
            XavierFillDouble(rawArr, 0, weights.Length, stddev, clipBound);
            CopyDoubleToTensorIfDetached(rawArr, weights);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            var rawArr = (float[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new float[weights.Length];
            XavierFillFloat(rawArr, 0, weights.Length, stddev, clipBound);
            CopyFloatToTensorIfDetached(rawArr, weights);
            return;
        }

        ConversionsHelper.FillFromSamples(span, () =>
        {
            double value;
            do { value = SampleGaussian(0, stddev); }
            while (Math.Abs(value) > clipBound);
            return value;
        });
    }

    /// <summary>
    /// Initializes weights using He/Kaiming uniform initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// He initialization is designed for ReLU and its variants. It accounts for the fact that
    /// ReLU zeros out half of the values, requiring larger initial weights.
    /// </para>
    /// <para>
    /// Formula: W ~ U(-sqrt(6/fan_in), sqrt(6/fan_in))
    /// </para>
    /// </remarks>
    /// <param name="weights">The weights tensor to initialize.</param>
    /// <param name="fanIn">The number of input units (fan-in).</param>
    protected void HeUniformInitialize(Tensor<T> weights, int fanIn)
    {
        var limit = Math.Sqrt(6.0 / fanIn);

        if (typeof(T) == typeof(double))
        {
            var rawArr = (double[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new double[weights.Length];
            UniformFillDouble(rawArr, 0, weights.Length, limit);
            CopyDoubleToTensorIfDetached(rawArr, weights);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            var rawArr = (float[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new float[weights.Length];
            UniformFillFloat(rawArr, 0, weights.Length, limit);
            CopyFloatToTensorIfDetached(rawArr, weights);
            return;
        }

        // Generic-T fallback (rare — only hit for custom T like Half / Decimal).
        // Single-threaded but still through the (locked) shared Random.
        var span = weights.AsWritableSpan();
        var rng = Random;
        ConversionsHelper.FillFromSamples(span, () => rng.NextDouble() * 2 * limit - limit);
    }

    /// <summary>
    /// Initializes weights using He/Kaiming normal initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// He normal initialization samples from a normal distribution with variance 2/fan_in.
    /// </para>
    /// <para>
    /// Formula: W ~ N(0, sqrt(2/fan_in))
    /// </para>
    /// </remarks>
    /// <param name="weights">The weights tensor to initialize.</param>
    /// <param name="fanIn">The number of input units (fan-in).</param>
    protected void HeNormalInitialize(Tensor<T> weights, int fanIn)
    {
        var stddev = Math.Sqrt(2.0 / fanIn);
        // Match the He / Kaiming convention used by PyTorch's
        // torch.nn.init.kaiming_normal_: clip to ±2σ to keep extreme tails
        // out of the initial distribution. Lifted to the parallel
        // Box-Muller fill helper so foundation-scale weights (e.g. CLIP
        // FFN at d_model=1280, 4× expansion ⇒ ~6.5M weights per layer)
        // partition across cores instead of single-threaded through the
        // (locked) shared RNG.
        var clipBound = 2.0 * stddev;

        if (typeof(T) == typeof(double))
        {
            var rawArr = (double[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new double[weights.Length];
            XavierFillDouble(rawArr, 0, weights.Length, stddev, clipBound);
            CopyDoubleToTensorIfDetached(rawArr, weights);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            var rawArr = (float[]?)(object?)weights.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? new float[weights.Length];
            XavierFillFloat(rawArr, 0, weights.Length, stddev, clipBound);
            CopyFloatToTensorIfDetached(rawArr, weights);
            return;
        }

        // Generic-T fallback — single-threaded sequential Box-Muller.
        var span = weights.AsWritableSpan();
        ConversionsHelper.FillFromSamples(span, () => SampleGaussian(0, stddev));
    }

    /// <summary>
    /// Initializes biases to zero (common default).
    /// </summary>
    /// <param name="biases">The biases tensor to initialize.</param>
    protected void ZeroInitializeBiases(Tensor<T> biases)
    {
        biases.AsWritableSpan().Clear();
    }

    private static void CopyDoubleToTensorIfDetached(double[] source, Tensor<T> destination)
    {
        var live = destination.GetLiveBackingArrayAllowingPaddingOrNull();
        if (live is not null && ReferenceEquals(source, live)) return;
        destination.CopyFromArray((T[])(object)source);
    }

    private static void CopyFloatToTensorIfDetached(float[] source, Tensor<T> destination)
    {
        var live = destination.GetLiveBackingArrayAllowingPaddingOrNull();
        if (live is not null && ReferenceEquals(source, live)) return;
        destination.CopyFromArray((T[])(object)source);
    }

    /// <summary>
    /// Samples a value from a Gaussian (normal) distribution using the Box-Muller transform.
    /// </summary>
    /// <param name="mean">The mean of the distribution.</param>
    /// <param name="stddev">The standard deviation of the distribution.</param>
    /// <returns>A sample from the specified Gaussian distribution.</returns>
    protected double SampleGaussian(double mean, double stddev)
    {
        // Box-Muller transform
        var u1 = 1.0 - Random.NextDouble(); // Avoid log(0)
        var u2 = Random.NextDouble();
        var randStdNormal = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        return mean + stddev * randStdNormal;
    }

    /// <summary>
    /// Fills a span with <c>N(0, stddev)</c> samples clipped to ±<paramref name="clipBound"/>,
    /// using a paired Box-Muller transform that produces two samples per pair of uniform
    /// draws — halves the <see cref="Math.Log"/>/<see cref="Math.Sqrt"/> call count vs.
    /// calling <see cref="SampleGaussian"/> per element.
    /// </summary>
    /// <remarks>
    /// Replaces the per-element <c>while (Math.Abs(value) &gt; clipBound) do ...</c>
    /// rejection loop which was the dominant cost of DiT-XL lazy weight init (each
    /// block's Dense / SelfAttention layer paid 1–30 s of RNG overhead on first
    /// forward). Rejection rate at 2σ is ~5 %, so in the common case each iteration
    /// produces two usable samples with one log + one sqrt + one sin + one cos + two
    /// multiplies. The inner loop is a tight unvirtualized local function so JIT can
    /// keep everything in registers and auto-vectorize the clip check.
    /// </remarks>
    private void XavierFillDouble(double[] dst, int offset, int length, double stddev, double clipBound)
    {
        if (length == 0) return;

        if (length < ParallelInitializationThreshold)
        {
            // Even the sequential path benefits from skipping LockedRandom's
            // per-NextDouble lock — UNet / VAE in SD 1.5 ctor allocate
            // hundreds of small conv-kernel weight tensors (each typically
            // <256K elements, hitting this branch), and each LockedRandom
            // NextDouble pays a lock acquire+release. Derive a single
            // fresh non-locked Random from the master and use it for the
            // whole fill — preserves determinism w.r.t. the master seed
            // and removes ~2N lock acquires across the Box-Muller draws.
            int seqSeed = Random.Next();
            var seqRng = CreateUnlockedSeededRandom(seqSeed);
            FillChunkDouble(dst.AsSpan(offset, length), stddev, clipBound, seqRng);
            return;
        }

        // For large tensors (typical DiT-XL hidden×4 ≈ 100M elements), partition
        // across cores so init amortizes over the thread pool instead of running
        // single-threaded. Pre-seed per-chunk RNGs from the master so the parallel
        // work remains deterministic relative to the master seed. System.Random
        // is NOT thread-safe, so we MUST use per-thread instances.
        // Fixed-size chunks (not per-core): partitioning by ProcessorCount made
        // seeded init produce different weights on machines with different core counts.
        int chunkCount = GetParallelChunkCount(length);
        var seeds = new int[chunkCount];
        for (int c = 0; c < chunkCount; c++) seeds[c] = Random.Next();

        System.Threading.Tasks.Parallel.For(0, chunkCount, c =>
        {
            int chunkStart = c * ParallelInitializationThreshold;
            int chunkEnd = GetParallelChunkEnd(chunkStart, length);
            if (chunkStart >= chunkEnd) return;
            // Per-chunk RNG via CreateUnlockedSeededRandom — the chunks
            // are touched by exactly one thread (the Parallel.For body),
            // so the LockedRandom wrapper RandomHelper.CreateSeededRandom
            // returns is redundant overhead. For paper-scale models with
            // ~10⁸ params per weight tensor (SigLIP2 text conditioner,
            // T5-XXL), Box-Muller does 2 NextDouble() calls per output,
            // and LockedRandom's lock+unlock around each call dominates
            // wall time — the SigLIP2 default-ctor test ran 70 s in
            // Unit-03-Diffusion CI on the previous run; almost all of
            // it in that lock.
            var chunkRng = CreateUnlockedSeededRandom(seeds[c]);
            FillChunkDouble(dst.AsSpan(offset + chunkStart, chunkEnd - chunkStart), stddev, clipBound, chunkRng);
        });
    }

    /// <summary>
    /// Returns a non-thread-safe <see cref="Random"/> for SINGLE-THREADED
    /// chunk init paths. Skipping <see cref="RandomHelper.CreateSeededRandom"/>'s
    /// LockedRandom wrapper removes the lock-on-every-NextDouble() overhead
    /// that dominates Box-Muller fills for paper-scale weight tensors. The
    /// codebase-wide "never construct System.Random directly" rule is
    /// preserved everywhere else; this helper is the documented escape
    /// hatch for performance-critical init paths where the RNG is owned
    /// by exactly one thread for its entire lifetime.
    /// </summary>
    private static Random CreateUnlockedSeededRandom(int seed) => new Random(seed);

    /// <summary>
    /// Sequential Box-Muller fill of a span — inner helper used by both the
    /// sequential fast path and the parallel chunk workers.
    /// </summary>
    private static void FillChunkDouble(Span<double> dst, double stddev, double clipBound, Random rng)
    {
        double z1 = 0;
        bool havePending = false;

        for (int i = 0; i < dst.Length; i++)
        {
            double sample;
            while (true)
            {
                if (havePending)
                {
                    sample = z1;
                    havePending = false;
                }
                else
                {
                    double u1 = 1.0 - rng.NextDouble();
                    double u2 = rng.NextDouble();
                    double r = Math.Sqrt(-2.0 * Math.Log(u1));
                    double theta = 2.0 * Math.PI * u2;
                    sample = r * Math.Sin(theta);
                    z1 = r * Math.Cos(theta);
                    havePending = true;
                }
                sample *= stddev;
                if (!(sample > clipBound) && !(sample < -clipBound))
                {
                    dst[i] = sample;
                    break;
                }
                havePending = false;
            }
        }
    }

    /// <summary>
    /// Float variant of <see cref="XavierFillDouble"/>. Uses double-precision
    /// Box-Muller internally (accuracy matters more than the tiny cost) and
    /// narrows to float on store.
    /// </summary>
    private void XavierFillFloat(float[] dst, int offset, int length, double stddev, double clipBound)
    {
        if (length == 0) return;

        if (length < ParallelInitializationThreshold)
        {
            // See XavierFillDouble — same lock-elision rationale.
            int seqSeed = Random.Next();
            var seqRng = CreateUnlockedSeededRandom(seqSeed);
            FillChunkFloat(dst.AsSpan(offset, length), stddev, clipBound, seqRng);
            return;
        }

        // Fixed-size chunks (not per-core): partitioning by ProcessorCount made
        // seeded init produce different weights on machines with different core counts.
        int chunkCount = GetParallelChunkCount(length);
        var seeds = new int[chunkCount];
        for (int c = 0; c < chunkCount; c++) seeds[c] = Random.Next();

        System.Threading.Tasks.Parallel.For(0, chunkCount, c =>
        {
            int chunkStart = c * ParallelInitializationThreshold;
            int chunkEnd = GetParallelChunkEnd(chunkStart, length);
            if (chunkStart >= chunkEnd) return;
            // See CreateUnlockedSeededRandom — same lock-elision rationale.
            var chunkRng = CreateUnlockedSeededRandom(seeds[c]);
            FillChunkFloat(dst.AsSpan(offset + chunkStart, chunkEnd - chunkStart), stddev, clipBound, chunkRng);
        });
    }

    private static void FillChunkFloat(Span<float> dst, double stddev, double clipBound, Random rng)
    {
        double z1 = 0;
        bool havePending = false;

        for (int i = 0; i < dst.Length; i++)
        {
            double sample;
            while (true)
            {
                if (havePending)
                {
                    sample = z1;
                    havePending = false;
                }
                else
                {
                    double u1 = 1.0 - rng.NextDouble();
                    double u2 = rng.NextDouble();
                    double r = Math.Sqrt(-2.0 * Math.Log(u1));
                    double theta = 2.0 * Math.PI * u2;
                    sample = r * Math.Sin(theta);
                    z1 = r * Math.Cos(theta);
                    havePending = true;
                }
                sample *= stddev;
                if (!(sample > clipBound) && !(sample < -clipBound))
                {
                    dst[i] = (float)sample;
                    break;
                }
                havePending = false;
            }
        }
    }

    /// <summary>
    /// Parallel uniform fill: fills <paramref name="dst"/>[offset..offset+length]
    /// with samples from U(-limit, limit). Mirrors the partitioning strategy of
    /// <see cref="XavierFillDouble"/> so He-uniform / Xavier-uniform large-tensor
    /// init doesn't single-thread through the (locked) shared
    /// <see cref="Random"/> — the same per-call cost that surfaced as ~17% of
    /// CLIP train time before this fix (Monitor.Enter_Slowpath on every
    /// NextDouble() call across millions of weights).
    /// </summary>
    private void UniformFillDouble(double[] dst, int offset, int length, double limit)
    {
        if (length == 0) return;

        if (length < ParallelInitializationThreshold)
        {
            UniformFillChunkDouble(dst.AsSpan(offset, length), limit, Random);
            return;
        }

        // Fixed-size chunks (not per-core): partitioning by ProcessorCount made
        // seeded init produce different weights on machines with different core counts.
        int chunkCount = GetParallelChunkCount(length);
        var seeds = new int[chunkCount];
        for (int c = 0; c < chunkCount; c++) seeds[c] = Random.Next();

        System.Threading.Tasks.Parallel.For(0, chunkCount, c =>
        {
            int chunkStart = c * ParallelInitializationThreshold;
            int chunkEnd = GetParallelChunkEnd(chunkStart, length);
            if (chunkStart >= chunkEnd) return;
            // Per-thread unlocked seeded RNG — each chunk is owned by a single thread.
            var chunkRng = CreateUnlockedSeededRandom(seeds[c]);
            UniformFillChunkDouble(dst.AsSpan(offset + chunkStart, chunkEnd - chunkStart), limit, chunkRng);
        });
    }

    private static void UniformFillChunkDouble(Span<double> dst, double limit, Random rng)
    {
        double range = 2.0 * limit;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = rng.NextDouble() * range - limit;
    }

    /// <summary>
    /// Float variant of <see cref="UniformFillDouble"/>. Generates uniforms in
    /// double precision (Random.NextDouble) and narrows on store.
    /// </summary>
    private void UniformFillFloat(float[] dst, int offset, int length, double limit)
    {
        if (length == 0) return;

        if (length < ParallelInitializationThreshold)
        {
            UniformFillChunkFloat(dst.AsSpan(offset, length), limit, Random);
            return;
        }

        // Fixed-size chunks (not per-core): partitioning by ProcessorCount made
        // seeded init produce different weights on machines with different core counts.
        int chunkCount = GetParallelChunkCount(length);
        var seeds = new int[chunkCount];
        for (int c = 0; c < chunkCount; c++) seeds[c] = Random.Next();

        System.Threading.Tasks.Parallel.For(0, chunkCount, c =>
        {
            int chunkStart = c * ParallelInitializationThreshold;
            int chunkEnd = GetParallelChunkEnd(chunkStart, length);
            if (chunkStart >= chunkEnd) return;
            var chunkRng = CreateUnlockedSeededRandom(seeds[c]);
            UniformFillChunkFloat(dst.AsSpan(offset + chunkStart, chunkEnd - chunkStart), limit, chunkRng);
        });
    }

    private static void UniformFillChunkFloat(Span<float> dst, double limit, Random rng)
    {
        double range = 2.0 * limit;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = (float)(rng.NextDouble() * range - limit);
    }

    /// <summary>
    /// Zero-allocation symmetric uniform fill <c>U(-bound, bound)</c> preserving exact per-element draw order.
    /// </summary>
    internal void FillUniformSymmetric(Span<T> span, double bound)
    {
        if (span.IsEmpty) return;
        var rng = Random;

        if (typeof(T) == typeof(double))
        {
            ref double dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = (rng.NextDouble() * 2.0 - 1.0) * bound;
            }
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = (float)((rng.NextDouble() * 2.0 - 1.0) * bound);
            }
            return;
        }

        ConversionsHelper.FillFromSamples(span, () => (rng.NextDouble() * 2.0 - 1.0) * bound);
    }

    /// <summary>
    /// Zero-allocation Box-Muller Gaussian fill <c>N(mean, stddev)</c> preserving exact <see cref="SampleGaussian"/> draw order.
    /// </summary>
    internal void FillGaussian(Span<T> span, double mean, double stddev)
    {
        if (span.IsEmpty) return;
        var rng = Random;
        const double twoPi = 2.0 * Math.PI;

        if (typeof(T) == typeof(double))
        {
            ref double dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) =
                    mean + stddev * (Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(twoPi * u2));
            }
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) =
                    (float)(mean + stddev * (Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(twoPi * u2)));
            }
            return;
        }

        ConversionsHelper.FillFromSamples(span, () => SampleGaussian(mean, stddev));
    }

    /// <summary>
    /// Zero-allocation truncated normal fill <c>N(0, stddev)</c> redrawing beyond <c>±clipSigma</c> standard deviations.
    /// </summary>
    internal void FillTruncatedNormal(Span<T> span, double stddev, double clipSigma = 2.0)
    {
        if (span.IsEmpty) return;
        var rng = Random;
        const double twoPi = 2.0 * Math.PI;

        if (typeof(T) == typeof(double))
        {
            ref double dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                double value;
                do
                {
                    double u1 = 1.0 - rng.NextDouble();
                    double u2 = rng.NextDouble();
                    value = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(twoPi * u2);
                }
                while (Math.Abs(value) > clipSigma);
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = value * stddev;
            }
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float dstRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span));
            for (int i = 0; i < span.Length; i++)
            {
                double value;
                do
                {
                    double u1 = 1.0 - rng.NextDouble();
                    double u2 = rng.NextDouble();
                    value = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(twoPi * u2);
                }
                while (Math.Abs(value) > clipSigma);
                System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i) = (float)(value * stddev);
            }
            return;
        }

        ConversionsHelper.FillFromSamples(span, () =>
        {
            double value;
            do { value = SampleGaussian(0.0, 1.0); }
            while (Math.Abs(value) > clipSigma);
            return value * stddev;
        });
    }
}
