using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// The feature-wise transformation layer of Tseng et al. (arXiv:2001.08735): a per-channel affine
/// perturbation whose scale and bias are SAMPLED from learned hyper-parameters.
/// </summary>
/// <remarks>
/// <para>
/// Given an activation <c>z</c> with C channels, the modulated activation is
/// </para>
/// <code>
///   gamma_c ~ N(1, softplus(theta_gamma_c))      beta_c ~ N(0, softplus(theta_beta_c))
///   zhat_(c,h,w) = gamma_c * z_(c,h,w) + beta_c
/// </code>
/// <para>
/// Three details carry the method, and each is easy to get subtly wrong:
/// </para>
/// <list type="number">
/// <item><description>The scale is centred on ONE and the bias on ZERO, so the expected
/// transformation is the identity. It perturbs the feature distribution without biasing it.</description></item>
/// <item><description>The hyper-parameters pass through SOFTPLUS to become standard deviations,
/// which keeps them positive under unconstrained optimization. They are the spread of the
/// perturbation, not the perturbation itself.</description></item>
/// <item><description>gamma and beta are RESAMPLED every application. A fixed draw would be one more
/// deterministic layer for the encoder to absorb; it is the variation across draws that simulates
/// "various feature distributions under different domains".</description></item>
/// </list>
/// <para>
/// <b>For Beginners:</b> This jiggles the numbers coming out of the feature extractor — multiplying
/// each channel by something near 1 and adding something near 0. Because the jiggle is different
/// every time, whatever comes next cannot rely on the exact values, only on their pattern. How big
/// the jiggle is allowed to be is the thing being learned.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
// PUBLIC, AND IT HAS TO STAY PUBLIC. This was narrowed to internal on the assumption that nothing
// exposed it -- true only because LFTAlgorithm lives in a different slice of the #1789 split and was
// not on the branch where the narrowing was made. LFTAlgorithm.Transformation returns this type from
// a public property so the learned hyper-parameters can be inspected, so narrowing it is CS0053 the
// moment the two slices meet. If this should genuinely be an implementation detail, the property is
// what has to change first.
public sealed class FeatureWiseTransformation<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly Random _random;

    /// <summary>theta_gamma — one entry per channel, the scale term's pre-softplus spread.</summary>
    public Vector<T> ScaleHyperparameters { get; private set; }

    /// <summary>theta_beta — one entry per channel, the bias term's pre-softplus spread.</summary>
    public Vector<T> BiasHyperparameters { get; private set; }

    /// <summary>Gets the channel count C the transformation is defined over.</summary>
    public int FeatureDimension => ScaleHyperparameters.Length;

    /// <summary>
    /// Initializes the transformation with the paper's pre-determined hyper-parameter values.
    /// </summary>
    /// <param name="featureDimension">Channel count C.</param>
    /// <param name="initialScale">Initial theta_gamma (the paper's hand-tuned value is 0.3).</param>
    /// <param name="initialBias">Initial theta_beta (the paper's hand-tuned value is 0.5).</param>
    /// <param name="random">RNG used to draw gamma and beta; supply a seeded one for reproducibility.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The feature dimension is not positive, or either initial value is not finite.
    /// </exception>
    public FeatureWiseTransformation(int featureDimension, double initialScale, double initialBias, Random random)
    {
        if (featureDimension <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(featureDimension), featureDimension,
                "Feature dimension (channel count C) must be positive.");
        }

        // Non-finite initial values propagate straight into the sampled scales and from there into
        // every transformed output, where they read as a modelling result rather than as bad input.
        if (double.IsNaN(initialScale) || double.IsInfinity(initialScale))
        {
            throw new ArgumentOutOfRangeException(nameof(initialScale), initialScale,
                "Initial theta_gamma must be a finite value.");
        }

        if (double.IsNaN(initialBias) || double.IsInfinity(initialBias))
        {
            throw new ArgumentOutOfRangeException(nameof(initialBias), initialBias,
                "Initial theta_beta must be a finite value.");
        }

        _random = random ?? throw new ArgumentNullException(nameof(random));
        var engine = AiDotNetEngine.Current;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            ScaleHyperparameters = engine.Fill(featureDimension, Ops.FromDouble(initialScale));
            BiasHyperparameters = engine.Fill(featureDimension, Ops.FromDouble(initialBias));
        }
    }

    /// <summary>
    /// Applies one freshly-sampled transformation to a feature vector.
    /// </summary>
    /// <remarks>
    /// Resamples gamma and beta on every call — see the class remarks for why that is the mechanism
    /// rather than an implementation choice.
    /// </remarks>
    public Vector<T> Apply(Vector<T> features)
    {
        var result = new Vector<T>(features.Length);
        int channels = Math.Min(features.Length, FeatureDimension);

        if (channels > 0)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var scaleSpan = ScaleHyperparameters.AsTensor().Cast<double>().Data.Span;
                var biasSpan = BiasHyperparameters.AsTensor().Cast<double>().Data.Span;
                var gammaRaw = new double[channels];
                var betaRaw = new double[channels];
                for (int c = 0; c < channels; c++)
                {
                    gammaRaw[c] = 1.0 + SampleGaussian() * Softplus(scaleSpan[c]);
                    betaRaw[c] = SampleGaussian() * Softplus(biasSpan[c]);
                }

                var engine = AiDotNetEngine.Current;
                var gamma = new Tensor<double>(gammaRaw, new[] { channels }).Cast<T>().ToVector();
                var beta = new Tensor<double>(betaRaw, new[] { channels }).Cast<T>().ToVector();
                var featHead = new Vector<T>(channels);
                features.AsSpan().Slice(0, channels).CopyTo(featHead.AsWritableSpan());
                var transformed = engine.Add(engine.Multiply(gamma, featHead), beta);
                transformed.AsSpan().CopyTo(result.AsWritableSpan().Slice(0, channels));
            }
        }

        // Channels past C are passed through untouched rather than dropped: the transformation is
        // defined per-channel over C, and silently truncating the feature vector would change the
        // encoder's output width instead of perturbing it.
        if (channels < features.Length)
        {
            features.AsSpan().Slice(channels).CopyTo(result.AsWritableSpan().Slice(channels));
        }

        return result;
    }

    /// <summary>
    /// Replaces both hyper-parameter vectors, for the learning-to-learn update.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Either vector's length differs from the configured feature dimension.
    /// </exception>
    public void SetHyperparameters(Vector<T> scale, Vector<T> bias)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        if (bias is null) throw new ArgumentNullException(nameof(bias));

        // Both lengths are checked BEFORE either field is written. A short bias vector made Apply
        // throw on an index; a matching-but-short PAIR was worse -- it simply stopped transforming
        // the trailing channels, with no error at all. Neither field is mutated unless both are
        // usable, so a rejected call leaves the transformation on its previous state.
        if (scale.Length != FeatureDimension || bias.Length != FeatureDimension)
        {
            throw new ArgumentException(
                $"Expected both hyper-parameter vectors to have length {FeatureDimension}; got "
                + $"scale {scale.Length} and bias {bias.Length}.");
        }

        ScaleHyperparameters = scale;
        BiasHyperparameters = bias;
    }

    /// <summary>Creates an independent transformation holding copies of the same hyper-parameters.</summary>
    /// <remarks>
    /// <para>
    /// Without this the clone engine cannot duplicate a field holding a transformation: it is not a
    /// sub-model, not a collection, and carries no other contract the engine recognises, so the engine
    /// gives up and leaves the field SHARED with its source. Two learners then write their learned
    /// theta_gamma and theta_beta into one object, and meta-training a copy retrains the original.
    /// </para>
    /// <para>
    /// Both vectors are COPIED rather than handed over, because <see cref="SetHyperparameters"/> stores
    /// the references it is given: passing this instance's own vectors would move the sharing down one
    /// level rather than removing it.
    /// </para>
    /// </remarks>
    public FeatureWiseTransformation<T> Clone()
    {
        var random = AiDotNet.Models.ModelStateRegistry<double>.CopyRandom(_random)
            ?? AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();

        var copy = new FeatureWiseTransformation<T>(FeatureDimension, 0.0, 0.0, random);
        copy.SetHyperparameters(ScaleHyperparameters.Clone(), BiasHyperparameters.Clone());
        return copy;
    }

    /// <summary>
    /// The standard deviation actually used for channel <paramref name="channel"/>'s scale term,
    /// i.e. <c>softplus(theta_gamma_c)</c>.
    /// </summary>
    public double EffectiveScaleStdDev(int channel) => Softplus(Ops.ToDouble(ScaleHyperparameters[channel]));

    /// <summary>
    /// The standard deviation actually used for channel <paramref name="channel"/>'s bias term,
    /// i.e. <c>softplus(theta_beta_c)</c>.
    /// </summary>
    public double EffectiveBiasStdDev(int channel) => Softplus(Ops.ToDouble(BiasHyperparameters[channel]));

    /// <summary>
    /// <c>log(1 + exp(x))</c>, computed in the overflow-safe form so a large hyper-parameter cannot
    /// produce infinity.
    /// </summary>
    private static double Softplus(double x) => x > 30.0 ? x : Math.Log(1.0 + Math.Exp(x));

    private double SampleGaussian()
    {
        // Box-Muller through the supplied RNG, so a seeded algorithm stays reproducible.
        double u1 = 1.0 - _random.NextDouble();   // in (0, 1] keeps the log finite
        double u2 = _random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
