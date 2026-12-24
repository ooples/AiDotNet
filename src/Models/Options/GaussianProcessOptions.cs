using AiDotNet.Attributes;
using AiDotNet.Distributions;
using AiDotNet.GaussianProcesses;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings that all Gaussian processes share. The defaults are those of scikit-learn's <c>GaussianProcessRegressor</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Usually only the noise needs a thought: with the default the model goes through every training point. Set
/// <see cref="OptimizeNoise"/> to true when your measurements have errors and you don't know how large they are.
/// </para>
/// </remarks>
public class GaussianProcessOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public GaussianProcessOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public GaussianProcessOptions(GaussianProcessOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        NoiseVariance = other.NoiseVariance;
        NoiseVariances = other.NoiseVariances?.Clone();
        OptimizeKernel = other.OptimizeKernel;
        KernelParameters = other.KernelParameters.ToDictionary(entry => entry.Key, entry => entry.Value.Copy());
        OptimizeNoise = other.OptimizeNoise;
        NoiseLowerBound = other.NoiseLowerBound;
        NoiseUpperBound = other.NoiseUpperBound;
        NoisePrior = other.NoisePrior?.Clone();
        Restarts = other.Restarts;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
        NormalizeTargets = other.NormalizeTargets;
        Mean = other.Mean;
    }

    /// <summary>
    /// Gets or sets the variance of the errors in the targets.
    /// </summary>
    /// <value>At least 0; 1e-10 by default. The start value when <see cref="OptimizeNoise"/> is true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If your measurements are typically off by 0.1, use 0.1 * 0.1 = 0.01.</para>
    /// </remarks>
    [PaperDefault(1e-10, Source = "scikit-learn 1.10, GaussianProcessRegressor: alpha=1e-10")]
    public double NoiseVariance { get; set; } = 1e-10;

    /// <summary>
    /// Gets or sets the variance of the error of each target, when some are measured better than others.
    /// </summary>
    /// <value>One value of at least 0 for each training row, used in place of <see cref="NoiseVariance"/>. Null by default.</value>
    public Vector<T>? NoiseVariances { get; set; }

    /// <summary>
    /// Gets or sets whether training learns the parameters of the kernel.
    /// </summary>
    /// <value>True by default. A kernel that doesn't implement <c>ITrainableKernel</c> stays as given.</value>
    public bool OptimizeKernel { get; set; } = true;

    /// <summary>
    /// Gets or sets which kernel parameters are fixed or have bounds of their own.
    /// </summary>
    /// <value>Empty by default. The key is the name of the parameter in <c>ITrainableKernel.Parameters</c>.</value>
    /// <remarks>
    /// <para>
    /// The parts of a combined kernel are numbered: <c>options.KernelParameters["Kernel2.Period"] = new() { Fixed = true };</c>.
    /// Training refuses a name that the kernel doesn't have and lists the names it has.
    /// </para>
    /// </remarks>
    public Dictionary<string, KernelParameterSettings> KernelParameters { get; set; } = new();

    /// <summary>
    /// Gets or sets whether training learns the variance of the errors.
    /// </summary>
    /// <value>False by default.</value>
    public bool OptimizeNoise { get; set; }

    /// <summary>Gets or sets the smallest noise variance that training may choose.</summary>
    /// <value>Above 0; 1e-10 by default. Used when <see cref="OptimizeNoise"/> is true.</value>
    public double NoiseLowerBound { get; set; } = 1e-10;

    /// <summary>Gets or sets the largest noise variance that training may choose.</summary>
    /// <value>Above <see cref="NoiseLowerBound"/>; 1e5 by default. Used when <see cref="OptimizeNoise"/> is true.</value>
    public double NoiseUpperBound { get; set; } = 1e5;

    /// <summary>
    /// Gets or sets what is known about the noise variance before training.
    /// </summary>
    /// <value>A distribution of the variance. Null, the default, is none. It needs <see cref="OptimizeNoise"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A <see cref="HalfNormalDistribution{T}"/> or a <see cref="HalfCauchyDistribution{T}"/> says "probably
    /// small". It keeps the model from explaining everything as noise when there are few rows. See
    /// <see cref="KernelParameterSettings.Prior"/>.</para>
    /// </remarks>
    public IParametricDistribution<double>? NoisePrior { get; set; }

    /// <summary>
    /// Gets or sets how often the search for the parameters starts again from random values.
    /// </summary>
    /// <value>0 by default: one search, from the values of the kernel.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A search can end in a solution that is only the best nearby. More starts find a better one at the
    /// price of time.</para>
    /// </remarks>
    [PaperDefault(0, Source = "scikit-learn 1.10, GaussianProcessRegressor: n_restarts_optimizer=0")]
    public int Restarts { get; set; }

    /// <summary>Gets or sets the most steps that one search takes.</summary>
    /// <value>15000 by default, as SciPy's L-BFGS-B.</value>
    [PaperDefault(15000, Source = "SciPy 1.18, minimize(method='L-BFGS-B'): maxiter=15000")]
    public int MaxIterations { get; set; } = 15000;

    /// <summary>Gets or sets the slope at which a search ends.</summary>
    /// <value>1e-5 by default, as SciPy's L-BFGS-B.</value>
    [PaperDefault(1e-5, Source = "SciPy 1.18, minimize(method='L-BFGS-B'): gtol=1e-5")]
    public double Tolerance { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets whether the targets are brought to mean 0 and standard deviation 1 for training.
    /// </summary>
    /// <value>False by default. Predictions are always in the units of the targets.</value>
    [PaperDefault(false, Source = "scikit-learn 1.10, GaussianProcessRegressor: normalize_y=False")]
    public bool NormalizeTargets { get; set; }

    /// <summary>Gets or sets the function that the process varies around.</summary>
    /// <value>Null by default, which is 0 everywhere.</value>
    public IMeanFunction<T>? Mean { get; set; }

    /// <summary>
    /// Checks the settings.
    /// </summary>
    /// <exception cref="ArgumentException">A setting can't work; the message names it.</exception>
    public void Validate()
    {
        if (!(NoiseVariance >= 0.0) || double.IsInfinity(NoiseVariance))
            throw new ArgumentException($"NoiseVariance is {NoiseVariance}, but it must be a finite number of at least 0.");
        if (NoiseVariances is { } variances)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            if (OptimizeNoise) throw new ArgumentException("NoiseVariances gives the noise of each row, so OptimizeNoise must be false.");
            double[] values = Array.ConvertAll(variances.ToArray(), numOps.ToDouble);
            int wrong = Array.FindIndex(values, value => !(value >= 0.0) || double.IsInfinity(value));
            if (wrong >= 0) throw new ArgumentException($"NoiseVariances is {values[wrong]} for row {wrong}, but it must be a finite number of at least 0.");
        }

        if (!(NoiseLowerBound > 0.0) || double.IsInfinity(NoiseLowerBound))
            throw new ArgumentException($"NoiseLowerBound is {NoiseLowerBound}, but it must be a finite number above 0.");
        if (!(NoiseUpperBound > NoiseLowerBound) || double.IsInfinity(NoiseUpperBound))
            throw new ArgumentException($"NoiseUpperBound is {NoiseUpperBound}, but it must be a finite number above NoiseLowerBound, {NoiseLowerBound}.");
        if (OptimizeNoise && (NoiseVariance < NoiseLowerBound || NoiseVariance > NoiseUpperBound))
            throw new ArgumentException($"NoiseVariance is {NoiseVariance}, but with OptimizeNoise it must lie between its bounds {NoiseLowerBound} and {NoiseUpperBound}.");
        if (NoisePrior is not null)
        {
            if (!OptimizeNoise) throw new ArgumentException("NoisePrior has no effect because the noise isn't learned. Set OptimizeNoise to true, or remove the prior.");
            if (!ParameterPriors.Allows(NoisePrior, NoiseVariance))
                throw new ArgumentException($"NoiseVariance starts at {NoiseVariance}, where NoisePrior has no finite density above 0.");
        }

        if (Restarts < 0) throw new ArgumentException($"Restarts is {Restarts}, but it must be at least 0.");
        if (MaxIterations < 1) throw new ArgumentException($"MaxIterations is {MaxIterations}, but it must be at least 1.");
        if (!(Tolerance > 0.0) || double.IsInfinity(Tolerance))
            throw new ArgumentException($"Tolerance is {Tolerance}, but it must be a finite number above 0.");

        if (KernelParameters is null) throw new ArgumentException("KernelParameters is null. Leave it empty to use the settings of the kernel.");
        foreach (KeyValuePair<string, KernelParameterSettings> entry in KernelParameters)
        {
            if (entry.Value is null) throw new ArgumentException($"KernelParameters has no settings for {entry.Key}.");
            entry.Value.Validate(entry.Key);
        }
    }
}
