namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Muon (MomentUm Orthogonalized by Newton-Schulz) optimizer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (for example, <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Muon orthogonalizes 2D hidden-layer momentum matrices using quintic Newton-Schulz iterations
/// before applying RMS-consistent scaling (<c>0.2 * sqrt(max(m, n))</c>) and decoupled weight decay,
/// while routing 1D vectors (biases, normalization gains) and large vocabulary embedding/readout
/// matrices through bias-corrected AdamW moments.
/// </para>
/// <para><b>References:</b></para>
/// <list type="bullet">
/// <item><description>Jingyuan Liu et al., "Muon is Scalable for LLM Training", arXiv:2502.16982 (2025).</description></item>
/// <item><description>Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks" (2024).</description></item>
/// </list>
/// <example>
/// <code>
/// var options = new MuonOptimizerOptions&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;
/// {
///     InitialLearningRate = 1e-3,
///     Momentum = 0.95,
///     WeightDecay = 0.01,
///     NewtonSchulzSteps = 5
/// };
/// options.Validate();
/// </code>
/// </example>
/// </remarks>
public class MuonOptimizerOptions<T, TInput, TOutput> : GradientBasedOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MuonOptimizerOptions{T, TInput, TOutput}"/> class
    /// with transformer-grade gradient clipping enabled by default.
    /// </summary>
    public MuonOptimizerOptions()
    {
        EnableGradientClipping = true;
        MaxGradientNorm = 1.0;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MuonOptimizerOptions{T, TInput, TOutput}"/> class
    /// by copying all settings from an existing instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public MuonOptimizerOptions(MuonOptimizerOptions<T, TInput, TOutput> other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        CopyInheritedPropertiesFrom(other);

        BatchSize = other.BatchSize;
        Momentum = other.Momentum;
        UseNesterov = other.UseNesterov;
        NewtonSchulzSteps = other.NewtonSchulzSteps;
        NewtonSchulzA = other.NewtonSchulzA;
        NewtonSchulzB = other.NewtonSchulzB;
        NewtonSchulzC = other.NewtonSchulzC;
        RmsScaleFactor = other.RmsScaleFactor;
        WeightDecay = other.WeightDecay;
        AuxiliaryBeta1 = other.AuxiliaryBeta1;
        AuxiliaryBeta2 = other.AuxiliaryBeta2;
        Epsilon = other.Epsilon;
        MaxOrthogonalizedVocabDim = other.MaxOrthogonalizedVocabDim;
        OrthogonalizeEmbeddingAndHead = other.OrthogonalizeEmbeddingAndHead;
    }

    /// <summary>
    /// Gets or sets the mini-batch size for batch optimization loops.
    /// </summary>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the initial learning rate. With Moonlight RMS scaling (<see cref="RmsScaleFactor"/> = <c>0.2</c>),
    /// Muon shares the same learning-rate scale as AdamW (default <c>0.001</c>).
    /// </summary>
    public override double InitialLearningRate { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the momentum coefficient <c>mu</c> for 2D orthogonalized parameters (default <c>0.95</c>).
    /// </summary>
    public double Momentum { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets whether to apply Nesterov lookahead (<c>U_t = G_t + mu * M_t</c>) prior to Newton-Schulz orthogonalization.
    /// </summary>
    public bool UseNesterov { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of quintic Newton-Schulz orthogonalization iterations <c>K</c> (default <c>5</c>).
    /// </summary>
    public int NewtonSchulzSteps { get; set; } = 5;

    /// <summary>
    /// Gets or sets the linear polynomial coefficient <c>a</c> in <c>X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k</c> (default <c>3.4445</c>).
    /// </summary>
    public double NewtonSchulzA { get; set; } = 3.4445;

    /// <summary>
    /// Gets or sets the cubic polynomial coefficient <c>b</c> in the quintic Newton-Schulz iteration (default <c>-4.7750</c>).
    /// </summary>
    public double NewtonSchulzB { get; set; } = -4.7750;

    /// <summary>
    /// Gets or sets the quintic polynomial coefficient <c>c</c> in the quintic Newton-Schulz iteration (default <c>2.0315</c>).
    /// </summary>
    public double NewtonSchulzC { get; set; } = 2.0315;

    /// <summary>
    /// Gets or sets the RMS-consistent update scaling factor from Liu et al. (arXiv:2502.16982), multiplying <c>sqrt(max(m, n))</c> (default <c>0.2</c>).
    /// </summary>
    public double RmsScaleFactor { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the decoupled weight decay coefficient <c>lambda</c> (default <c>0.01</c>).
    /// </summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the first-moment decay <c>beta1</c> for auxiliary AdamW updates on 1D and non-orthogonalized parameters (default <c>0.9</c>).
    /// </summary>
    public double AuxiliaryBeta1 { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the second-moment decay <c>beta2</c> for auxiliary AdamW updates on 1D and non-orthogonalized parameters (default <c>0.95</c>).
    /// </summary>
    public double AuxiliaryBeta2 { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the numerical stability constant <c>epsilon</c> used in Frobenius normalization and auxiliary AdamW denominators (default <c>1e-7</c>).
    /// </summary>
    public double Epsilon { get; set; } = 1e-7;

    /// <summary>
    /// Gets or sets the maximum allowed dimension <c>max(m, n)</c> for 2D matrix orthogonalization.
    /// Matrices exceeding this threshold (such as large token embedding or vocabulary readout tables) are routed through auxiliary AdamW (default <c>8192</c>).
    /// </summary>
    public int MaxOrthogonalizedVocabDim { get; set; } = 8192;

    /// <summary>
    /// Gets or sets whether token-embedding tables and the output head take the orthogonalized Muon update too
    /// (default <c>false</c>: they take the auxiliary AdamW step).
    /// </summary>
    /// <value>
    /// <c>true</c> to orthogonalize the embedding and output-head tables as well; <c>false</c> (the default) to step them
    /// with the auxiliary AdamW update.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Muon's orthogonalized step suits weight matrices that mix all of their inputs, such as
    /// the matrices inside attention and feed-forward blocks. An embedding table is different: each training step only
    /// touches the rows of the tokens in the batch. Leave this off unless you are reproducing a reference run that
    /// orthogonalizes every matrix.</para>
    /// <para>
    /// By default Muon orthogonalizes hidden matrices only and steps the embedding and output head with AdamW, as Jordan
    /// et al. and Liu et al. recommend: their rows are looked up or read out one at a time. Setting this to <c>true</c>
    /// orthogonalizes every two-dimensional parameter that fits <see cref="MaxOrthogonalizedVocabDim"/>, the embedding
    /// and head included, as the original Muon reference implementations that orthogonalize "every 2-D parameter" do.
    /// A tied embedding/head table is then one orthogonalized matrix.
    /// </para>
    /// <para>
    /// Learned positional tables keep the AdamW step either way: they are indexed by position, not by token. These are
    /// layers whose type name contains "Positional", and the position-indexed tables a composite embedding declares
    /// (LayoutLM's 1-D position and 2-D box-coordinate tables).
    /// </para>
    /// </remarks>
    public bool OrthogonalizeEmbeddingAndHead { get; set; }

    /// <summary>
    /// Validates all option values and throws when any setting is out of range.
    /// </summary>
    public void Validate()
    {
        if (BatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(BatchSize), BatchSize, "BatchSize must be positive.");
        if (!(InitialLearningRate > 0.0) || double.IsInfinity(InitialLearningRate))
            throw new ArgumentOutOfRangeException(nameof(InitialLearningRate), InitialLearningRate, "InitialLearningRate must be finite and positive.");
        if (Momentum < 0.0 || Momentum >= 1.0 || double.IsNaN(Momentum))
            throw new ArgumentOutOfRangeException(nameof(Momentum), Momentum, "Momentum must be in [0, 1).");
        if (NewtonSchulzSteps < 1)
            throw new ArgumentOutOfRangeException(nameof(NewtonSchulzSteps), NewtonSchulzSteps, "NewtonSchulzSteps must be at least 1.");
        if (double.IsNaN(NewtonSchulzA) || double.IsInfinity(NewtonSchulzA))
            throw new ArgumentOutOfRangeException(nameof(NewtonSchulzA), NewtonSchulzA, "NewtonSchulzA must be finite.");
        if (double.IsNaN(NewtonSchulzB) || double.IsInfinity(NewtonSchulzB))
            throw new ArgumentOutOfRangeException(nameof(NewtonSchulzB), NewtonSchulzB, "NewtonSchulzB must be finite.");
        if (double.IsNaN(NewtonSchulzC) || double.IsInfinity(NewtonSchulzC))
            throw new ArgumentOutOfRangeException(nameof(NewtonSchulzC), NewtonSchulzC, "NewtonSchulzC must be finite.");
        if (!(RmsScaleFactor > 0.0) || double.IsInfinity(RmsScaleFactor))
            throw new ArgumentOutOfRangeException(nameof(RmsScaleFactor), RmsScaleFactor, "RmsScaleFactor must be finite and positive.");
        if (WeightDecay < 0.0 || double.IsNaN(WeightDecay) || double.IsInfinity(WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(WeightDecay), WeightDecay, "WeightDecay must be finite and non-negative.");
        if (AuxiliaryBeta1 < 0.0 || AuxiliaryBeta1 >= 1.0 || double.IsNaN(AuxiliaryBeta1))
            throw new ArgumentOutOfRangeException(nameof(AuxiliaryBeta1), AuxiliaryBeta1, "AuxiliaryBeta1 must be in [0, 1).");
        if (AuxiliaryBeta2 < 0.0 || AuxiliaryBeta2 >= 1.0 || double.IsNaN(AuxiliaryBeta2))
            throw new ArgumentOutOfRangeException(nameof(AuxiliaryBeta2), AuxiliaryBeta2, "AuxiliaryBeta2 must be in [0, 1).");
        if (!(Epsilon > 0.0) || double.IsInfinity(Epsilon))
            throw new ArgumentOutOfRangeException(nameof(Epsilon), Epsilon, "Epsilon must be finite and positive.");
        if (MaxOrthogonalizedVocabDim < 2)
            throw new ArgumentOutOfRangeException(nameof(MaxOrthogonalizedVocabDim), MaxOrthogonalizedVocabDim, "MaxOrthogonalizedVocabDim must be at least 2.");
    }
}
