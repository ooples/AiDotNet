using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for causal structure discovery.
/// </summary>
/// <remarks>
/// <para>
/// These options control which causal discovery algorithm is used and how it behaves.
/// All properties are nullable with industry-standard defaults applied internally when null.
/// </para>
/// <para>
/// <b>For Beginners:</b> You can use these options to configure how the causal discovery
/// algorithm works. If you leave everything as null, sensible defaults will be used.
/// The most important option is <see cref="Algorithm"/> which determines which method is used.
///
/// Example:
/// <code>
/// builder.ConfigureCausalDiscovery(options => {
///     options.Algorithm = CausalDiscoveryAlgorithmType.NOTEARSLinear;
///     options.SparsityPenalty = 0.1;   // encourage sparse graphs
///     options.EdgeThreshold = 0.3;     // prune weak edges
/// });
/// </code>
/// </para>
/// </remarks>
[AiDotNet.Configuration.YamlConfigurable("CausalDiscovery")]
public class CausalDiscoveryOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default values (all options null → each algorithm's own default applies).</summary>
    public CausalDiscoveryOptions() { }

    /// <summary>Initializes a new instance by copying every option from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public CausalDiscoveryOptions(CausalDiscoveryOptions other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Algorithm = other.Algorithm;
        SignificanceLevel = other.SignificanceLevel;
        SparsityPenalty = other.SparsityPenalty;
        EdgeThreshold = other.EdgeThreshold;
        MaxConditioningSetSize = other.MaxConditioningSetSize;
        MaxIterations = other.MaxIterations;
        AcyclicityTolerance = other.AcyclicityTolerance;
        MaxPenalty = other.MaxPenalty;
        FeatureNames = other.FeatureNames is null ? null : (string[])other.FeatureNames.Clone();
        MaxParents = other.MaxParents;
        UseForFeatureSelection = other.UseForFeatureSelection;
        LossType = other.LossType;
        LearningRate = other.LearningRate;
        TCdfAttentionLearningRateMultiplier = other.TCdfAttentionLearningRateMultiplier;
        MaxLag = other.MaxLag;
        HiddenUnits = other.HiddenUnits;
        InnerIterations = other.InnerIterations;
        MaxRank = other.MaxRank;
        CorrelationThreshold = other.CorrelationThreshold;
        DirectionalityAsymmetryThreshold = other.DirectionalityAsymmetryThreshold;
        ConcavityParameter = other.ConcavityParameter;
        SobolevWeight = other.SobolevWeight;
        InitScale = other.InitScale;
        MaxEpochs = other.MaxEpochs;
        InitialLogVariance = other.InitialLogVariance;
        DefaultKlWeight = other.DefaultKlWeight;
        MaxKlWeight = other.MaxKlWeight;
        UseKlWarmUp = other.UseKlWarmUp;
        ConditionSelectionAlpha = other.ConditionSelectionAlpha;
        MinLag = other.MinLag;
        FalseDiscoveryRateMethod = other.FalseDiscoveryRateMethod;
        MaxPathLength = other.MaxPathLength;
        WeightDecay = other.WeightDecay;
        ColliderPriority = other.ColliderPriority;
        RequiredEdges = other.RequiredEdges?.ToArray();
        ForbiddenEdges = other.ForbiddenEdges?.ToArray();
        IndependenceTest = other.IndependenceTest;
        OrderIndependentOrientation = other.OrderIndependentOrientation;
        ForbiddenEdgesAllowHiddenCauses = other.ForbiddenEdgesAllowHiddenCauses;
        LingamMeasure = other.LingamMeasure;
        RequiredPaths = other.RequiredPaths?.ToArray();
        ForbiddenPaths = other.ForbiddenPaths?.ToArray();
        ApplyPathsSoftly = other.ApplyPathsSoftly;
        LagSelection = other.LagSelection;
        PruneLaggedEffects = other.PruneLaggedEffects;
        CentreSeries = other.CentreSeries;
        SeriesLengths = other.SeriesLengths?.ToArray();
        LaggedSparsityPenalty = other.LaggedSparsityPenalty;
        RisingConceptStart = other.RisingConceptStart;
        ConditionOnOtherSeries = other.ConditionOnOtherSeries;
        EmbeddingDimension = other.EmbeddingDimension;
        CrossMapSamples = other.CrossMapSamples;
        MaxExplanatoryVariables = other.MaxExplanatoryVariables;
        CorrelationLevel = other.CorrelationLevel;
        NonGaussianityLevel = other.NonGaussianityLevel;
        ResidualIndependence = other.ResidualIndependence;
        FCorrelationLimit = other.FCorrelationLimit;
        KernelWidth = other.KernelWidth;
        MaximizeResidualIndependence = other.MaximizeResidualIndependence;
    }

    /// <summary>
    /// Which causal discovery algorithm to use. Default: null (auto-select based on data characteristics).
    /// </summary>
    /// <remarks>
    /// <para>When null, the system selects an appropriate algorithm based on data size and type.
    /// For small datasets (≤50 variables), NOTEARS Linear is used.
    /// For medium datasets (≤200 variables), DAGMA Linear is preferred for speed.
    /// For large datasets (&gt;200 variables), FGES is used for scalability.</para>
    /// </remarks>
    public CausalDiscoveryAlgorithmType? Algorithm { get; set; }

    /// <summary>
    /// Significance level for conditional independence tests. Default: null (0.05).
    /// </summary>
    /// <remarks>
    /// <para>Used by constraint-based methods (PC, FCI, MMPC). Lower values are more conservative
    /// (fewer edges). Typical range: 0.01 to 0.10.</para>
    /// </remarks>
    public double? SignificanceLevel { get; set; }

    /// <summary>
    /// L1 sparsity penalty (lambda1). Default: null (algorithm-specific default).
    /// </summary>
    /// <remarks>
    /// <para>Controls the sparsity of the learned graph. Higher values produce sparser (fewer edges) graphs.
    /// Set to 0 for no sparsity penalty. Defaults: NOTEARS Linear and DYNOTEARS 0.1; NOTEARS Nonlinear and Sobolev 0.01; NTS-NOTEARS 0.005;
    /// DAGMA Linear 0.03 and Nonlinear 0.02; GOLEM 0.02 with equal variances and 0.002 without.</para>
    /// </remarks>
    public double? SparsityPenalty { get; set; }

    /// <summary>
    /// Edge weight threshold for pruning. Default: null (0.3; 0 for DYNOTEARS, DirectLiNGAM, ICA-LiNGAM,
    /// VAR-LiNGAM and CCM).
    /// </summary>
    /// <remarks>
    /// <para>After optimization, edges with absolute weight below this threshold are removed.
    /// The NOTEARS paper uses 0.3 as default. Lower values keep more edges; higher values
    /// produce cleaner graphs.</para>
    /// </remarks>
    public double? EdgeThreshold { get; set; }

    /// <summary>
    /// Maximum conditioning set size for constraint-based methods. Default: null (no limit for PC, FCI and
    /// PCMCI, 3 for the others).
    /// </summary>
    /// <remarks>
    /// <para>Limits the size of conditioning sets tested in PC/FCI algorithms.
    /// Higher values are more thorough but exponentially slower.</para>
    /// </remarks>
    public int? MaxConditioningSetSize { get; set; }

    /// <summary>
    /// Maximum number of outer iterations for optimization-based methods. Default: null (100; 1000 for ICA-LiNGAM).
    /// </summary>
    public int? MaxIterations { get; set; }

    /// <summary>
    /// Convergence tolerance for the acyclicity constraint h(W). Default: null (1e-8).
    /// </summary>
    /// <remarks>
    /// <para>The algorithm stops when h(W) &lt; this value, meaning the graph is essentially acyclic.</para>
    /// </remarks>
    public double? AcyclicityTolerance { get; set; }

    /// <summary>
    /// Maximum penalty parameter (rho_max) for augmented Lagrangian methods. Default: null (1e+16; 1e+20 for DYNOTEARS).
    /// </summary>
    public double? MaxPenalty { get; set; }

    // Seed is inherited from ModelOptions (random seed for reproducibility; null = non-deterministic).

    /// <summary>
    /// Variable/feature names to label the graph nodes. Default: null (auto-generated X0, X1, ...).
    /// </summary>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Maximum number of parents per node. Default: null (unlimited).
    /// </summary>
    /// <remarks>
    /// <para>Constraining the in-degree can improve both speed and interpretability.</para>
    /// </remarks>
    public int? MaxParents { get; set; }

    /// <summary>
    /// Whether to also use the discovered causal graph for feature selection in preprocessing.
    /// Default: null (false).
    /// </summary>
    /// <remarks>
    /// <para>When true, the discovered causal parents of the target variable are used to
    /// select features for the downstream prediction model (Option A + B combined).</para>
    /// </remarks>
    public bool? UseForFeatureSelection { get; set; }

    /// <summary>
    /// Loss type for continuous optimization methods. Default: null ("l2").
    /// </summary>
    /// <remarks>
    /// <para>Supported values: "l2" (least squares), "logistic", "poisson".
    /// NOTEARS Linear has all three. DAGMA Linear has no "poisson" and throws for it; NOTEARS Nonlinear, NOTEARS Sobolev and
    /// GOLEM have "l2" only and throw for the others.</para>
    /// </remarks>
    public string? LossType { get; set; }

    /// <summary>
    /// Learning rate of the methods that take gradient steps. Default: null (1e-3).
    /// </summary>
    /// <remarks>
    /// <para>Controls the step size in gradient-based optimization for neural network methods
    /// (DAG-GNN, GraN-DAG, DECI, CGNN, CausalVAE, etc.) and in GOLEM. DAGMA Linear defaults to 3e-4, Nonlinear to 2e-4.</para>
    /// </remarks>
    public double? LearningRate { get; set; }

    private double? _tCdfAttentionLearningRateMultiplier;

    /// <summary>
    /// Multiplier applied to TCDF's attention-logit learning rate after its dimension-squared
    /// Jacobian compensation. Default: null (100).
    /// </summary>
    /// <value>
    /// A positive finite multiplier, or <see langword="null"/> to use TCDF's default of 100.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This changes only how quickly TCDF learns which time lags deserve
    /// attention. Leave it unset unless attention learns much slower or faster than the convolution
    /// filters.</para>
    /// <para>
    /// TCDF's sigmoid-plus-softmax attention path has substantially smaller gradients than its
    /// convolution filters. Increase this value when attention remains diffuse, or decrease it
    /// when attention updates oscillate. The caller-configured <see cref="LearningRate"/> is always
    /// used as the unmodified base learning rate.
    /// </para>
    /// </remarks>
    public double? TCdfAttentionLearningRateMultiplier
    {
        get => _tCdfAttentionLearningRateMultiplier;
        set
        {
            if (value.HasValue &&
                (value.Value <= 0.0 || double.IsNaN(value.Value) || double.IsInfinity(value.Value)))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(value), value,
                    "TCdfAttentionLearningRateMultiplier must be positive and finite.");
            }

            _tCdfAttentionLearningRateMultiplier = value;
        }
    }

    /// <summary>
    /// Maximum lag order for time-series causal discovery methods. Default: null (1 for PCMCI and VAR-LiNGAM, 9 for
    /// CCM, 3 for the others).
    /// </summary>
    /// <remarks>
    /// <para>Controls how many past time steps are considered for lagged effects in methods
    /// like VAR-LiNGAM, DYNOTEARS, PCMCI, and Granger causality.</para>
    /// </remarks>
    public int? MaxLag { get; set; }

    /// <summary>
    /// Number of hidden units in neural network layers. Default: null (64; 10 in the NOTEARS and DAGMA methods).
    /// </summary>
    /// <remarks>
    /// <para>Controls the capacity of neural networks used in deep learning-based causal discovery.
    /// Larger values can model more complex relationships but require more data. In NOTEARS Sobolev, which has no network, it is
    /// the number of basis functions per cause.</para>
    /// </remarks>
    public int? HiddenUnits { get; set; }

    /// <summary>
    /// Number of inner gradient descent steps per outer augmented Lagrangian iteration. Default: null (algorithm-specific).
    /// </summary>
    /// <remarks>
    /// <para>Used by MCSL (default: 30), NOTEARS Low-Rank (default: 20), and similar algorithms.
    /// Higher values improve convergence per outer step but increase computation time.</para>
    /// </remarks>
    public int? InnerIterations { get; set; }

    /// <summary>
    /// Maximum rank for low-rank matrix factorizations. Default: null (10).
    /// </summary>
    /// <remarks>
    /// <para>Used by NOTEARS Low-Rank (W = A*B^T factorization).
    /// Higher rank allows more complex graphs but increases parameters quadratically.</para>
    /// </remarks>
    public int? MaxRank { get; set; }

    /// <summary>
    /// Correlation threshold for edge inclusion in constraint-based time-series methods. Default: null (0.1; 0 for
    /// CCM, where it is the smallest skill).
    /// </summary>
    /// <remarks>
    /// <para>Used by LPCMCI, TSFCI, and other time-series methods to filter weak correlations
    /// before running conditional independence tests.</para>
    /// </remarks>
    public double? CorrelationThreshold { get; set; }

    /// <summary>
    /// Minimum relative asymmetry (in [0, 1]) between the two cross-map skills of a pair before CCM
    /// prunes the weaker reverse direction. Default: null, which keeps both directions, as in the paper.
    /// </summary>
    /// <value>
    /// A finite value in <c>[0, 1]</c>, or <see langword="null"/> to keep both directions.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> CCM decides which of two series drives the other by checking which
    /// one predicts the other better. Real data almost always makes one direction score a little
    /// higher by chance, so without a margin the algorithm would claim a cause for every pair it
    /// looks at. This setting is that margin.
    ///
    /// It is a RELATIVE margin, not an absolute one: the gap between the two skills is divided by the
    /// larger of them, so at 0.2 the weaker direction has to be at least 20% below the
    /// stronger one. Skills of 0.5 and 0.4 clear it; 0.9 and 0.75 do not, even though their absolute
    /// gap is larger. Raise it toward 1 for fewer, more confident arrows; lower it toward 0 for more
    /// arrows, more of which will be guesses. Pairs that do not clear the margin keep both
    /// directions, which is how CCM reports genuine mutual coupling. Leave it unset to keep
    /// every direction that passes the tests.</para>
    /// <para><b>Reference:</b> Sugihara et al., "Detecting Causality in Complex Ecosystems," Science, 2012.</para>
    /// <para>Used by <see cref="AiDotNet.CausalDiscovery.TimeSeries.CCMAlgorithm{T}"/>. For a pair
    /// (X, Y) with forward/backward cross-map skills f and b, the relative asymmetry is
    /// |f - b| / (max(f, b) + eps). When it meets or exceeds this threshold the dominant direction is
    /// kept and the weaker one is zeroed; below it, both directions are retained as genuine
    /// bidirectional coupling. Raising the value keeps only more strongly asymmetric edges (fewer
    /// pruned reverse links); lowering it prunes more aggressively. Must be within [0, 1].</para>
    /// </remarks>
    public double? DirectionalityAsymmetryThreshold { get; set; }

    /// <summary>
    /// Concavity parameter (gamma) for MCP/SCAD penalty functions. Default: null (algorithm-specific).
    /// </summary>
    /// <remarks>
    /// <para>Used by CCDr and other methods using non-convex penalties.
    /// Controls the transition from L1 to constant penalty. Typical values: 1.5-3.7.</para>
    /// </remarks>
    public double? ConcavityParameter { get; set; }

    /// <summary>
    /// Weight of the penalty on the fitted functions in NOTEARS Sobolev. Default: null (0.01).
    /// </summary>
    /// <remarks>
    /// <para>The penalty is half this weight times the mean square of the fitted values, so it shrinks the functions.
    /// Distinct from <see cref="SparsityPenalty"/> (L1).</para>
    /// </remarks>
    public double? SobolevWeight { get; set; }

    /// <summary>
    /// Initialization scale for weight matrices or low-rank factors. Default: null (algorithm-specific).
    /// </summary>
    /// <remarks>
    /// <para>Controls the magnitude of initial weight values in optimization-based methods.
    /// For NOTEARS Low-Rank, this sets the scale of A,B factors (A*B^T ≈ scale² * rank).
    /// Too small values slow convergence; too large values cause acyclicity constraint issues.</para>
    /// </remarks>
    public double? InitScale { get; set; }

    /// <summary>
    /// Maximum number of training epochs for deep learning-based methods. Default: null (algorithm-specific).
    /// </summary>
    /// <remarks>
    /// <para>Used by CGNN, GraN-DAG, TCDF, and other neural network methods. Higher values allow
    /// more training but risk overfitting on small datasets.</para>
    /// </remarks>
    public int? MaxEpochs { get; set; }

    /// <summary>
    /// Initial log-variance for variational parameters in GAE and similar methods. Default: null (-4.0).
    /// </summary>
    /// <remarks>
    /// <para>Controls how tightly the initial posterior is centered around the mean.
    /// More negative values create a tighter initial posterior (lower variance).</para>
    /// </remarks>
    public double? InitialLogVariance { get; set; }

    /// <summary>
    /// Default KL divergence weight for variational methods (GAE, CausalVAE). Default: null (0.01).
    /// </summary>
    /// <remarks>
    /// <para>Scales the KL divergence term in the ELBO loss. Higher values enforce stronger
    /// regularization toward the prior but can hurt reconstruction quality.</para>
    /// </remarks>
    public double? DefaultKlWeight { get; set; }

    /// <summary>
    /// Maximum KL divergence weight after warm-up. Default: null (0.25).
    /// </summary>
    /// <remarks>
    /// <para>When KL warm-up is enabled, the KL weight ramps linearly from <see cref="DefaultKlWeight"/>
    /// to this value over the first 25% of training epochs to prevent posterior collapse.</para>
    /// </remarks>
    public double? MaxKlWeight { get; set; }

    /// <summary>
    /// Whether to use KL weight warm-up schedule. Default: null (true).
    /// </summary>
    /// <remarks>
    /// <para>When true, the KL weight ramps linearly from <see cref="DefaultKlWeight"/> to
    /// <see cref="MaxKlWeight"/> over the first 25% of epochs. When false, uses a fixed weight.</para>
    /// </remarks>
    public bool? UseKlWarmUp { get; set; }

    /// <summary>
    /// Significance level of the condition-selection step of PCMCI. Default: null (0.2).
    /// </summary>
    /// <remarks>
    /// <para>A lagged variable stays in the conditioning sets while its p-value is at most this level. Larger values keep
    /// more conditions. <see cref="SignificanceLevel"/> is the level of the final tests. Any other method throws when
    /// this is set.</para>
    /// </remarks>
    public double? ConditionSelectionAlpha { get; set; }

    /// <summary>
    /// Shortest lag that PCMCI tests, from 0 to <see cref="MaxLag"/>. Default: null (0).
    /// </summary>
    /// <remarks>
    /// <para>Set 1 to leave out links between values of the same time. Any other method throws when this is set.</para>
    /// </remarks>
    public int? MinLag { get; set; }

    /// <summary>
    /// How PCMCI corrects the p-values of its lagged links, and Granger causality and CCM those of their pairs, for the
    /// number of tests. Default: null (no correction).
    /// </summary>
    /// <remarks>
    /// <para>Links at lag 0 are not corrected, as in tigramite. Any other method throws when this is set.</para>
    /// </remarks>
    public FalseDiscoveryRateMethod? FalseDiscoveryRateMethod { get; set; }

    /// <summary>
    /// Longest discriminating path, in edges, that orientation rule R4 of FCI uses. Default: null (no limit).
    /// </summary>
    /// <remarks>
    /// <para>This limits rule R4 only: the search for separating sets on possibly d-connecting paths (Possible-D-SEP)
    /// has no limit. The shortest discriminating path has 3 edges, so smaller values switch the rule off. Any other
    /// method throws when this is set.</para>
    /// </remarks>
    public int? MaxPathLength { get; set; }

    /// <summary>
    /// Weight of the L2 penalty on the network weights in NOTEARS Nonlinear, NTS-NOTEARS and DAGMA Nonlinear. Default: null
    /// (0.01; 0.005 in DAGMA Nonlinear).
    /// </summary>
    /// <remarks>
    /// <para>Any other method throws when this is set.</para>
    /// </remarks>
    public double? WeightDecay { get; set; }

    /// <summary>
    /// What PC does when two colliders give an edge opposite directions. Default: null
    /// (<see cref="Enums.ColliderPriority.KeepExisting"/>).
    /// </summary>
    /// <remarks>
    /// <para>Any other method throws when this is set.</para>
    /// </remarks>
    public ColliderPriority? ColliderPriority { get; set; }

    /// <summary>
    /// Edges you know to be there, as column indices (cause, effect), for PC, FCI and DAGMA Linear. Default: null (none).
    /// </summary>
    /// <remarks>
    /// <para>
    /// PC and FCI still test the edge. When the tests keep it, it gets this direction. DAGMA Linear rewards a
    /// weight on the edge instead of penalizing it, which doesn't guarantee that it stays. An index that the data don't
    /// have, a cycle, or an edge that is also forbidden throws, and so does any other method when this is set.
    /// </para>
    /// <para><b>For Beginners:</b> use this for what you know beforehand, such as that age can influence income.</para>
    /// </remarks>
    public (int From, int To)[]? RequiredEdges { get; set; }

    /// <summary>
    /// Edges that cannot be there, as column indices (cause, effect), for PC, FCI, DAGMA Linear and CAM-UV. Default: null
    /// (none).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Forbid both directions to keep two variables apart. When only one direction is forbidden and the tests of PC
    /// or FCI keep the edge, it gets the other direction. For FCI that is a strong statement, as in causal-learn: it also
    /// excludes that a hidden variable causes both, unless <see cref="ForbiddenEdgesAllowHiddenCauses"/> is set.
    /// CAM-UV can still find a hidden cause of the two. An index that the data don't have, or an edge that is also
    /// required, throws, and so does any other method when this is set.
    /// </para>
    /// <para><b>For Beginners:</b> use this for what is impossible, such as that income influences age.</para>
    /// </remarks>
    public (int From, int To)[]? ForbiddenEdges { get; set; }

    /// <summary>
    /// The independence test of PC and FCI. Default: null (<see cref="ConditionalIndependenceTest.FisherZ"/>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The test only decides the graph: edge weights are linear effects whatever the test. Any other method throws when
    /// this is set.
    /// </para>
    /// </remarks>
    public ConditionalIndependenceTest? IndependenceTest { get; set; }

    /// <summary>
    /// Whether FCI gives the same graph for every order of the columns. Default: null (false, as in causal-learn).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The tests of a limited sample can contradict each other, and then the order in which the rules are applied decides
    /// the marks. When this is true, each rule first collects all its marks and then sets them together. An arrowhead
    /// wins over a tail, so contradicting evidence shows as a two-headed edge (Colombo and Maathuis 2014). Separating
    /// sets of one size are all collected too, which takes more tests.
    /// </para>
    /// <para>
    /// The graph then no longer depends on the order, but it isn't closer to the truth: in simulations slightly fewer
    /// marks were right than without it. When a p-value equals the significance level up to rounding, the order can still
    /// matter. Any other method throws when this is set.
    /// </para>
    /// </remarks>
    public bool? OrderIndependentOrientation { get; set; }

    /// <summary>
    /// What a forbidden edge from a to b means for FCI when the tests keep a and b adjacent. Default: null (false: b causes
    /// a, as in causal-learn).
    /// </summary>
    /// <remarks>
    /// <para>
    /// When this is true, the edge only gets an arrowhead at a: either b causes a or a hidden variable causes both.
    /// Any other method throws when this is set.
    /// </para>
    /// </remarks>
    public bool? ForbiddenEdgesAllowHiddenCauses { get; set; }

    /// <summary>
    /// How DirectLiNGAM measures which variable is not caused by the others. Default: null (PairwiseLikelihood). Any other
    /// method throws when this is set.
    /// </summary>
    public LingamMeasure? LingamMeasure { get; set; }

    /// <summary>
    /// Pairs of column indices for which DirectLiNGAM knows that the first variable affects the second, directly or through
    /// other variables. Default: null (none).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The first variable then comes before the second in the causal order. That alone does not put an edge between them:
    /// edges are still those that the data support. A cycle, or a path that <see cref="ForbiddenPaths"/> contradicts, throws.
    /// So does an indirect contradiction, such as 0 to 1 and 1 to 2 required with 0 to 2 forbidden, which the Python package
    /// lingam accepts.
    /// Any other method throws when this is set; for direct effects see <see cref="RequiredEdges"/>.
    /// </para>
    /// </remarks>
    public (int From, int To)[]? RequiredPaths { get; set; }

    /// <summary>
    /// Pairs of column indices for which DirectLiNGAM knows that the first variable does not affect the second, neither
    /// directly nor through other variables. Default: null (none).
    /// </summary>
    /// <remarks>
    /// <para>
    /// There is then no edge from the first variable to the second. As in lingam, forbidding only one direction also puts
    /// the second variable before the first; forbid both directions when neither affects the other. Any other method throws
    /// when this is set.
    /// </para>
    /// </remarks>
    public (int From, int To)[]? ForbiddenPaths { get; set; }

    /// <summary>
    /// Whether <see cref="RequiredPaths"/> and <see cref="ForbiddenPaths"/> only guide DirectLiNGAM's search for the next
    /// variable, instead of fixing the order. Default: null (false). Any other method throws when this is set.
    /// </summary>
    /// <remarks>
    /// <para>Edges against <see cref="ForbiddenPaths"/> are left out either way.</para>
    /// </remarks>
    public bool? ApplyPathsSoftly { get; set; }

    /// <summary>
    /// How VAR-LiNGAM chooses the number of lags, up to <see cref="MaxLag"/>. Default: null (Bic). Any other method throws
    /// when this is set.
    /// </summary>
    public LagSelectionCriterion? LagSelection { get; set; }

    /// <summary>
    /// Whether VAR-LiNGAM estimates the effects within a time step and from earlier ones together with an adaptive lasso,
    /// which removes the effects that the data don't support. Default: null (true). Any other method throws when this is set.
    /// </summary>
    /// <remarks>
    /// <para>When this is false, the lagged effects follow from the vector autoregression, and hardly any is exactly zero.</para>
    /// </remarks>
    public bool? PruneLaggedEffects { get; set; }

    /// <summary>
    /// Whether VAR-LiNGAM and DYNOTEARS subtract the mean of each series first, and with <see cref="SeriesLengths"/> that of
    /// each recording. Default: null (true). Any other method throws when this is set.
    /// </summary>
    /// <remarks>
    /// <para>
    /// false gives the result of the Python packages lingam and causalnex, which have no intercept and leave centring to their
    /// caller. In VAR-LiNGAM that changes the causal order when a mean is far from zero: with a mean of 10 on 57 of 100 simulated data sets.
    /// </para>
    /// </remarks>
    public bool? CentreSeries { get; set; }

    /// <summary>
    /// The rows of each separate recording, in the order in which the recordings are stacked in the data, for methods with
    /// lags. Default: null (the data are one series).
    /// </summary>
    /// <remarks>
    /// <para>
    /// No row then counts as the past of a row of another recording. The lengths must add up to the number of rows, and each
    /// must be larger than the largest lag. All recordings must follow the same causal structure. PCMCI also needs them to
    /// have the same means, as in tigramite; the other methods subtract the mean of each recording. Methods without lags throw
    /// when this is set.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> use this when you measured the same thing several times, for example ten patients for one hour
    /// each. Without it, the first minute of a patient looks like the consequence of the last minute of the one before.
    /// </para>
    /// </remarks>
    public int[]? SeriesLengths { get; set; }

    /// <summary>
    /// The L1 penalty of DYNOTEARS on the links from the past; <see cref="SparsityPenalty"/> is then only for the links within
    /// one time. Default: null (the value of <see cref="SparsityPenalty"/>). Any other method throws when this is set.
    /// </summary>
    /// <remarks>
    /// <para>A larger value keeps fewer links from the past. causalnex calls it lambda_a.</para>
    /// </remarks>
    public double? LaggedSparsityPenalty { get; set; }

    /// <summary>
    /// How many variables at most explain another one together in the search of RCD and CAM-UV. Default: null (2).
    /// </summary>
    /// <remarks>
    /// <para>The number of sets that are examined grows quickly with it: with 20 variables there are 1,330 sets of up to 3
    /// variables, and 21,679 sets of up to 5. RCD examines sets of one more than this number, CAM-UV sets of this number
    /// but at least 2, as the authors' code does.</para>
    /// <para><b>For Beginners:</b> Raise it when an effect has several causes that only show themselves together.</para>
    /// </remarks>
    public int? MaxExplanatoryVariables { get; set; }

    /// <summary>
    /// RCD: variables count as correlated when the p-value of Pearson's correlation is below this. Default: null (0.01).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller value asks for stronger evidence before two variables are linked.</para>
    /// </remarks>
    public double? CorrelationLevel { get; set; }

    /// <summary>
    /// RCD: a set of variables is only used when the Shapiro-Wilk test finds each of them non-normal with a p-value of at
    /// most this. Default: null (0.01).
    /// </summary>
    /// <remarks>
    /// <para>The direction of a linear effect cannot be found from normally distributed data. RCD leaves such variables
    /// without a direction instead of guessing one.</para>
    /// <para><b>For Beginners:</b> A larger value lets RCD use data that look more like a bell curve, at the risk of wrong
    /// directions.</para>
    /// </remarks>
    public double? NonGaussianityLevel { get; set; }

    /// <summary>
    /// RCD and CAM-UV: how to decide whether a residual is independent of a variable. Default: null (the HSIC test, with
    /// <see cref="SignificanceLevel"/>).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both choices detect relations of any shape. The default gives a p-value; the other one
    /// compares a number between 0 and 1 with <see cref="FCorrelationLimit"/>.</para>
    /// </remarks>
    public ResidualIndependenceMeasure? ResidualIndependence { get; set; }

    /// <summary>
    /// RCD and CAM-UV with <see cref="ResidualIndependence"/> = FCorrelation: values are independent when their
    /// F-correlation is below this. Default: null (0.5).
    /// </summary>
    /// <remarks>
    /// <para>The F-correlation of independent values is not 0 and falls with the number of samples, so the best limit
    /// depends on the size of the data.</para>
    /// <para><b>For Beginners:</b> A smaller value asks for stronger independence, which gives fewer arrows.</para>
    /// </remarks>
    public double? FCorrelationLimit { get; set; }

    /// <summary>
    /// RCD: how the kernel width of the HSIC test follows from the data. Default: null (the median distance).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> It decides which samples count as close to each other. The default suits most data.</para>
    /// </remarks>
    public KernelWidthRule? KernelWidth { get; set; }

    /// <summary>
    /// RCD: whether a regression on several variables whose residual is not independent of them is fitted again, this time
    /// for the most independent residual. Default: null (false).
    /// </summary>
    /// <remarks>
    /// <para>It can find ancestors that least squares misses when a hidden cause biases the slopes, and it takes longer.
    /// </para>
    /// <para><b>For Beginners:</b> Turn it on when you expect hidden causes and have time to spare.</para>
    /// </remarks>
    public bool? MaximizeResidualIndependence { get; set; }

    /// <summary>
    /// CausalVAE: whether the last weights of a concept's network change their sign when the network starts out falling, so that
    /// all of them start out rising. Default: null (false), the authors' start.
    /// </summary>
    /// <remarks>
    /// <para>With the authors' start, a run sometimes ends without any edge although the variables are linked. On the test data
    /// that happened in 12 of 192 runs of the authors' own model, and in none of 192 with this setting. Independent variables
    /// gave no edge in 64 of 64 runs either way.</para>
    /// <para><b>For Beginners:</b> Turn it on when CausalVAE reports no edges and you expect some.</para>
    /// </remarks>
    public bool? RisingConceptStart { get; set; }

    /// <summary>
    /// Whether the Granger test of a pair also holds the past of all other columns fixed. Default: null (false, the test of one
    /// pair alone). True avoids links that only come from a third column, and needs more rows.
    /// </summary>
    /// <remarks>
    /// <para>Any other method throws when this is set.</para>
    /// </remarks>
    public bool? ConditionOnOtherSeries { get; set; }

    /// <summary>
    /// How many past values of a variable CCM uses to describe its state (E). Default: null, which chooses for each variable the
    /// number, up to <see cref="MaxLag"/> + 1, that predicts its next value best.
    /// </summary>
    /// <remarks>
    /// <para>Any other method throws when this is set.</para>
    /// </remarks>
    public int? EmbeddingDimension { get; set; }

    /// <summary>
    /// How many random sets of times and shifted copies CCM compares each pair with. Default: null (100). More give a finer
    /// p-value and take longer.
    /// </summary>
    /// <remarks>
    /// <para>Any other method throws when this is set.</para>
    /// </remarks>
    public int? CrossMapSamples { get; set; }
}
