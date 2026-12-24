using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Support Vector Machine classifiers.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Support Vector Machines (SVMs) find the optimal hyperplane that maximizes the margin
/// between classes. They are particularly effective in high-dimensional spaces and
/// can handle non-linear classification using kernel functions.
/// </para>
/// <para><b>For Beginners:</b> SVMs are like drawing the best possible line between classes!
///
/// Imagine you have red and blue dots on paper. You want to draw a line that:
/// 1. Separates the red dots from the blue dots
/// 2. Stays as far as possible from both sets of dots
///
/// The "margin" is the gap between the line and the nearest dots on each side.
/// SVMs find the line that maximizes this margin.
///
/// Key concepts:
/// - C parameter: How much to penalize misclassifications (higher = stricter)
/// - Kernel: How to measure similarity between points (linear, RBF, polynomial)
/// - Support vectors: The dots closest to the line that define its position
///
/// SVMs work great when:
/// - You have clear separation between classes
/// - You have many features but not tons of samples
/// - You need a robust classifier
/// </para>
/// </remarks>
public class SVMOptions<T> : ClassifierOptions<T>, IClassWeightOptions
{
    /// <summary>
    /// Gets or sets the regularization parameter C.
    /// </summary>
    /// <value>
    /// The regularization strength. Default is 1.0.
    /// </value>
    /// <remarks>
    /// <para>
    /// C controls the trade-off between achieving a low training error and a low
    /// testing error (generalization). Higher C means less regularization and
    /// the model will try harder to classify all training points correctly.
    /// </para>
    /// <para><b>For Beginners:</b> C controls how strictly the SVM fits the training data.
    ///
    /// - C = 0.01: Very flexible boundary, allows many misclassifications
    /// - C = 1.0: Balanced (default), good starting point
    /// - C = 100: Very strict, tries to classify all training points correctly
    ///
    /// If your model overfits (high training accuracy, low test accuracy), try lower C.
    /// If your model underfits (low training accuracy), try higher C.
    /// </para>
    /// </remarks>
    public double C { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the kernel type.
    /// </summary>
    /// <value>
    /// The kernel function to use. Default is RBF.
    /// </value>
    /// <remarks>
    /// <para>
    /// The kernel determines how similarity between samples is computed.
    /// Different kernels can capture different types of relationships.
    /// </para>
    /// <para><b>For Beginners:</b> Kernels let SVMs work with non-linear boundaries!
    ///
    /// - Linear: Straight line/plane separation (fast, works when data is linearly separable)
    /// - RBF (Radial Basis Function): Flexible curves (most popular, handles complex patterns)
    /// - Polynomial: Curved boundaries with polynomial degree
    /// - Sigmoid: S-shaped curves (similar to neural networks)
    ///
    /// Start with RBF - it works well for most problems.
    /// Use Linear if you have many features or need speed.
    /// </para>
    /// </remarks>
    public KernelType Kernel { get; set; } = KernelType.RBF;

    /// <summary>
    /// Gets or sets a kernel of your own.
    /// </summary>
    /// <value>Null by default, using the built-in <see cref="Kernel"/> selection.</value>
    /// <remarks>
    /// <para>
    /// It replaces <see cref="Kernel"/> and must be symmetric. It is called from one thread at a time. A saved model does
    /// not contain it, so set it in the options of the model that loads the file.
    /// </para>
    /// <para><b>For Beginners:</b> A kernel tells the model how alike two rows are. Write your own when you know what
    /// makes two of your rows alike and the built-in choices do not capture it.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public IKernelFunction<T>? CustomKernel { get; set; }

    /// <summary>
    /// Gets or sets the kernel coefficient gamma.
    /// </summary>
    /// <value>
    /// The gamma value, or null to derive it as <see cref="GammaMode"/> says. Default is null.
    /// </value>
    /// <remarks>
    /// <para>
    /// Gamma defines how far the influence of a single training example reaches.
    /// Low gamma means 'far' (smoother decision boundary), high gamma means 'close'
    /// (more complex, wiggly boundary).
    /// </para>
    /// <para><b>For Beginners:</b> Gamma controls the "reach" of each training point.
    ///
    /// - Low gamma (0.001): Each point influences a large area (smooth boundary)
    /// - High gamma (10.0): Each point only influences nearby points (complex boundary)
    ///
    /// If null, gamma is set automatically based on your data.
    /// Too high gamma = overfitting
    /// Too low gamma = underfitting
    /// </para>
    /// </remarks>
    public double? Gamma { get; set; } = null;

    /// <summary>
    /// Gets or sets how gamma is derived from the training data when none is given.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A <see cref="Gamma"/> that you set yourself always wins over this. The derived value does not change that option, so training again
    /// on other data derives it again.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Scale takes the size of your numbers into account and is the safe choice. Auto only counts the columns and
    /// suits columns that were already standardized.
    /// </para>
    /// </remarks>
    /// <value>Default is <see cref="KernelGammaMode.Scale"/>, as in scikit-learn (gamma="scale").</value>
    public KernelGammaMode GammaMode { get; set; } = KernelGammaMode.Scale;

    /// <summary>
    /// Gets or sets the degree for polynomial kernel.
    /// </summary>
    /// <value>
    /// The polynomial degree. Default is 3.
    /// </value>
    /// <remarks>
    /// Only used when Kernel is Polynomial.
    /// Higher degrees can model more complex relationships but may overfit.
    /// </remarks>
    public int Degree { get; set; } = 3;

    /// <summary>
    /// Gets or sets the independent term (coef0) in kernel function.
    /// </summary>
    /// <value>
    /// The coefficient. Default is 0.0.
    /// </value>
    /// <remarks>
    /// Used in polynomial and sigmoid kernels.
    /// </remarks>
    public double Coef0 { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the tolerance for stopping criterion.
    /// </summary>
    /// <value>
    /// The tolerance. Default is 0.001.
    /// </value>
    /// <remarks>
    /// <para>
    /// The solver iterates until the change in the objective function is below
    /// this threshold. Lower values mean more precise solutions but longer training.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the maximum number of solver steps for each two-class machine.
    /// </summary>
    /// <value>
    /// The maximum number of steps, or -1 (the default) for no limit.
    /// </value>
    /// <remarks>
    /// A step changes two training rows, so a fit usually needs more steps than there are rows. When the limit is reached
    /// the model works but is not the best one, and its <c>Converged</c> is false.
    /// </remarks>
    public int MaxIterations { get; set; } = -1;

    /// <summary>
    /// Gets or sets whether to use shrinking heuristic.
    /// </summary>
    /// <value>
    /// True to use shrinking (default), false otherwise.
    /// </value>
    /// <remarks>
    /// Shrinking can speed up training by focusing on active support vectors.
    /// It usually helps but can sometimes slow things down.
    /// </remarks>
    [OptionBehaviourExempt("Changes which multipliers the SMO solver considers between steps; both settings stop at the same KKT tolerance, so a fitted model at test scale cannot show it.")]
    public bool Shrinking { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to calculate probability estimates.
    /// </summary>
    /// <value>
    /// True to enable probability estimation. Default is false.
    /// </value>
    /// <remarks>
    /// <para>
    /// When true, the SVM will be trained to output probability estimates.
    /// This uses Platt scaling and requires extra cross-validation during training.
    /// </para>
    /// <para><b>For Beginners:</b> Should the SVM output probabilities?
    ///
    /// With Probability = true:
    /// - PredictProbabilities() returns actual probabilities (0.0 to 1.0)
    /// - Training takes longer (it repeats on parts of the data, see CalibrationFolds)
    ///
    /// With Probability = false:
    /// - PredictProbabilities() throws, because the model has no probabilities
    /// - Faster training
    ///
    /// Enable this if you need calibrated probability outputs.
    /// </para>
    /// </remarks>
    public bool Probability { get; set; } = false;

    /// <summary>
    /// Gets or sets the number of cross-validation folds behind the probabilities.
    /// </summary>
    /// <value>At least 2. Default is 5, as in LIBSVM and scikit-learn.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each fold sets aside rows to check how well scores predict the
    /// observed labels. More folds require more training runs.</para>
    /// Only used with <see cref="Probability"/>. Every machine is trained once more per fold. The rows are dealt into the
    /// folds at random; set <c>Seed</c> to repeat a result. Without one, every training draws a new
    /// one, which the model's <c>UsedSeed</c> shows.
    /// </remarks>
    public int CalibrationFolds { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether a tie between classes goes to the one with the largest decision value.
    /// </summary>
    /// <value>False (the default, as in scikit-learn) for the first of the tied classes.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this to use the strength of the decisions to settle
    /// equal vote counts. It does not use calibrated probabilities.</para>
    /// With more than two classes and one machine per pair, several classes can win equally many pairs. Has no effect with
    /// two classes or <see cref="OneVsRest"/>, which always takes the largest decision value.
    /// </remarks>
    public bool BreakTies { get; set; }

    /// <summary>
    /// Gets or sets how the classes are weighted.
    /// </summary>
    /// <value>Default is <see cref="Enums.ClassWeightMode.None"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Balanced compensates for classes with fewer examples.
    /// Use Custom to choose the costs yourself in <see cref="ClassWeights"/>.</para>
    /// The weight of its class multiplies the C of a row, so mistakes on a class with a large weight cost more.
    /// <c>Balanced</c> gives a class the weight rows / (classes * rows of the class).
    /// </remarks>
    public ClassWeightMode ClassWeightMode { get; set; } = ClassWeightMode.None;

    /// <summary>
    /// Gets or sets the weight per class label, for <see cref="Enums.ClassWeightMode.Custom"/>. Unlisted labels weigh 1.
    /// </summary>
    /// <value>Null by default. Custom weighting requires a nonempty dictionary. Unlisted labels weigh 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A weight of 2 doubles the contribution of rows with that label.
    /// If you also supply row weights, the two weights multiply.</para>
    /// </remarks>
    public Dictionary<double, double>? ClassWeights { get; set; }

    /// <summary>
    /// Gets or sets whether to use one-vs-rest or one-vs-one for multi-class.
    /// </summary>
    /// <value>
    /// True for one-vs-rest, false for one-vs-one. Default is false (OvO).
    /// </value>
    /// <remarks>
    /// <para>
    /// For multi-class classification:
    /// - One-vs-One (OvO): Train n*(n-1)/2 classifiers, one for each pair of classes
    /// - One-vs-Rest (OvR): Train n classifiers, each separating one class from all others
    /// </para>
    /// <para><b>For Beginners:</b> How to handle more than 2 classes?
    ///
    /// OvO (default):
    /// - Creates classifiers for every pair of classes
    /// - More classifiers but each is simpler
    /// - Often works better in practice
    ///
    /// OvR:
    /// - Creates one classifier per class
    /// - Each classifier separates one class from "everything else"
    /// - Fewer classifiers but each may be harder to train
    /// </para>
    /// </remarks>
    public bool OneVsRest { get; set; } = false;

    /// <summary>
    /// Gets or sets the cache size in MB for kernel computations.
    /// </summary>
    /// <value>
    /// The cache size in megabytes. Default is 200.
    /// </value>
    [OptionBehaviourExempt("Bounds the kernel-row cache of the SMO solver only: every cache size gives the same multipliers, so a fit cannot show it.")]
    public double CacheSize { get; set; } = 200.0;

    /// <summary>
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate()
    {
        if (!(C > 0.0) || double.IsInfinity(C)) throw new InvalidOperationException($"C must be positive and finite, but is {C}.");
        if (!Enum.IsDefined(typeof(KernelType), Kernel)) throw new InvalidOperationException($"Unknown Kernel {Kernel}.");
        if (!Enum.IsDefined(typeof(KernelGammaMode), GammaMode)) throw new InvalidOperationException($"Unknown GammaMode {GammaMode}.");
        if (Gamma is { } gamma && (!(gamma >= 0.0) || double.IsInfinity(gamma)))
            throw new InvalidOperationException($"Gamma must be zero or more and finite, but is {gamma}.");
        if (Degree < 0) throw new InvalidOperationException($"Degree must be zero or more, but is {Degree}.");
        if (double.IsNaN(Coef0) || double.IsInfinity(Coef0))
            throw new InvalidOperationException($"Coef0 must be finite, but is {Coef0}.");
        if (!(Tolerance > 0.0) || double.IsInfinity(Tolerance))
            throw new InvalidOperationException($"Tolerance must be positive and finite, but is {Tolerance}.");
        if (MaxIterations < 1 && MaxIterations != -1)
            throw new InvalidOperationException($"MaxIterations must be at least 1, or -1 for no limit, but is {MaxIterations}.");
        if (!(CacheSize >= 0.0)) throw new InvalidOperationException($"CacheSize must be zero or more, but is {CacheSize}.");
        if (CalibrationFolds < 2)
            throw new InvalidOperationException($"CalibrationFolds must be at least 2, but is {CalibrationFolds}.");
        if (!(DecisionThreshold >= 0.0 && DecisionThreshold <= 1.0))
            throw new InvalidOperationException($"DecisionThreshold must be between 0 and 1, but is {DecisionThreshold}.");
        if (DecisionThreshold != 0.5 && !Probability)
            throw new InvalidOperationException("DecisionThreshold is a probability, so it needs Probability set to true.");
        TrainingWeights.ValidateOptions(this);
    }
}
