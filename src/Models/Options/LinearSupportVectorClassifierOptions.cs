using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <c>LinearSupportVectorClassifier</c>. The defaults are those of scikit-learn's LinearSVC.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Start with the defaults and scale your features to similar ranges. If the model is weaker
/// than expected, try other values of <see cref="C"/>, such as 0.01, 0.1, 10 and 100.
/// </para>
/// <para><b>Reference.</b> Fan et al. (2008), <a href="https://www.jmlr.org/papers/v9/fan08a.html">LIBLINEAR</a>,
/// describe the squared-hinge and one-vs-rest defaults. The other default values follow
/// <a href="https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html">scikit-learn's LinearSVC</a>.
/// <see cref="L1Ratio"/> defaults to zero to reproduce its squared L2 penalty.</para>
/// <para><b>Model size.</b> For D input features a binary fit stores D coefficients and an intercept.
/// With K classes above two it stores K rows, each with D coefficients and its own intercept. Disabling
/// the intercept fixes the stored offset at zero. No support-vector rows are needed for prediction.</para>
/// </remarks>
public class LinearSupportVectorClassifierOptions<T> : ClassifierOptions<T>, IClassWeightOptions
{
    /// <summary>Creates settings with the default linear SVM configuration.</summary>
    public LinearSupportVectorClassifierOptions()
    {
    }

    /// <summary>Copies all settings and gives the new instance its own class-weight dictionary.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public LinearSupportVectorClassifierOptions(LinearSupportVectorClassifierOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        TaskType = other.TaskType;
        DecisionThreshold = other.DecisionThreshold;
        Seed = other.Seed;
        C = other.C;
        Loss = other.Loss;
        L1Ratio = other.L1Ratio;
        MultiClass = other.MultiClass;
        Tolerance = other.Tolerance;
        MaxIterations = other.MaxIterations;
        UseIntercept = other.UseIntercept;
        InterceptScaling = other.InterceptScaling;
        ClassWeightMode = other.ClassWeightMode;
        ClassWeights = other.ClassWeights is { } weights
            ? new Dictionary<double, double>(weights, weights.Comparer)
            : null;
    }

    /// <summary>
    /// Gets or sets what a mistake costs compared to the size of the weights.
    /// </summary>
    /// <value>Positive. Default is 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A small value gives a simpler model that accepts mistakes on the training data. A large
    /// value fits the training data more closely and can overfit.
    /// </para>
    /// </remarks>
    public double C { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the loss of a row. Not used by <see cref="LinearSvmMultiClass.CrammerSinger"/>, which has its own.
    /// </summary>
    /// <value>Default is <see cref="LinearSvmLoss.SquaredHinge"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both losses charge for examples inside the margin. Squaring the
    /// charge gives large violations more influence on the fitted boundary.</para>
    /// </remarks>
    [PaperDefault(LinearSvmLoss.SquaredHinge, Source = "Fan et al. 2008, Sec. 3.1: \"the default classifier L2-SVM\", the squared loss of Sec. 2")]
    public LinearSvmLoss Loss { get; set; } = LinearSvmLoss.SquaredHinge;

    /// <summary>
    /// Gets or sets how much of the penalty is on the absolute weights instead of their squares.
    /// </summary>
    /// <value>
    /// From 0 to 1. Default is 0, squares only. 1 is scikit-learn's penalty "l1", and values between mix both. Every value
    /// works with both losses.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With more than 0, the model sets the weights of features it does not need to exactly
    /// zero.
    /// </para>
    /// </remarks>
    public double L1Ratio { get; set; }

    /// <summary>
    /// Gets or sets how more than two classes are handled.
    /// </summary>
    /// <value>Default is <see cref="LinearSvmMultiClass.OneVsRest"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> OneVsRest compares each class with all others. CrammerSinger fits
    /// the class scores jointly and requires a squared L2 penalty.</para>
    /// </remarks>
    [PaperDefault(LinearSvmMultiClass.OneVsRest, Source = "Fan et al. 2008, Sec. 2: \"For multi-class problems, we implement the one-vs-the-rest strategy\"")]
    public LinearSvmMultiClass MultiClass { get; set; } = LinearSvmMultiClass.OneVsRest;

    /// <summary>
    /// Gets or sets how exact the weights are.
    /// </summary>
    /// <value>Positive. Default is 0.0001.</value>
    /// <remarks>
    /// Training stops when the objective is proven to be within the square of this, relative to its value, of the best
    /// possible one. Below about 3e-7 rounding decides instead.
    /// <para><b>For Beginners:</b> A smaller tolerance asks the solver to get closer to the best fit
    /// and can require more iterations.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the most rounds of training for each machine.
    /// </summary>
    /// <value>At least 1. Default is 1000.</value>
    /// <remarks>
    /// A round is one Newton step, or one pass over the rows for <see cref="LinearSvmMultiClass.CrammerSinger"/>. When the
    /// limit is reached, the model works but its <c>Converged</c> is false.
    /// <para><b>For Beginners:</b> Raise this limit if training stops while the fit is still improving.</para>
    /// </remarks>
    public int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets whether the model has an intercept.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Without one, the boundary passes through the origin. Turn it off only for centred data.
    /// </para>
    /// </remarks>
    public bool UseIntercept { get; set; } = true;

    /// <summary>
    /// Gets or sets the size of the constant feature behind the intercept.
    /// </summary>
    /// <value>Positive. Default is 1.</value>
    /// <remarks>
    /// The intercept is the weight of a feature that has this value in every row, so the penalty shrinks it as well. A
    /// larger value shrinks it less.
    /// <para><b>For Beginners:</b> Increase this when the boundary needs more freedom to move away
    /// from the origin. This setting has no effect when <see cref="UseIntercept"/> is false.</para>
    /// </remarks>
    public double InterceptScaling { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets how the classes are weighted.
    /// </summary>
    /// <value>Default is <see cref="Enums.ClassWeightMode.None"/>.</value>
    /// <remarks>
    /// The weight of its class multiplies the <see cref="C"/> of a row. <c>Balanced</c> gives a class the weight
    /// total / (classes * total of the class), where the totals are sums of the row weights. With three or more classes
    /// scikit-learn's LinearSVC applies a class weight only in the machine of that class. Here it counts in every machine, so
    /// class weights always equal the same weights given per row, as in SVC.
    /// <para><b>For Beginners:</b> Balanced gives rarer classes more influence. Choose Custom to set
    /// individual costs with <see cref="ClassWeights"/>.</para>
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
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate()
    {
        if (!(C > 0.0) || double.IsInfinity(C)) throw new InvalidOperationException($"C must be positive and finite, but is {C}.");
        if (!Enum.IsDefined(typeof(LinearSvmLoss), Loss)) throw new InvalidOperationException($"Unknown Loss {Loss}.");
        if (!(L1Ratio >= 0.0 && L1Ratio <= 1.0)) throw new InvalidOperationException($"L1Ratio must be between 0 and 1, but is {L1Ratio}.");
        if (!Enum.IsDefined(typeof(LinearSvmMultiClass), MultiClass)) throw new InvalidOperationException($"Unknown MultiClass {MultiClass}.");
        if (MultiClass == LinearSvmMultiClass.CrammerSinger && L1Ratio > 0.0)
            throw new InvalidOperationException("CrammerSinger works with a penalty on squares only. Leave L1Ratio at 0.");
        if (!(Tolerance > 0.0) || double.IsInfinity(Tolerance))
            throw new InvalidOperationException($"Tolerance must be positive and finite, but is {Tolerance}.");
        if (MaxIterations < 1) throw new InvalidOperationException($"MaxIterations must be at least 1, but is {MaxIterations}.");
        if (!(InterceptScaling > 0.0) || double.IsInfinity(InterceptScaling))
            throw new InvalidOperationException($"InterceptScaling must be positive and finite, but is {InterceptScaling}.");
        if (DecisionThreshold != 0.5)
        {
            throw new InvalidOperationException(
                "DecisionThreshold is a probability, and this model has none. Leave it at 0.5.");
        }

        if (!Enum.IsDefined(typeof(ClassWeightMode), ClassWeightMode))
            throw new InvalidOperationException($"Unknown ClassWeightMode {ClassWeightMode}.");
        TrainingWeights.ValidateOptions(this);
    }
}
