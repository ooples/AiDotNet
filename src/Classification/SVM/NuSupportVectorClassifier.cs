using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.SVM;



/// <summary>
/// Nu-Support Vector Classifier using the nu-SVM formulation.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Nu-SVC uses a different parameterization than standard SVC. Instead of the C parameter,
/// it uses nu which is an upper bound on the fraction of margin errors and a lower bound
/// on the fraction of support vectors.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Nu-SVC is an alternative way to control the SVM's complexity:
///
/// Standard SVC uses C:
/// - C controls the penalty for misclassification
/// - Hard to interpret: "what does C=1.0 mean?"
///
/// Nu-SVC uses nu:
/// - nu is between 0 and 1
/// - nu is approximately the fraction of support vectors
/// - nu is also an upper bound on training errors
/// - More intuitive: "I want about 30% support vectors" means nu=0.3
///
/// Use Nu-SVC when:
/// - You want more interpretable regularization
/// - You have a target for the error rate
/// - The C parameter in standard SVC is hard to tune
///
/// Note: Nu-SVC and standard SVC produce very similar results when
/// properly tuned, but nu can be easier to set intuitively.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Nu-SVC with intuitive regularization parameter
/// var options = new SVMOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train with nu parameter controlling support vector fraction
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NuSupportVectorClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("New Support Vector Algorithms", "https://doi.org/10.1162/089976600300015565", Year = 2000, Authors = "Bernhard Scholkopf, Alex J. Smola, Robert C. Williamson, Peter L. Bartlett")]
public partial class NuSupportVectorClassifier<T> : SVMBase<T>
{
    /// <summary>
    /// The nu parameter value.
    /// </summary>
    private double _nu;

    /// <summary>
    /// Initializes a new instance of the NuSupportVectorClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the Nu-SVC. C is not used: nu takes its place.</param>
    /// <param name="nu">
    /// Above 0 and at most 1: an upper bound on the share of training errors and a lower bound on that of support vectors.
    /// Default is 0.5.
    /// </param>
    public NuSupportVectorClassifier(SVMOptions<T>? options = null, double nu = 0.5)
        : base(options)
    {
        if (!(nu > 0.0 && nu <= 1.0)) throw new ArgumentException("Nu must be in (0, 1].", nameof(nu));
        _nu = nu;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A row counts with its weight, and one of weight zero is left out; only the ratios of the weights matter. Class
    /// weights multiply the row weights. (scikit-learn's NuSVC accepts class weights but they have no effect there.)
    /// </remarks>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
        => TrainKernelMachines(x, y, sampleWeights, nu: _nu);

    /// <inheritdoc/>
    /// <returns>
    /// One column for two classes, positive for the second. For more classes one column per class: with one machine per
    /// pair of classes the votes plus a share for the summed decisions, as scikit-learn's "ovr" shape, and with
    /// <see cref="SVMOptions{T}.OneVsRest"/> the decision of the class's own machine.
    /// </returns>
    public override Matrix<T> DecisionFunction(Matrix<T> input) => KernelDecisionFunction(input);

    /// <inheritdoc/>
    /// <remarks>
    /// With two classes the sign of the decision decides, or <see cref="ClassifierOptions{T}.DecisionThreshold"/> when it
    /// is not 0.5. With more the class with the most votes wins, and the first of them on a tie unless
    /// <see cref="SVMOptions{T}.BreakTies"/> is set.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input) => KernelPredict(input);

    /// <inheritdoc/>
    /// <remarks>
    /// Needs <see cref="SVMOptions{T}.Probability"/>. The probabilities come from cross-validated sigmoids (Platt scaling),
    /// so close to the boundary the likeliest class can differ from <see cref="Predict"/>, as in scikit-learn.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model was trained without probabilities.</exception>
    public override Matrix<T> PredictProbabilities(Matrix<T> input) => KernelProbabilities(input);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Nu"] = _nu;
        metadata.AdditionalInfo["Rho"] = _intercept is { Length: > 0 } bias ? -NumOps.ToDouble(bias[0]) : 0.0;
        return metadata;
    }
}
