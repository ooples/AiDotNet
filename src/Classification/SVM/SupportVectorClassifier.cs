using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.SVM;

/// <summary>
/// Support Vector Classifier using kernel methods for non-linear classification.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This implementation uses a simplified Sequential Minimal Optimization (SMO) algorithm
/// to find the optimal separating hyperplane in the kernel-induced feature space.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// The Support Vector Classifier (SVC) finds the best boundary between classes by:
///
/// 1. Looking at all training points
/// 2. Finding the points closest to the decision boundary (support vectors)
/// 3. Drawing a boundary that maximizes the margin to these support vectors
/// 4. Using a kernel trick to handle non-linear boundaries
///
/// Common use cases:
/// - Text classification (spam detection, sentiment analysis)
/// - Image classification
/// - Bioinformatics (protein classification)
/// - Any problem with clear separation between classes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for supportvectorclassifier classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SupportVectorClassifier&lt;double&gt;(
///         new SVMOptions&lt;double&gt;()));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Training Algorithm for Optimal Margin Classifiers", "https://doi.org/10.1145/130385.130401", Year = 1992, Authors = "Bernhard E. Boser, Isabelle M. Guyon, Vladimir N. Vapnik")]
public partial class SupportVectorClassifier<T> : SVMBase<T>
{
    /// <summary>
    /// Initializes a new instance of the SupportVectorClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the SVC.</param>
    public SupportVectorClassifier(SVMOptions<T>? options = null)
        : base(options)
    {
    }

    /// <inheritdoc/>
    /// <remarks>The weight of a row multiplies C; a row of weight zero is left out.</remarks>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
        => TrainKernelMachines(x, y, sampleWeights, nu: null);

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
}
