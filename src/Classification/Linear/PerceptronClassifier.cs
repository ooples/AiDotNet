using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Classic Perceptron classifier - the original neural network building block.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Perceptron is a linear classifier that updates weights only on mistakes.
/// It's historically significant as the foundation of neural networks.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// The Perceptron is the simplest possible neural network:
///
/// How it works:
/// 1. Start with zero weights
/// 2. For each training sample:
///    - If correct: do nothing
///    - If wrong: adjust weights in the direction of the correct class
/// 3. Repeat until no mistakes (or max iterations)
///
/// Properties:
/// - Only works for linearly separable data
/// - Guaranteed to converge if data IS linearly separable
/// - Never converges if data is NOT linearly separable
/// - No notion of margin (unlike SVM)
///
/// Historical note: The Perceptron was invented in 1958 by Frank Rosenblatt
/// and was one of the first machine learning algorithms ever created!
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create the classic Perceptron classifier
/// var options = new PerceptronOptions&lt;double&gt;();
///
/// // Prepare linearly separable training data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by updating weights only on misclassified samples
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PerceptronClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using learned linear boundary
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain", "https://doi.org/10.1037/h0042519", Year = 1958, Authors = "Frank Rosenblatt")]
public class PerceptronClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Creates a perceptron.
    /// </summary>
    /// <param name="options">The settings, or null for the defaults, which are scikit-learn's.</param>
    public PerceptronClassifier(PerceptronOptions<T>? options = null)
        : base(options ?? new PerceptronOptions<T>())
    {
    }

    private new PerceptronOptions<T> Options => (PerceptronOptions<T>)base.Options;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        var settings = new SampleBySampleSettings { Loss = LinearLoss.Perceptron, Rate = Options.LearningRate };
        SetPenalty(settings, Options.Penalty, Options.Alpha, Options.L1Ratio);
        TrainRowByRow(x, y, sampleWeights, Options, settings);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["LearningRate"] = Options.LearningRate;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Penalty"] = Options.Penalty.ToString();
        if (Options.Penalty != LinearPenalty.None) metadata.AdditionalInfo["Alpha"] = Options.Alpha ?? 1e-4;
        return metadata;
    }

    private protected override void AdaptOlderOptions()
    {
        if (Options.Penalty == LinearPenalty.None) Options.Alpha = null;
        if (Options.Penalty != LinearPenalty.ElasticNet) Options.L1Ratio = null;
    }
}
