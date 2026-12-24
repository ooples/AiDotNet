using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Stochastic Gradient Descent classifier for large-scale learning.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// SGD is an optimization technique that updates weights using one sample at a time.
/// This makes it very efficient for large datasets that don't fit in memory.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Instead of computing gradients over the entire dataset, SGD:
/// 1. Picks one training sample
/// 2. Computes how wrong the prediction is
/// 3. Updates weights to reduce that error
/// 4. Repeats for all samples (one epoch)
/// 5. Repeats for multiple epochs
///
/// Benefits:
/// - Very fast for large datasets
/// - Can handle streaming data
/// - Often finds good solutions quickly
///
/// Trade-offs:
/// - Noisy updates (not always improving)
/// - Requires tuning learning rate
/// - May oscillate near optimal solution
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create SGD classifier for large-scale online learning
/// var options = new SGDClassifierOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by updating weights one sample at a time
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SGDClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using learned linear decision boundary
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // prediction[0] contains the predicted class
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Large Scale Machine Learning with Stochastic Gradient Descent", "https://doi.org/10.1007/978-3-7908-2604-3_16")]
public class SGDClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Creates a linear classifier that is trained by stochastic gradient descent.
    /// </summary>
    /// <param name="options">The settings, or null for the defaults.</param>
    public SGDClassifier(SGDClassifierOptions<T>? options = null)
        : base(options ?? new SGDClassifierOptions<T>())
    {
    }

    private new SGDClassifierOptions<T> Options => (SGDClassifierOptions<T>)base.Options;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        var settings = new SampleBySampleSettings
        {
            Loss = Options.Loss,
            Schedule = Options.LearningRateSchedule,
            Rate = Options.LearningRate ?? 0.01,
            PowerT = Options.PowerT ?? 0.5,
            AverageAfter = Options.AverageAfterSamples,
        };
        SetPenalty(settings, Options.Penalty, Options.Alpha, Options.L1Ratio);
        TrainRowByRow(x, y, sampleWeights, Options, settings);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Loss"] = Options.Loss.ToString();
        metadata.AdditionalInfo["LearningRateSchedule"] = Options.LearningRateSchedule.ToString();
        if (Options.LearningRateSchedule != SGDLearningRateSchedule.Optimal) metadata.AdditionalInfo["LearningRate"] = Options.LearningRate ?? 0.01;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Penalty"] = Options.Penalty.ToString();
        if (Options.Penalty != LinearPenalty.None) metadata.AdditionalInfo["Alpha"] = Options.Alpha ?? 1e-4;
        return metadata;
    }

    private protected override void AdaptOlderOptions()
    {
        // Those versions had one learning rate for the whole training.
        Options.LearningRateSchedule = SGDLearningRateSchedule.Constant;
        Options.PowerT = null;
        if (Options.Penalty == LinearPenalty.None) Options.Alpha = null;
        if (Options.Penalty != LinearPenalty.ElasticNet) Options.L1Ratio = null;
    }
}
