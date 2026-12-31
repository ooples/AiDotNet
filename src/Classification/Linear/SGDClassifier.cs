using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.OnlineLearning;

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
/// var options = new LinearClassifierOptions&lt;double&gt;();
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
    /// Initializes a new instance of the SGDClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public SGDClassifier(LinearClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        // scikit-learn's SGDClassifier: learning_rate="optimal", penalty="l2", tol=1e-3.
        Options.UseDefaults(0.01, LinearPenalty.L2, 1e-3, LearningRateSchedule.Optimal);
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the SGD classifier on the provided data.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        ClearClassMachines();

        // More than two classes: one machine per class against the rest. Two: the last class against the first.
        if (NumClasses > 2)
        {
            FitOneVsRest(y, signed => FitBinary(x, signed.ToArray()));
            return;
        }

        FitBinary(x, SignedBinaryTargets(y).ToArray());
    }

    // Fits one machine on +1/-1 targets, leaving it in Weights and Intercept.
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place SGD loop for generic T; double dispatches to SIMD FitBinaryDouble.")]
    private void FitBinary(Matrix<T> x, T[] yBinary)
    {
        InitializeWeights();

        if (Weights is null)
        {
            throw new InvalidOperationException("Failed to initialize weights.");
        }

        BeginPenalizedFit();
        bool optimal = Options.LearningRateSchedule == LearningRateSchedule.Optimal;
        if (optimal && !(Options.Alpha > 0.0))
        {
            throw new InvalidOperationException(
                "SGDClassifier's Optimal learning rate schedule needs an Alpha above 0. Set Alpha, or set " +
                "LearningRateSchedule to Constant and choose a LearningRate.");
        }

        // scikit-learn (_sgd_fast.pyx): the first rate is typw / max(1, dloss(1, -typw)) with typw = alpha^(-1/4). The
        // derivative is negative there for every loss, so the first rate is typw.
        double firstSample = optimal ? 1.0 / (Math.Pow(Options.Alpha, -0.25) * Options.Alpha) : 0.0;
        long samples = 0;
        int rows = x.Rows;
        int xCols = x.Columns;
        int features = NumFeatures;
        var indices = new int[rows];

        if (x is Matrix<double> xd && Weights is Vector<double> wd && yBinary is double[] yd)
        {
            FitBinaryDouble(xd, wd, yd, indices, optimal, firstSample, ref samples, xCols, features);
            return;
        }

        T alpha = NumOps.FromDouble(Options.Alpha);
        T prevLoss = NumOps.MaxValue;
        T tolerance = NumOps.FromDouble(Options.Tolerance);
        ReadOnlySpan<T> xSpan = x.AsSpan();
        Span<T> wSpan = Weights.AsWritableSpan();

        // Training loop
        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            ShuffleIndicesInPlace(indices);
            T epochLoss = NumOps.Zero;
            double objective = 0.0;

            for (int idx = 0; idx < rows; idx++)
            {
                int i = indices[idx];
                ReadOnlySpan<T> row = xSpan.Slice(i * xCols, features);

                // Penalty and data step per sample, in scikit-learn's order: the objective is
                // alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2) + mean loss.
                T learningRate = NextRate(optimal, firstSample, samples++);
                if (!KeepsEarlierStopping) objective += PenaltyTermSpan(wSpan);
                T pred = NumOps.Add(Intercept, DotSpan(wSpan, row));
                ComputeLossAndGradient(pred, yBinary[i], out T loss, out T gradient);
                objective += NumOps.ToDouble(loss);

                ApplyL2PenaltyInPlace(wSpan, learningRate, alpha);
                T scale = NumOps.Multiply(learningRate, gradient);
                AddScaledInPlace(wSpan, row, NumOps.Negate(scale));
                if (Options.FitIntercept)
                {
                    Intercept = NumOps.Subtract(Intercept, scale);
                }

                ApplyL1PenaltyInPlace(wSpan, learningRate, alpha);
                if (KeepsEarlierStopping)
                {
                    epochLoss = NumOps.Add(epochLoss, loss);
                }
            }

            if (KeepsEarlierStopping
                ? HasConvergedSum(epochLoss, rows, tolerance, ref prevLoss)
                : StopsAfter(objective, rows))
            {
                break;
            }
        }
    }

    private void FitBinaryDouble(
        Matrix<double> xd, Vector<double> wd, double[] yd, int[] indices,
        bool optimal, double firstSample, ref long samples, int xCols, int features)
    {
        int rows = xd.Rows;
        double alpha = Options.Alpha;
        double l1Share = Options.Penalty switch
        {
            LinearPenalty.L1 => 1.0,
            LinearPenalty.ElasticNet => Options.L1Ratio,
            _ => 0.0
        };
        bool hasL2 = (Options.Penalty == LinearPenalty.L2 || Options.Penalty == LinearPenalty.ElasticNet) && alpha > 0.0 && l1Share < 1.0;
        bool hasL1 = l1Share > 0.0 && alpha > 0.0;
        double l2Alpha = alpha * (1.0 - l1Share);
        double l1Alpha = alpha * l1Share;
        bool fitIntercept = Options.FitIntercept;
        bool keepsEarlier = KeepsEarlierStopping;
        bool computePenalty = !keepsEarlier && Options.Penalty != LinearPenalty.None && alpha != 0.0;
        LinearLoss lossType = Options.Loss;
        LearningRateSchedule schedule = Options.LearningRateSchedule;
        double baseLr = Options.LearningRate;
        double intercept = NumOps.ToDouble(Intercept);
        double prevLoss = double.MaxValue;
        double tolerance = Options.Tolerance;

        double totalL1 = 0.0;
        double[]? receivedL1 = hasL1 ? new double[features] : null;

        ReadOnlySpan<double> xSpan = xd.AsSpan();
        Span<double> wSpan = wd.AsWritableSpan();

        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            ShuffleIndicesInPlace(indices);
            double epochLoss = 0.0;
            double objective = 0.0;

            for (int idx = 0; idx < rows; idx++)
            {
                int i = indices[idx];
                ReadOnlySpan<double> row = xSpan.Slice(i * xCols, features);
                double lr = optimal
                    ? 1.0 / (alpha * (firstSample + samples))
                    : OnlineLearningModelBase<T>.ScheduledRate(schedule, baseLr, samples);
                samples++;

                if (computePenalty)
                {
                    double l2Sum = l1Share < 1.0 ? DotDouble(wSpan, wSpan) : 0.0;
                    double l1Sum = 0.0;
                    if (l1Share > 0.0)
                    {
                        for (int j = 0; j < features; j++) l1Sum += Math.Abs(wSpan[j]);
                    }
                    objective += alpha * ((1.0 - l1Share) * 0.5 * l2Sum + l1Share * l1Sum);
                }

                double pred = intercept + DotDouble(wSpan, row);
                double target = yd[i];
                double margin = target * pred;
                double loss, gradient;

                switch (lossType)
                {
                    case LinearLoss.Hinge:
                        double hm = 1.0 - margin;
                        if (hm > 0.0) { loss = hm; gradient = -target; }
                        else { loss = 0.0; gradient = 0.0; }
                        break;
                    case LinearLoss.SquaredHinge:
                        double shm = 1.0 - margin;
                        if (shm > 0.0) { loss = shm * shm; gradient = -2.0 * shm * target; }
                        else { loss = 0.0; gradient = 0.0; }
                        break;
                    case LinearLoss.Log:
                        double expNeg = Math.Exp(-margin);
                        loss = double.IsInfinity(expNeg) ? -margin : Math.Log(1.0 + expNeg);
                        double sig = 1.0 / (1.0 + expNeg);
                        gradient = (sig - 1.0) * target;
                        break;
                    case LinearLoss.Perceptron:
                        if (margin <= 0.0) { loss = -margin; gradient = -target; }
                        else { loss = 0.0; gradient = 0.0; }
                        break;
                    case LinearLoss.ModifiedHuber:
                        if (margin >= -1.0)
                        {
                            double cm = 1.0 - margin;
                            if (cm > 0.0) { loss = cm * cm; gradient = -2.0 * cm * target; }
                            else { loss = 0.0; gradient = 0.0; }
                        }
                        else
                        {
                            loss = -4.0 * margin;
                            gradient = -4.0 * target;
                        }
                        break;
                    default:
                        loss = 0.0;
                        gradient = 0.0;
                        break;
                }

                objective += loss;

                if (hasL2)
                {
                    double shrink = 1.0 - lr * l2Alpha;
                    if (shrink < 0.0) shrink = 0.0;
                    ScaleDouble(wSpan, shrink);
                }

                if (gradient != 0.0)
                {
                    double scale = lr * gradient;
                    AddScaledDouble(wSpan, row, -scale);
                    if (fitIntercept) intercept -= scale;
                }

                if (hasL1 && receivedL1 is not null)
                {
                    totalL1 += lr * l1Alpha;
                    for (int j = 0; j < features; j++)
                    {
                        double w = wSpan[j];
                        if (w > 0.0)
                        {
                            double updated = w - (receivedL1[j] + totalL1);
                            if (updated < 0.0) updated = 0.0;
                            receivedL1[j] += updated - w;
                            wSpan[j] = updated;
                        }
                        else if (w < 0.0)
                        {
                            double updated = w + (totalL1 - receivedL1[j]);
                            if (updated > 0.0) updated = 0.0;
                            receivedL1[j] += updated - w;
                            wSpan[j] = updated;
                        }
                    }
                }

                if (keepsEarlier) epochLoss += loss;
            }

            if (keepsEarlier)
            {
                double avgLoss = epochLoss / rows;
                if (Math.Abs(prevLoss - avgLoss) < tolerance) break;
                prevLoss = avgLoss;
            }
            else if (StopsAfter(objective, rows))
            {
                break;
            }
        }

        Intercept = NumOps.FromDouble(intercept);
    }

    private bool HasConvergedSum(T epochLoss, int rows, T tolerance, ref T prevLoss)
    {
        T avgLoss = rows == 0 ? NumOps.Zero : NumOps.Divide(epochLoss, NumOps.FromDouble(rows));
        T improvement = NumOps.Abs(NumOps.Subtract(prevLoss, avgLoss));
        if (NumOps.Compare(improvement, tolerance) < 0)
        {
            return true;
        }

        prevLoss = avgLoss;
        return false;
    }

    /// <summary>
    /// Computes loss and gradient for the specified loss function.
    /// </summary>
    private void ComputeLossAndGradient(T prediction, T target, out T loss, out T gradient)
    {
        T margin = NumOps.Multiply(target, prediction);

        switch (Options.Loss)
        {
            case LinearLoss.Hinge:
                // Hinge loss: max(0, 1 - margin)
                T hingeMargin = NumOps.Subtract(NumOps.One, margin);
                if (NumOps.Compare(hingeMargin, NumOps.Zero) > 0)
                {
                    loss = hingeMargin;
                    gradient = NumOps.Negate(target);
                }
                else
                {
                    loss = NumOps.Zero;
                    gradient = NumOps.Zero;
                }
                break;

            case LinearLoss.SquaredHinge:
                // Squared hinge loss: max(0, 1 - margin)^2
                T sqHingeMargin = NumOps.Subtract(NumOps.One, margin);
                if (NumOps.Compare(sqHingeMargin, NumOps.Zero) > 0)
                {
                    loss = NumOps.Multiply(sqHingeMargin, sqHingeMargin);
                    gradient = NumOps.Multiply(NumOps.FromDouble(-2.0), NumOps.Multiply(sqHingeMargin, target));
                }
                else
                {
                    loss = NumOps.Zero;
                    gradient = NumOps.Zero;
                }
                break;

            case LinearLoss.Log:
                // Log loss (logistic regression)
                T expNegMargin = NumOps.Exp(NumOps.Negate(margin));
                loss = NumOps.IsInfinity(expNegMargin)
                    ? NumOps.Negate(margin)
                    : NumOps.Log(NumOps.Add(NumOps.One, expNegMargin));
                T sigmoid = NumOps.Divide(NumOps.One, NumOps.Add(NumOps.One, expNegMargin));
                gradient = NumOps.Multiply(NumOps.Subtract(sigmoid, NumOps.One), target);
                break;

            case LinearLoss.Perceptron:
                // Perceptron loss: max(0, -margin)
                if (NumOps.Compare(margin, NumOps.Zero) <= 0)
                {
                    loss = NumOps.Negate(margin);
                    gradient = NumOps.Negate(target);
                }
                else
                {
                    loss = NumOps.Zero;
                    gradient = NumOps.Zero;
                }
                break;

            case LinearLoss.ModifiedHuber:
                // Modified Huber loss
                if (NumOps.Compare(margin, NumOps.Negate(NumOps.One)) >= 0)
                {
                    T clippedMargin = NumOps.Subtract(NumOps.One, margin);
                    if (NumOps.Compare(clippedMargin, NumOps.Zero) > 0)
                    {
                        loss = NumOps.Multiply(clippedMargin, clippedMargin);
                        gradient = NumOps.Multiply(NumOps.FromDouble(-2.0), NumOps.Multiply(clippedMargin, target));
                    }
                    else
                    {
                        loss = NumOps.Zero;
                        gradient = NumOps.Zero;
                    }
                }
                else
                {
                    // Linear part for margin < -1
                    loss = NumOps.Multiply(NumOps.FromDouble(-4.0), margin);
                    gradient = NumOps.Multiply(NumOps.FromDouble(-4.0), target);
                }
                break;

            default:
                loss = NumOps.Zero;
                gradient = NumOps.Zero;
                break;
        }
    }

    private T NextRate(bool optimal, double firstSample, long samples)
        => NumOps.FromDouble(optimal
            ? 1.0 / (Options.Alpha * (firstSample + samples))
            : OnlineLearningModelBase<T>.ScheduledRate(Options.LearningRateSchedule, Options.LearningRate, samples));

    /// <summary>
    /// One SGD step on a single sample, in scikit-learn's order: the loss gradient at the current weights, the L2
    /// shrink, the data step w -= lr * gradient * x, then the cumulative L1 penalty. Returns the sample's loss.
    /// </summary>
    private T SgdStep(Vector<T> sample, T target, T learningRate, T alpha, ref double objective)
    {
        // Compute loss and gradient based on loss type
        ComputeLossAndGradient(DecisionFunction(sample), target, out T loss, out T gradient);

        objective += NumOps.ToDouble(loss);

        ApplyL2PenaltyPart(learningRate, alpha);
        T scale = NumOps.Multiply(learningRate, gradient);
        AddScaledSample(sample, NumOps.Negate(scale));
        if (Options.FitIntercept)
        {
            Intercept = NumOps.Subtract(Intercept, scale);
        }

        ApplyL1PenaltyPart(learningRate, alpha);
        return loss;
    }

    /// <summary>
    /// Convergence check on the mean epoch loss: true when |previous - mean| &lt; tolerance, otherwise the
    /// mean becomes the new previous loss.
    /// </summary>
    private bool HasConverged(T[] sampleLosses, int rows, T tolerance, ref T prevLoss)
    {
        T epochLoss = sampleLosses.Length == 0 ? NumOps.Zero : Engine.Sum(Vector<T>.Wrap(sampleLosses));
        T avgLoss = NumOps.Divide(epochLoss, NumOps.FromDouble(rows));
        T improvement = NumOps.Abs(NumOps.Subtract(prevLoss, avgLoss));
        if (NumOps.Compare(improvement, tolerance) < 0)
        {
            return true;
        }

        prevLoss = avgLoss;
        return false;
    }
}
