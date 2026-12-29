using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.SemiSupervised;

/// <summary>
/// Implements the Label Propagation algorithm for semi-supervised classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Label Propagation is a graph-based semi-supervised learning algorithm that propagates labels
/// from labeled samples to unlabeled samples through a similarity graph.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagine you have a few people in a social network whose political views
/// you know (labeled), and many others whose views you don't know (unlabeled). Label Propagation
/// assumes that connected people (friends) tend to have similar views.
///
/// The algorithm builds a graph where people are connected based on similarity, then lets the
/// known labels "spread" through the connections. After many rounds of spreading, even people
/// far from the labeled ones get assigned labels based on how the information flowed through
/// the network.
///
/// The key insight is that similar data points should have similar labels, and this similarity
/// can be captured through a graph structure.
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create label propagation for semi-supervised learning
///
/// // Prepare data: some labeled (-1 means unlabeled), some not
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, -1, -1, 1, -1, -1 });
///
/// // Propagate labels through similarity graph to unlabeled samples
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LabelPropagation&lt;double&gt;())
///     .Build(features, labels);
///
/// // Predict labels for all samples including previously unlabeled
/// var prediction = result.Predict(features);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning from Labeled and Unlabeled Data with Label Propagation", "https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=8a6a114d699824b678325766be195b0e7b564f87", Year = 2002, Authors = "Xiaojin Zhu, Zoubin Ghahramani")]
public partial class LabelPropagation<T> : SemiSupervisedClassifierBase<T>, IProbabilisticClassifier<T>
{

    /// <inheritdoc />
    /// <remarks>The propagated label distributions this transductive learner fits. PackParameters and UnpackParameters ARE the previous
    /// GetParameters and SetParameters, renamed rather than rewritten, so the layout is
    /// byte-for-byte unchanged. What changes is that the COUNT now folds this same
    /// component instead of ClassifierBase's NumFeatures * NumClasses formula, which
    /// described the classifier's shape rather than what it serializes.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }
    #region Fields

    /// <summary>
    /// The kernel function used to compute similarity between samples.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The kernel function measures how similar two data points are.
    /// A common choice is the RBF (Radial Basis Function) kernel, which gives high similarity
    /// to nearby points and low similarity to distant points.
    /// </para>
    /// </remarks>
    private IKernelFunction<T> _kernel;

    /// <summary>True when nobody chose a kernel, so an older file means the default of its release.</summary>
    private readonly bool _defaultKernel;

    /// <inheritdoc/>
    /// <remarks>The width of a Gaussian kernel is saved. Another kernel must be passed to the model that loads the file.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDouble("LabelPropagation.KernelWidth",
            () => _kernel is Kernels.GaussianKernel<T> gaussian ? gaussian.Sigma : 0.0,
            width => { if (width > 0.0) _kernel = new Kernels.GaussianKernel<T>(width); });

        // Files without a width come from releases whose default kernel had width 1.
        state.ResetWhenAbsent("LabelPropagation.KernelWidth", () => { if (_defaultKernel) _kernel = new Kernels.GaussianKernel<T>(1.0); });
    }

    /// <summary>
    /// Maximum number of iterations for label propagation.
    /// </summary>
    private int _maxIterations;

    /// <summary>
    /// Convergence tolerance for stopping the propagation early.
    /// </summary>
    private T _tolerance;

    /// <summary>
    /// The combined feature matrix (labeled + unlabeled) after training.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _allFeatures = new Matrix<T>(0, 0);

    /// <summary>
    /// The label distribution matrix where each row is a sample and each column is a class.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _labelDistributions = new Matrix<T>(0, 0);

    /// <summary>
    /// Number of labeled samples stored during training.
    /// </summary>
    private int _numLabeled;

    /// <summary>
    /// Random number generator for tie-breaking.
    /// </summary>
    private readonly Random _random;

    /// <summary>The seed this model was built with, kept so a clone can be built the same way.</summary>
    /// <remarks>
    /// The Random built from it cannot be read back, so without this the seed is gone the
    /// moment the constructor returns and the model cannot be rebuilt from its own state.
    /// </remarks>
    private readonly int? _seed;


    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the LabelPropagation class with default settings.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a Label Propagation classifier with sensible defaults.
    /// It will automatically measure similarity using a Gaussian/RBF kernel and run up to
    /// 1000 iterations to spread labels through the graph.
    /// </para>
    /// </remarks>
    public LabelPropagation()
    {
        _kernel = CreateDefaultKernel();
        _defaultKernel = true;
        _maxIterations = 1000;
        _tolerance = NumOps.FromDouble(1e-3);
        _random = RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Initializes a new instance of the LabelPropagation class with specified parameters.
    /// </summary>
    /// <param name="kernel">The kernel function for computing sample similarities. If null, uses RBF kernel.</param>
    /// <param name="maxIterations">Maximum number of propagation iterations. Default is 1000.</param>
    /// <param name="tolerance">Convergence tolerance. Default is 1e-3.</param>
    /// <param name="seed">Random seed for reproducibility. If null, uses cryptographically secure random.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This lets you customize how the algorithm works:
    /// - kernel: How to measure similarity between data points
    /// - maxIterations: How many times to spread labels before stopping
    /// - tolerance: How small the changes need to be to consider the algorithm "converged"
    /// - seed: A number for reproducible results (same seed = same results)
    /// </para>
    /// </remarks>
    public LabelPropagation(
        IKernelFunction<T>? kernel,
        int maxIterations,
        T tolerance,
        int? seed)
    {
        _kernel = kernel ?? CreateDefaultKernel();
        _defaultKernel = kernel is null;
        _maxIterations = maxIterations;

        // Accept provided tolerance as-is - zero is valid (means run until maxIterations)
        _tolerance = tolerance;

        _seed = seed;
        _random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    #endregion

    #region Semi-Supervised Training

    /// <summary>
    /// Core implementation of semi-supervised training using label propagation.
    /// </summary>
    /// <param name="labeledX">The feature matrix for labeled samples.</param>
    /// <param name="labeledY">The class labels for the labeled samples.</param>
    /// <param name="unlabeledX">The feature matrix for unlabeled samples.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method does the actual work of learning from both labeled
    /// and unlabeled data. It:
    /// 1. Combines all data into one big matrix
    /// 2. Builds a similarity graph connecting similar samples
    /// 3. Initializes labels (known for labeled samples, unknown for unlabeled)
    /// 4. Repeatedly spreads labels through the graph until they stabilize
    /// </para>
    /// </remarks>
    protected override void TrainSemiSupervisedCore(Matrix<T> labeledX, Vector<T> labeledY, Matrix<T> unlabeledX)
    {
        int numLabeled = labeledX.Rows;
        int totalSamples = labeledX.Rows + unlabeledX.Rows;

        // Combine labeled and unlabeled data into local state until propagation completes
        var allFeatures = CombineData(labeledX, unlabeledX);

        // Build affinity matrix
        var affinity = BuildAffinityMatrix(allFeatures);

        // Normalize the affinity matrix to create transition probabilities
        var transitionMatrix = NormalizeAffinity(affinity);

        // Initialize label distributions
        var initialDistributions = InitializeLabelDistributions(labeledY, totalSamples);

        // Store the initial labeled distributions (they won't change)
        var fixedLabels = numLabeled == 0
            ? new Matrix<T>(0, NumClasses)
            : Tensor<T>.FromMatrix(initialDistributions).Slice(0, 0, numLabeled).ToMatrix();

        // Propagate labels locally so cancellation leaves any prior fit intact
        var convergedDistributions = PropagateLabels(transitionMatrix, initialDistributions, fixedLabels, numLabeled);

        // Commit fitted state only after propagation succeeds
        _numLabeled = numLabeled;
        _allFeatures = allFeatures;
        _labelDistributions = convergedDistributions;

        // Extract pseudo-labels for unlabeled data
        ExtractPseudoLabels();
    }

    /// <summary>
    /// Core implementation of supervised training (using only labeled data).
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When you only have labeled data and no unlabeled data,
    /// Label Propagation essentially becomes a nearest-neighbor classifier. This method
    /// just stores the training data for later prediction.
    /// </para>
    /// </remarks>
    protected override void TrainSupervisedCore(Matrix<T> x, Vector<T> y)
    {
        _numLabeled = x.Rows;
        _allFeatures = x;
        _labelDistributions = InitializeLabelDistributions(y, x.Rows);
    }

    #endregion

    #region Graph Construction

    /// <summary>
    /// Combines labeled and unlabeled data into a single feature matrix.
    /// </summary>
    /// <param name="labeledX">The labeled feature matrix.</param>
    /// <param name="unlabeledX">The unlabeled feature matrix.</param>
    /// <returns>A combined matrix with labeled samples first, then unlabeled.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This puts all your data together into one big table.
    /// The labeled examples come first, followed by the unlabeled examples. This
    /// combined view is needed to build the similarity graph.
    /// </para>
    /// </remarks>
    private Matrix<T> CombineData(Matrix<T> labeledX, Matrix<T> unlabeledX)
    {
        if (unlabeledX.Rows == 0)
        {
            return labeledX.Clone();
        }

        if (labeledX.Rows == 0)
        {
            return unlabeledX.Clone();
        }

        return Engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(labeledX), Tensor<T>.FromMatrix(unlabeledX) }, 0).ToMatrix();
    }

    /// <summary>
    /// Builds the affinity (similarity) matrix using the kernel function.
    /// </summary>
    /// <param name="features">The combined feature matrix.</param>
    /// <returns>A symmetric matrix of pairwise similarities.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The affinity matrix is like a table showing how similar
    /// each pair of samples is. If sample A and sample B are very similar, their
    /// entry in this table will be high. If they're very different, it will be low.
    ///
    /// This matrix forms the foundation of the graph - high similarities become
    /// strong connections, allowing labels to flow more easily between similar samples.
    /// </para>
    /// </remarks>
    private Matrix<T> BuildAffinityMatrix(Matrix<T> features)
    {
        // Every pair, each point with itself included: Zhu and Ghahramani (2002) weight all pairs w_ij, and the
        // transition T_ij = w_ij / sum_k w_ik keeps the self-loop (as scikit-learn's LabelPropagation does).
        return KernelSimilarities(_kernel, features, features, false).ToMatrix();
    }

    /// <summary>
    /// Normalizes the affinity matrix to create transition probabilities.
    /// </summary>
    /// <param name="affinity">The affinity matrix.</param>
    /// <returns>A row-normalized transition matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Raw similarity values need to be normalized so they work
    /// like probabilities. This method divides each similarity by the sum of all
    /// similarities for that sample. After normalization, each row sums to 1, and
    /// the values represent how likely a label is to spread from one sample to another.
    /// </para>
    /// </remarks>
    private Matrix<T> NormalizeAffinity(Matrix<T> affinity)
    {
        // Row-stochastic transitions; uniform fallback when all affinities of a row are zero
        return NormalizeRowSums(Tensor<T>.FromMatrix(affinity), true).ToMatrix();
    }

    #endregion

    #region Label Propagation

    /// <summary>
    /// Initializes the label distribution matrix.
    /// </summary>
    /// <param name="labeledY">The known labels for labeled samples.</param>
    /// <param name="totalSamples">Total number of samples (labeled + unlabeled).</param>
    /// <returns>A matrix where each row is a sample and each column is a class probability.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates the starting point for label propagation.
    /// For labeled samples, we set the probability of their known class to 1 and all
    /// other classes to 0. For unlabeled samples, we start with uniform probability
    /// across all classes (complete uncertainty).
    /// </para>
    /// </remarks>
    private Matrix<T> InitializeLabelDistributions(Vector<T> labeledY, int totalSamples)
    {
        // Labeled samples are one-hot; unlabeled samples start with no class mass
        return InitialLabelDistributions(labeledY, totalSamples);
    }

    /// <summary>
    /// Propagates labels through the graph iteratively.
    /// </summary>
    /// <param name="transitionMatrix">The normalized transition probability matrix.</param>
    /// <param name="fixedLabels">The label distributions for labeled samples (these remain fixed).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the heart of the algorithm. In each iteration:
    /// 1. Each sample's label distribution is updated based on its neighbors' distributions
    /// 2. The labeled samples' distributions are reset to their original values
    /// 3. We check if the changes are small enough to stop early
    ///
    /// Over time, labels "spread" from labeled samples to nearby unlabeled samples,
    /// like ink spreading through water.
    /// </para>
    /// </remarks>
    private Matrix<T> PropagateLabels(Matrix<T> transitionMatrix, Matrix<T> initialDistributions, Matrix<T> fixedLabels, int numLabeled)
    {
        var engine = Engine;
        int n = initialDistributions.Rows;
        var transition = Tensor<T>.FromMatrix(transitionMatrix);
        var fixedPart = Tensor<T>.FromMatrix(fixedLabels);
        var current = Tensor<T>.FromMatrix(initialDistributions);

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            BuildCancellation.ThrowIfRequested();
            var previous = current;

            // Propagate: new_dist = transition_matrix @ old_dist
            // Each row renormalized to a distribution (rows with no mass yet stay empty), as scikit-learn does
            var propagated = NormalizeRowSums(engine.TensorMatMul(transition, previous), false);

            // Clamp the labeled samples back to their original distributions
            if (numLabeled >= n)
            {
                // Every sample is labeled: nothing can change
                current = fixedPart;
                break;
            }

            var unlabeledPart = propagated.Slice(0, numLabeled, n);
            var updated = numLabeled == 0
                ? propagated
                : engine.TensorConcatenate(new[] { fixedPart, unlabeledPart }, 0);
            current = updated;

            // Stop when the total change of every distribution entry falls below the tolerance
            if (NumOps.Compare(TotalAbsoluteChange(updated, previous), _tolerance) < 0)
            {
                break;
            }
        }

        return current.ToMatrix();
    }

    /// <summary>
    /// Extracts pseudo-labels from the converged label distributions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After propagation finishes, each unlabeled sample has a probability
    /// distribution over all classes. This method picks the most likely class as the pseudo-label
    /// and records the confidence (how sure the algorithm is about that choice).
    /// </para>
    /// </remarks>
    private void ExtractPseudoLabels()
    {
        SetPseudoLabelsFromDistributions(_labelDistributions, _numLabeled, "ClassLabels must be set before extracting pseudo-labels.");
    }

    #endregion

    #region Prediction

    /// <summary>
    /// Predicts class labels for new samples.
    /// </summary>
    /// <param name="input">The feature matrix of samples to classify.</param>
    /// <returns>A vector of predicted class labels.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For new samples not seen during training, we compute their
    /// similarity to all training samples, then use those similarities as weights to
    /// combine the training samples' label distributions. The class with the highest
    /// weighted probability becomes the prediction.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_allFeatures.Rows == 0 || _labelDistributions.Rows == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Weighted label distribution from normalized similarities, then the best class per row
        var distributions = PropagatedDistributions(_kernel, input, _allFeatures, _labelDistributions);
        return ClassIndicesToLabels(ArgMaxRows(distributions));
    }

    /// <summary>
    /// Predicts class probabilities for each sample.
    /// </summary>
    /// <param name="input">The feature matrix of samples.</param>
    /// <returns>A matrix where each row is a sample and each column is a class probability.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Instead of just predicting the most likely class, this method
    /// returns the probability of each class for each sample. This is useful when you need
    /// to know how confident the model is or want to set custom decision thresholds.
    /// </para>
    /// </remarks>
    public Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_allFeatures.Rows == 0 || _labelDistributions.Rows == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        return PropagatedDistributions(_kernel, input, _allFeatures, _labelDistributions);
    }

    /// <summary>
    /// Predicts the log of each class probability, log(max(p, 1e-15)) of <see cref="PredictProbabilities"/>.
    /// </summary>
    /// <param name="input">The feature matrix.</param>
    /// <returns>A matrix of log-probabilities, one row per sample and one column per class.</returns>
    public Matrix<T> PredictLogProbabilities(Matrix<T> input) => LogOfProbabilities(PredictProbabilities(input));

    #endregion

    #region Helper Methods

    /// <summary>
    /// Creates the default kernel (RBF/Gaussian).
    /// </summary>
    /// <returns>An RBF kernel with default parameters.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The RBF (Radial Basis Function) kernel is the most common choice
    /// for Label Propagation. It gives high similarity to points that are close together
    /// and low similarity to points that are far apart. The "gamma" parameter controls
    /// how quickly similarity drops off with distance.
    /// </para>
    /// </remarks>
    private IKernelFunction<T> CreateDefaultKernel()
    {
        // scikit-learn's default RBF kernel, exp(-gamma d^2) with gamma = 20: the kernel here is exp(-d^2 / (2 sigma^2)),
        // so sigma = 1 / sqrt(2 gamma).
        return new Kernels.GaussianKernel<T>(1.0 / Math.Sqrt(2.0 * 20.0));
    }

    #endregion

    #region Serialization

    #endregion

    #region ICloneable Implementation

    #endregion

    #region Abstract Method Implementations

    /// <summary>
    /// Gets all learnable parameters of the model as a single vector.
    /// </summary>
    /// <returns>An empty vector as Label Propagation is non-parametric.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Unlike neural networks that have weights to learn, Label Propagation
    /// is a non-parametric method. It stores all training data and computes similarities at
    /// prediction time, so there are no "learned" parameters in the traditional sense.
    /// </para>
    /// </remarks>
    private Vector<T> PackParameters()
    {
        // Label Propagation is non-parametric - it stores training data, not learned weights
        return new Vector<T>(0);
    }

    /// <summary>
    /// Creates a new instance of the model with the specified parameters.
    /// </summary>
    /// <param name="parameters">The parameters to use (ignored for non-parametric models).</param>
    /// <returns>A new instance of the classifier.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Since Label Propagation doesn't have learnable parameters,
    /// this just creates a new instance with the same configuration.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        return new LabelPropagation<T>(_kernel, _maxIterations, _tolerance, _random.Next());
    }

    /// <summary>
    /// Sets the parameters of this model.
    /// </summary>
    /// <param name="parameters">The parameters to set (ignored for non-parametric models).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Since Label Propagation doesn't have learnable parameters,
    /// this method does nothing.
    /// </para>
    /// </remarks>
    private void UnpackParameters(Vector<T> parameters)
    {
        // Non-parametric model - no parameters to set
    }

    #endregion
}
