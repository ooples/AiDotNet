using System.Text;
using AiDotNet.Attributes;
using AiDotNet.DriftDetection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Online;

/// <summary>
/// Implements Adaptive Random Forest (ARF) for online classification with drift detection.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Adaptive Random Forest is an ensemble of Hoeffding trees designed
/// to handle concept drift in data streams. Each tree has an associated drift detector, and when
/// drift is detected, the affected tree is replaced with a new one trained on recent data.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Maintain an ensemble of Hoeffding trees</item>
/// <item>Each tree has a "warning" detector and a "drift" detector</item>
/// <item>When warning is triggered, start training a background tree</item>
/// <item>When drift is confirmed, replace the old tree with the background tree</item>
/// <item>Use majority voting for predictions</item>
/// </list>
/// </para>
///
/// <para><b>Key innovations:</b>
/// <list type="bullet">
/// <item>Per-tree drift detection for local adaptation</item>
/// <item>Resampling with Poisson(λ=6) for diversity</item>
/// <item>Background tree preparation for smooth transitions</item>
/// <item>Weighted voting based on tree accuracy</item>
/// </list>
/// </para>
///
/// <para><b>Advantages:</b>
/// <list type="bullet">
/// <item>Handles both sudden and gradual drift</item>
/// <item>Maintains diversity through random subspaces</item>
/// <item>Provides robust predictions through ensemble voting</item>
/// <item>Adapts locally without resetting entire ensemble</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Gomes et al., "Adaptive Random Forests for Evolving Data Stream Classification" (2017)</para>
/// </remarks>
/// <example>
/// <code>
/// // Create adaptive random forest for streaming data with concept drift
/// var options = new AdaptiveRandomForestOptions&lt;double&gt;();
///
/// // Prepare initial training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train with per-tree drift detection for local adaptation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AdaptiveRandomForestClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict with weighted voting across adapted trees
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Adaptive Random Forests for Evolving Data Stream Classification", "https://doi.org/10.1007/s10994-017-5642-8", Year = 2017, Authors = "Heitor Murilo Gomes, Albert Bifet, Jesse Read, Jean Paul Barddal, Fabricio Enembreck, Bernhard Pfharinger, Geoff Holmes, Talel Abdessalem")]
public partial class AdaptiveRandomForestClassifier<T> : ClassifierBase<T>, IOnlineClassifier<T>
{

    // Returned a single value described in its own comment as "minimal parameters" for a
    // structural ensemble. The empty vector the base produces says the same thing without
    // inventing a number.
    private readonly AdaptiveRandomForestOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>The ensemble's random numbers; null until the first draw.</summary>
    private Random? _random;

    /// <summary>
    /// The stream starts with the ensemble and runs on through later batches. A loaded model starts it again from its
    /// recorded seed.
    /// </summary>
    private Random Draws
    {
        get
        {
            if (_random is null)
            {
                _random = AiDotNet.Helpers.FitSeed.Start(UsedSeed ?? _options.Seed, out int usedSeed);
                UsedSeed = usedSeed;
            }

            return _random;
        }
    }

    private readonly List<T> _knownClasses;
    private readonly List<TreeMember> _ensemble;

    /// <summary>
    /// Gets the total number of samples the model has seen.
    /// </summary>
    public long SamplesSeen { get; private set; }

    /// <summary>
    /// Gets whether the model has seen at least one sample.
    /// </summary>
    public bool IsWarm => SamplesSeen > 0;

    /// <summary>
    /// Represents a member tree in the ensemble with its drift detector and statistics.
    /// </summary>
    private class TreeMember
    {
        /// <summary>
        /// The Hoeffding tree classifier.
        /// </summary>
        public HoeffdingTreeClassifier<T>? Tree { get; set; }

        /// <summary>
        /// Drift detector for this tree's errors.
        /// </summary>
        public DDMDriftDetector<T>? DriftDetector { get; set; }

        /// <summary>
        /// Warning detector (triggers background tree training).
        /// </summary>
        public DDMDriftDetector<T>? WarningDetector { get; set; }

        /// <summary>
        /// Background tree being trained when warning is active.
        /// </summary>
        public HoeffdingTreeClassifier<T>? BackgroundTree { get; set; }

        /// <summary>
        /// Features selected for this tree (random subspace).
        /// </summary>
        public int[]? SelectedFeatures { get; set; }

        /// <summary>
        /// Running accuracy estimate for weighted voting.
        /// </summary>
        public double AccuracyEstimate { get; set; } = 1.0;

        /// <summary>
        /// Number of correct predictions.
        /// </summary>
        public long CorrectCount { get; set; }

        /// <summary>
        /// Number of total predictions evaluated.
        /// </summary>
        public long TotalCount { get; set; }

        /// <summary>
        /// Whether this tree is currently in warning state.
        /// </summary>
        public bool InWarning { get; set; }
    }

    /// <summary>
    /// Creates a new Adaptive Random Forest classifier.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public AdaptiveRandomForestClassifier(AdaptiveRandomForestOptions<T>? options = null)
        : base(options)
    {
        _options = options ?? new AdaptiveRandomForestOptions<T>();
        _knownClasses = new List<T>();
        _ensemble = new List<TreeMember>();
    }

    /// <inheritdoc />

    /// <summary>
    /// Updates the model with a single training sample.
    /// </summary>
    public void PartialFit(Vector<T> features, T label)
    {
        // Initialize ensemble on first sample
        if (NumFeatures == 0)
        {
            NumFeatures = features.Length;
            InitializeEnsemble();
        }
        else if (features.Length != NumFeatures)
        {
            throw new ArgumentException(
                $"Expected feature length {NumFeatures} but got {features.Length}.",
                nameof(features));
        }

        // Register new class if needed
        int classIdx = GetOrCreateClassIndex(label);

        SamplesSeen++;

        // Update each tree in the ensemble
        foreach (var member in _ensemble)
        {
            // Validate member state - these must be initialized during ensemble creation
            if (member.Tree is null || member.SelectedFeatures is null ||
                member.DriftDetector is null || member.WarningDetector is null)
            {
                throw new InvalidOperationException("Ensemble member is not properly initialized.");
            }

            // Evaluate prequentially (predict BEFORE training to avoid bias).
            // Skip if the tree hasn't been trained yet — can't evaluate a tree with no classes.
            bool driftTriggered = false;
            if (member.Tree.IsWarm)
            {
                bool isCorrect = PredictsLabel(member.Tree, features, member.SelectedFeatures, label);

                // Update accuracy estimate with exponential moving average (alpha = 0.01)
                // This decays old observations so recent performance dominates after drift
                const double ewmaAlpha = 0.01;
                member.TotalCount++;
                if (isCorrect) member.CorrectCount++;
                double observation = isCorrect ? 1.0 : 0.0;
                member.AccuracyEstimate = member.TotalCount == 1
                    ? observation
                    : (1 - ewmaAlpha) * member.AccuracyEstimate + ewmaAlpha * observation;

                // Update drift detectors with error (1 = error, 0 = correct)
                T error = isCorrect ? NumOps.Zero : NumOps.One;

                bool warningTriggered = member.WarningDetector.AddObservation(error);
                driftTriggered = member.DriftDetector.AddObservation(error);

                // Handle warning state
                if (member.WarningDetector.IsInWarning && !member.InWarning)
                {
                    member.InWarning = true;
                    member.BackgroundTree = CreateTree();
                }
                else if (!member.WarningDetector.IsInWarning && member.InWarning && !driftTriggered)
                {
                    // Warning cleared, discard background tree
                    member.InWarning = false;
                    member.BackgroundTree = null;
                }

                // Handle drift detection
                if (driftTriggered)
                {
                    if (member.BackgroundTree is not null)
                    {
                        // Replace with background tree
                        member.Tree = member.BackgroundTree;
                    }
                    else
                    {
                        // Create new tree
                        member.Tree = CreateTree();
                    }

                    // Reset state
                    member.BackgroundTree = null;
                    member.InWarning = false;
                    member.DriftDetector.Reset();
                    member.WarningDetector.Reset();
                    member.CorrectCount = 0;
                    member.TotalCount = 0;
                    member.AccuracyEstimate = 1.0;
                }
            }

            // Poisson sampling for diversity (train AFTER evaluation)
            int sampleWeight = PoissonSample(_options.LambdaPoisson);
            if (sampleWeight > 0)
            {
                var selectedFeatures = ExtractSelectedFeatures(features, member.SelectedFeatures);
                for (int w = 0; w < sampleWeight; w++)
                    member.Tree.PartialFit(selectedFeatures, label);
                if (member.InWarning && member.BackgroundTree is not null)
                {
                    for (int w = 0; w < sampleWeight; w++)
                        member.BackgroundTree.PartialFit(selectedFeatures, label);
                }
            }
        }
    }

    /// <summary>
    /// Updates the model with a batch of training samples.
    /// </summary>
    public void PartialFit(Matrix<T> features, Vector<T> labels)
    {
        if (features.Rows != labels.Length)
            throw new ArgumentException(
                $"Feature rows ({features.Rows}) must match label count ({labels.Length}).",
                nameof(labels));

        var labelValues = labels.ToArray();
        for (int i = 0; i < features.Rows; i++)
        {
            PartialFit(features.GetRow(i), labelValues[i]);
        }
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        // The batch is validated before a fresh model registers its classes, so a rejected batch leaves no labels.
        if (x.Rows != y.Length)
            throw new ArgumentException($"Feature rows ({x.Rows}) must match label count ({y.Length}).", nameof(y));

        // A fresh model registers the batch's classes in sorted order first, so ClassLabels (and the probability
        // columns) are sorted as scikit-learn's classes_, not in the order the rows happen to show them.
        if (_knownClasses.Count == 0)
        {
            foreach (var label in ExtractClassLabels(y).ToArray())
            {
                GetOrCreateClassIndex(label);
            }
        }

        PartialFit(x, y);

        // After batch training, grow every member's tree from the batch. In streaming mode trees split as
        // GracePeriod is reached; a batch with fewer samples than that leaves each tree a single leaf. Each tree
        // is grown on its own feature subset, which is what keeps the members different here: the Poisson
        // resampling of the streaming pass decides what a tree has seen, not how a batch is replayed to it.
        if (x.Rows == 0)
        {
            return;
        }

        double[] values = Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        int columns = x.Columns;
        foreach (var member in _ensemble)
        {
            var selected = member.SelectedFeatures;
            if (member.Tree is null || selected is null || selected.Length == 0)
            {
                continue;
            }

            var subset = new double[x.Rows * selected.Length];
            for (int row = 0; row < x.Rows; row++)
            {
                for (int k = 0; k < selected.Length; k++)
                {
                    subset[row * selected.Length + k] = values[row * columns + selected[k]];
                }
            }

            member.Tree.GrowBatch(
                new Vector<double>(subset).AsTensor().Cast<T>().Reshape(x.Rows, selected.Length).ToMatrix(), y);
        }
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (NumFeatures > 0 && input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Expected feature length {NumFeatures} but got {input.Columns}.",
                nameof(input));
        }

        var predictions = new T[input.Rows];

        for (int i = 0; i < input.Rows; i++)
        {
            predictions[i] = PredictSingle(input.GetRow(i));
        }

        return Vector<T>.Wrap(predictions);
    }

    private T PredictSingle(Vector<T> features)
    {
        if (!IsWarm || _ensemble.Count == 0 || _knownClasses.Count == 0)
        {
            if (_knownClasses.Count == 0)
                throw new InvalidOperationException("No known classes available. The classifier must be trained first.");
            return _knownClasses[0];
        }

        // Weighted voting
        var voteWeights = new Dictionary<int, double>();

        foreach (var member in _ensemble)
        {
            var memberFeatures = member.SelectedFeatures ?? throw new InvalidOperationException("SelectedFeatures has not been initialized.");
            var memberTree = member.Tree ?? throw new InvalidOperationException("Tree has not been initialized.");

            // Skip cold trees (not yet trained) — they can't predict meaningfully
            if (!memberTree.IsWarm)
                continue;

            int classIdx = PredictClassIndex(memberTree, features, memberFeatures);
            if (classIdx >= 0)
            {
                double weight = member.AccuracyEstimate;
                if (!voteWeights.ContainsKey(classIdx))
                {
                    voteWeights[classIdx] = 0;
                }
                voteWeights[classIdx] += weight;
            }
        }

        if (voteWeights.Count == 0)
        {
            return _knownClasses[0];
        }

        // Find majority vote
        int winningClass = 0;
        double maxWeight = double.MinValue;
        foreach (var kv in voteWeights)
        {
            if (kv.Value > maxWeight)
            {
                maxWeight = kv.Value;
                winningClass = kv.Key;
            }
        }

        return _knownClasses[winningClass];
    }

    private void InitializeEnsemble()
    {
        int numFeaturesToSelect = Math.Max(1, (int)Math.Sqrt(NumFeatures));
        if (_options.NumFeaturesPerTree > 0)
        {
            numFeaturesToSelect = Math.Min(_options.NumFeaturesPerTree, NumFeatures);
        }

        for (int t = 0; t < _options.NumTrees; t++)
        {
            // Select random subset of features
            var allFeatures = Enumerable.Range(0, NumFeatures).ToArray();
            Shuffle(allFeatures);
            var selectedFeatures = allFeatures.Take(numFeaturesToSelect).ToArray();

            var member = new TreeMember
            {
                Tree = CreateTree(),
                // Drift detector uses the configured thresholds
                DriftDetector = new DDMDriftDetector<T>(_options.WarningThreshold, _options.DriftThreshold),
                // Warning detector uses more sensitive thresholds (70% of drift thresholds)
                // so it fires earlier, giving the background tree time to train before drift triggers replacement
                WarningDetector = new DDMDriftDetector<T>(
                    _options.WarningThreshold * 0.7,
                    _options.DriftThreshold * 0.7),
                SelectedFeatures = selectedFeatures
            };

            _ensemble.Add(member);
        }
    }

    private HoeffdingTreeClassifier<T> CreateTree()
    {
        var treeOptions = new HoeffdingTreeOptions<T>
        {
            GracePeriod = _options.GracePeriod,
            Delta = _options.HoeffdingDelta,
            TieThreshold = _options.TieThreshold,
            MaxDepth = _options.MaxTreeDepth,
            NumBins = _options.NumBins,
            Seed = Draws.Next()
        };

        return new HoeffdingTreeClassifier<T>(treeOptions);
    }

    private Vector<T> ExtractSelectedFeatures(Vector<T> allFeatures, int[] selectedIndices)
    {
        return SelectElements(allFeatures, selectedIndices);
    }

    private static Matrix<T> ConvertToMatrix(Vector<T> vector)
    {
        return vector.AsTensor().Reshape(1, vector.Length).ToMatrix();
    }

    /// <summary>
    /// The tree's prediction for one sample restricted to <paramref name="selectedFeatures"/>.
    /// </summary>
    private T PredictOne(HoeffdingTreeClassifier<T> tree, Vector<T> features, int[] selectedFeatures)
    {
        var prediction = tree.Predict(ConvertToMatrix(ExtractSelectedFeatures(features, selectedFeatures)));
        return prediction.ToArray()[0];
    }

    /// <summary>
    /// Whether the tree predicts <paramref name="label"/> for the sample.
    /// </summary>
    private bool PredictsLabel(HoeffdingTreeClassifier<T> tree, Vector<T> features, int[] selectedFeatures, T label)
    {
        return NumOps.Compare(PredictOne(tree, features, selectedFeatures), label) == 0;
    }

    /// <summary>
    /// The known-class index of the tree's prediction for the sample (-1 when unknown).
    /// </summary>
    private int PredictClassIndex(HoeffdingTreeClassifier<T> tree, Vector<T> features, int[] selectedFeatures)
    {
        return GetClassIndex(PredictOne(tree, features, selectedFeatures));
    }

    private int PoissonSample(double lambda)
    {
        // Knuth algorithm for Poisson sampling
        double L = Math.Exp(-lambda);
        int k = 0;
        double p = 1.0;

        do
        {
            k++;
            p *= Draws.NextDouble();
        } while (p > L);

        return k - 1;
    }

    private void Shuffle(int[] array)
    {
        for (int i = array.Length - 1; i > 0; i--)
        {
            int j = Draws.Next(i + 1);
            (array[i], array[j]) = (array[j], array[i]);
        }
    }

    private int GetOrCreateClassIndex(T label)
    {
        int existing = GetClassIndex(label);
        if (existing >= 0)
        {
            return existing;
        }

        _knownClasses.Add(label);
        NumClasses = _knownClasses.Count;
        ClassLabels = Vector<T>.Wrap(_knownClasses.ToArray());
        return _knownClasses.Count - 1;
    }

    private int GetClassIndex(T label)
    {
        if (_knownClasses.Count == 0)
        {
            return -1;
        }

        // Known classes are stored in first-seen order; equality test against all of them at once
        var known = Vector<T>.Wrap(_knownClasses.ToArray());
        var matches = Engine.TensorEquals(known.AsTensor(), label);
        if (NumOps.Compare(Engine.TensorSum(matches), NumOps.Zero) == 0)
        {
            return -1;
        }

        return Engine.TensorArgMax(matches.Reshape(1, known.Length), 1).ToArray()[0];
    }

    /// <summary>
    /// Gets the number of trees in the ensemble.
    /// </summary>
    public int TreeCount => _ensemble.Count;

    /// <summary>
    /// Gets the number of trees currently in warning state.
    /// </summary>
    public int TreesInWarning => _ensemble.Count(m => m.InWarning);

    /// <summary>
    /// Gets the average accuracy across all trees.
    /// </summary>
    public double AverageTreeAccuracy => _ensemble.Count > 0
        ? _ensemble.Average(m => m.AccuracyEstimate)
        : 0;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        // Return a cold instance to avoid inconsistent state.
        // Structural parameters only - ensemble cannot be set from flat parameters.
        return new AdaptiveRandomForestClassifier<T>(_options);
    }
}
