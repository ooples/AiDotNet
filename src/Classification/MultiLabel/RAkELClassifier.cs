using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.MultiLabel;

/// <summary>
/// Implements RAkEL (Random k-Labelsets) for multi-label classification.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> RAkEL solves multi-label classification by training multiple
/// Label Powerset classifiers on random subsets of k labels each. This captures label correlations
/// (like Label Powerset) while avoiding the exponential explosion of label combinations.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Draw m distinct k-labelsets uniformly without replacement from the C(L, k) possible ones
/// (RAkELo, Algorithm 1 of the paper); m is capped at C(L, k)</item>
/// <item>Train a Label Powerset classifier on each subset</item>
/// <item>Combine predictions by voting across all classifiers that predict each label</item>
/// </list>
/// </para>
///
/// <para><b>Key parameters:</b>
/// <list type="bullet">
/// <item><b>k:</b> Size of each labelset (default: 3). Larger k captures more correlations but has more classes.</item>
/// <item><b>numLabelsets:</b> Number of random labelsets to create (default: 2*numLabels, at most C(L, k))</item>
/// </list>
/// </para>
///
/// <para><b>Voting:</b> this implementation uses a <i>soft</i> vote. For each label, the score is the
/// average over the labelset models that contain the label of that model's marginal probability of the
/// label (the sum of its class probabilities over the label combinations that include the label).
/// The paper instead averages the 0/1 decisions of each model's single most probable labelset. Both
/// threshold the averaged vote at 0.5; the soft vote also yields calibrated-looking scores from
/// <c>PredictMultiLabelProbabilities</c> and agrees with the hard vote on the large majority of entries.</para>
///
/// <para><b>Reference:</b> Tsoumakas et al., "Random k-Labelsets for Multilabel Classification" (2011)</para>
/// </remarks>
/// <example>
/// <code>
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var labels = new Matrix&lt;double&gt;(new double[,] { { 1.0, 0.0 }, { 0.0, 1.0 }, { 1.0, 1.0 }, { 0.0, 0.0 } });
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for rakelclassifier classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Matrix&lt;double&gt;&gt;()
///     .ConfigureModel(new RAkELClassifier&lt;double&gt;(labelsetSize: 3));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Random k-Labelsets for Multilabel Classification", "https://doi.org/10.1109/TKDE.2010.164", Year = 2011, Authors = "Grigorios Tsoumakas, Ioannis Katakis, Ioannis Vlahavas")]
public partial class RAkELClassifier<T> : MultiLabelClassifierBase<T>
{
    /// <summary>
    /// Gets the size of each labelset (k parameter).
    /// </summary>
    public int LabelsetSize { get; private set; }

    /// <summary>
    /// Gets the number of labelsets that were asked for: 0 before training means two per label.
    /// </summary>
    public int NumLabelsets { get; private set; }

    /// <summary>
    /// The random labelsets (each is an array of label indices).
    /// </summary>
    private List<int[]> _labelsets;

    /// <summary>The k-labelsets drawn at training time, each sorted ascending.</summary>
    internal IReadOnlyList<int[]> Labelsets => _labelsets;

    /// <summary>
    /// Weight matrices for each labelset classifier.
    /// </summary>
    private List<Matrix<T>> _labelsetWeights;

    /// <summary>
    /// The unique label combination codes for each labelset classifier.
    /// </summary>
    private List<Dictionary<string, int>> _labelCombinationMaps;

    /// <summary>
    /// Inverse mapping from class index back to label combination.
    /// </summary>
    private List<Dictionary<int, int[]>> _inverseLabelMaps;

    /// <summary>
    /// With a base classifier of the caller's, one per labelset that has more than one label combination; else empty.
    /// </summary>
    private IClassifier<T>[] _labelsetClassifiers = Array.Empty<IClassifier<T>>();

    private readonly Func<IClassifier<T>> _classifierFactory;

    // The factory is required, so every call is unambiguous although both constructors have optional parameters.
#pragma warning disable RS0026, RS0027
    /// <summary>
    /// Creates a RAkEL classifier that uses logistic regression over the label combinations of every labelset.
    /// </summary>
    /// <param name="options">The size and number of the labelsets and the seed; null for the defaults.</param>
    /// <param name="regularization">Regularization method.</param>
    public RAkELClassifier(RAkELOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : this(OwnRegression, options, regularization)
    {
    }

    /// <summary>
    /// Creates a RAkEL classifier that trains the given kind of classifier on every labelset.
    /// </summary>
    /// <param name="classifierFactory">
    /// Creates a classifier for several classes: every label combination of a labelset is a class. Called once per labelset.
    /// </param>
    /// <param name="options">The size and number of the labelsets and the seed; null for the defaults.</param>
    /// <param name="regularization">Regularization method.</param>
    public RAkELClassifier(
        Func<IClassifier<T>> classifierFactory,
        RAkELOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new RAkELOptions<T>(), regularization)
    {
        Guard.NotNull(classifierFactory);
        _classifierFactory = classifierFactory;
        LabelsetOptions.Validate();
        LabelsetSize = LabelsetOptions.LabelsetSize;
        NumLabelsets = LabelsetOptions.NumModels ?? 0;
        _labelsets = new List<int[]>();
        _labelsetWeights = new List<Matrix<T>>();
        _labelCombinationMaps = new List<Dictionary<string, int>>();
        _inverseLabelMaps = new List<Dictionary<int, int[]>>();
    }
#pragma warning restore RS0026, RS0027

    private RAkELOptions<T> LabelsetOptions => (RAkELOptions<T>)Options;

    // Stands for the built-in regression, which is fitted for all combinations at once and is no IClassifier.
    private static IClassifier<T> OwnRegression()
        => throw new InvalidOperationException("The built-in regression is fitted without a classifier.");

    /// <summary>
    /// Core training implementation for RAkEL.
    /// </summary>
    protected override void TrainMultiLabelCore(Matrix<T> features, Matrix<T> labels)
    {
        LabelsetOptions.Validate();
        LabelsetSize = LabelsetOptions.LabelsetSize;
        NumLabelsets = LabelsetOptions.NumModels ?? Math.Max(2, 2 * NumLabels);
        int effectiveLabelsetSize = Math.Min(LabelsetSize, NumLabels);
        var random = (LabelsetOptions.RandomSeed ?? LabelsetOptions.Seed) is { } seed
            ? RandomHelper.CreateSeededRandom(seed)
            : RandomHelper.CreateSecureRandom();
        bool own = _classifierFactory.Equals((Func<IClassifier<T>>)OwnRegression);
        var classifiers = new List<IClassifier<T>>();

        // Generate random labelsets
        _labelsets.Clear();
        _labelsetWeights.Clear();
        _labelCombinationMaps.Clear();
        _inverseLabelMaps.Clear();

        _labelsets.AddRange(SampleDistinctLabelsets(random, NumLabels, effectiveLabelsetSize, NumLabelsets));

        // Train a Label Powerset classifier for each labelset
        int numSamples = features.Rows;
        var engine = Engine;
        double[] rows = DoubleArrays.From(features);
        var labelTensor = Tensor<T>.FromMatrix(labels);

        foreach (var labelset in _labelsets)
        {
            // Create label combinations for this labelset
            var combinationMap = new Dictionary<string, int>();
            var inverseCombinationMap = new Dictionary<int, int[]>();
            var trueClasses = new int[numSamples];

            // Extract labels for this labelset (label value > 0.5) and create unique combinations
            var bits = numSamples == 0 || labelset.Length == 0
                ? Array.Empty<int>()
                : ZeroOneToInt(engine.TensorGreaterThan(
                    engine.TensorIndexSelect(labelTensor, new Tensor<int>(labelset, new[] { labelset.Length }), 1),
                    NumOps.FromDouble(0.5))).ToArray();
            for (int i = 0; i < numSamples; i++)
            {
                var combination = new int[labelset.Length];
                Array.Copy(bits, i * labelset.Length, combination, 0, labelset.Length);

                string key = string.Join(",", combination);
                if (!combinationMap.ContainsKey(key))
                {
                    int classIdx = combinationMap.Count;
                    combinationMap[key] = classIdx;
                    inverseCombinationMap[classIdx] = combination;
                }

                trueClasses[i] = combinationMap[key];
            }

            _labelCombinationMaps.Add(combinationMap);
            _inverseLabelMaps.Add(inverseCombinationMap);

            int numClasses = combinationMap.Count;

            if (own)
            {
                _labelsetWeights.Add(FitCombinations(rows, numSamples, features.Columns, trueClasses, numClasses));
            }
            else if (numClasses > 1)
            {
                var classifier = _classifierFactory();
                classifier.Train(features, new Vector<T>(Array.ConvertAll(trueClasses, k => NumOps.FromDouble(k))));
                classifiers.Add(classifier);
            }
        }

        _labelsetClassifiers = classifiers.ToArray();
    }

    /// <summary>
    /// [x | 1]: the first NumFeatures columns of <paramref name="x"/> followed by a bias column.
    /// </summary>
    private Tensor<T> AugmentWithBias(Matrix<T> x)
    {
        var features = Tensor<T>.FromMatrix(x);
        if (x.Columns != NumFeatures)
        {
            features = features.Slice(1, 0, NumFeatures);
        }

        var ones = new Tensor<T>(new[] { x.Rows, 1 });
        Engine.TensorFill(ones, NumOps.One);
        return Engine.TensorConcatenate(new[] { features, ones }, 1);
    }

    private Tensor<T> CombinationProbabilities(IClassifier<T> classifier, Matrix<T> input, int combinations)
    {
        if (ClassifierProbabilities.Predict<T>(classifier, input) is not { } probabilities)
        {
            return Certain(classifier.Predict(input), combinations);
        }

        if (probabilities.Columns != combinations)
        {
            throw new InvalidOperationException(
                $"The base classifier gave probabilities for {probabilities.Columns} classes, but was trained on {combinations}.");
        }

        return Tensor<T>.FromMatrix(probabilities);
    }

    // Probability one for the predicted combination, for classifiers that only name it.
    private Tensor<T> Certain(Vector<T> predicted, int combinations)
    {
        int[] indices = Array.ConvertAll(DoubleArrays.From(predicted), k => (int)Math.Round(k));
        return Engine.TensorOneHot<T>(new Tensor<int>(indices, new[] { indices.Length }), combinations);
    }

    /// <summary>
    /// Fits logistic regression over the label combinations, with an L2 penalty of 1 (scikit-learn's default) and up to 1000 iterations.
    /// The result is [features + 1, combinations] with the intercepts in the last row.
    /// </summary>
    private static Matrix<T> FitCombinations(double[] rows, int count, int features, int[] combinationOfRow, int combinations)
    {
        var weights = new double[(features + 1) * combinations];
        if (count > 0 && combinations > 1)
        {
            var fit = LogisticFit.Fit(rows, count, features, combinationOfRow, combinations, weights: null,
                new LogisticFitSettings { MaxIterations = 1000 });
            int outputs = fit.Intercepts.Length;
            for (int o = 0; o < outputs; o++)
            {
                // With two combinations there is one output, for the second; the first keeps weights of zero.
                int column = combinations - outputs + o;
                for (int f = 0; f < features; f++) weights[f * combinations + column] = fit.Coefficients[o * features + f];
                weights[features * combinations + column] = fit.Intercepts[o];
            }
        }

        return DoubleArrays.ToMatrix<T>(weights, features + 1, combinations);
    }

    /// <summary>
    /// Draws <paramref name="count"/> distinct k-labelsets uniformly without replacement from the
    /// C(<paramref name="numLabels"/>, <paramref name="size"/>) possible ones (RAkELo: each chosen set is
    /// removed before the next draw). The count is capped at C(L, k). Each labelset is sorted ascending.
    /// </summary>
    private List<int[]> SampleDistinctLabelsets(Random random, int numLabels, int size, int count)
    {
        var result = new List<int[]>();
        if (numLabels <= 0 || size <= 0 || count <= 0) return result;

        // Saturate no lower than the request, so a request above the enumeration cutoff is not truncated to it.
        long total = BinomialSaturating(numLabels, size, Math.Max(EnumerationLimit + 1, (long)count));
        int target = (int)Math.Min(count, total);

        // Enumerate only when the request is at least half the population: a sparse request is cheaper to
        // rejection-sample (fewer than two draws per accepted set on average) than to materialize every subset.
        if (total <= EnumerationLimit && target >= total - target)
        {
            // Enumerate every k-subset, then a partial Fisher-Yates shuffle picks the first `target`.
            var all = new List<int[]>((int)total);
            var current = new int[size];
            for (int i = 0; i < size; i++) current[i] = i;
            while (true)
            {
                all.Add((int[])current.Clone());
                int pos = size - 1;
                while (pos >= 0 && current[pos] == numLabels - size + pos) pos--;
                if (pos < 0) break;
                current[pos]++;
                for (int i = pos + 1; i < size; i++) current[i] = current[i - 1] + 1;
            }

            for (int i = 0; i < target; i++)
            {
                int pick = i + random.Next(all.Count - i);
                (all[i], all[pick]) = (all[pick], all[i]);
                result.Add(all[i]);
            }

            return result;
        }

        // The request is sparse relative to C(L, k): rejection-sample a uniform k-subset until it is new.
        var seen = new HashSet<string>();
        while (result.Count < target)
        {
            var labelset = GenerateRandomLabelset(random, size);
            if (seen.Add(string.Join(",", labelset)))
            {
                result.Add(labelset);
            }
        }

        return result;
    }

    /// <summary>Above this many k-labelsets, <see cref="SampleDistinctLabelsets"/> rejection-samples instead of enumerating.</summary>
    private const long EnumerationLimit = 100_000;

    /// <summary>C(n, k), saturating at <paramref name="cap"/> to avoid overflow.</summary>
    private static long BinomialSaturating(int n, int k, long cap)
    {
        if (k < 0 || k > n) return 0;
        k = Math.Min(k, n - k);
        double value = 1;
        for (int i = 1; i <= k; i++)
        {
            value = value * (n - k + i) / i;
            if (value >= cap) return cap;
        }

        return (long)Math.Round(value);
    }

    /// <summary>
    /// Generates a uniformly random labelset of the specified size (sorted ascending).
    /// </summary>
    private int[] GenerateRandomLabelset(Random random, int size)
    {
        var available = Enumerable.Range(0, NumLabels).ToList();
        var labelset = new int[size];

        for (int i = 0; i < size; i++)
        {
            int idx = random.Next(available.Count);
            labelset[i] = available[idx];
            available.RemoveAt(idx);
        }

        return labelset.OrderBy(x => x).ToArray();
    }

    /// <summary>
    /// Predicts multi-label probabilities using RAkEL (soft) voting.
    /// </summary>
    public override Matrix<T> PredictMultiLabelProbabilities(Matrix<T> input)
    {
        int numSamples = input.Rows;
        var labelCounts = new int[NumLabels];
        if (numSamples == 0 || NumLabels == 0)
        {
            return new Matrix<T>(numSamples, NumLabels);
        }

        var engine = Engine;
        var augmented = AugmentWithBias(input);
        var labelVotes = new Tensor<T>(new[] { numSamples, NumLabels });

        // Accumulate votes from each labelset classifier
        int nextClassifier = 0;
        for (int ls = 0; ls < _labelsets.Count; ls++)
        {
            var labelset = _labelsets[ls];
            var inverseLabelMap = _inverseLabelMaps[ls];
            int numClasses = inverseLabelMap.Count;

            // Count how many times each label appears in labelsets
            foreach (int labelIdx in labelset)
                labelCounts[labelIdx]++;

            if (numClasses == 0 || labelset.Length == 0)
            {
                continue;
            }

            // Without weights a classifier of the caller's was trained, or none when every row had the same combination.
            var probs = ls < _labelsetWeights.Count
                ? engine.Softmax(engine.TensorMatMul(augmented, Tensor<T>.FromMatrix(_labelsetWeights[ls])), 1)
                : numClasses == 1
                    ? Certain(new Vector<T>(numSamples), 1)
                    : CombinationProbabilities(_labelsetClassifiers[nextClassifier++], input, numClasses);

            // Vote for each label: probability-weighted label values of every class combination
            var votes = engine.TensorMatMul(probs, CombinationMatrix(inverseLabelMap, numClasses, labelset.Length));
            labelVotes = engine.TensorScatterAdd(labelVotes,
                new Tensor<int>(labelset, new[] { labelset.Length }), votes, 1);
        }

        // Normalize votes to get probabilities (labels in no labelset stay 0), clamped to [0, 1]
        var counts = engine.TensorGather(engine.TensorArange<T>(0, _labelsets.Count + 1),
            new Tensor<int>(labelCounts, new[] { NumLabels }), 0);
        var denominators = engine.TensorClampMin(counts, NumOps.One).Reshape(1, NumLabels);
        var normalized = engine.TensorDivide(labelVotes, denominators);
        return engine.TensorClamp(normalized, NumOps.Zero, NumOps.One).ToMatrix();
    }

    /// <summary>
    /// The [classes, labelsetSize] 0/1 label values of every class combination.
    /// </summary>
    private Tensor<T> CombinationMatrix(Dictionary<int, int[]> inverseLabelMap, int numClasses, int labelsetSize)
    {
        var flags = new int[numClasses * labelsetSize];
        for (int c = 0; c < numClasses; c++)
        {
            Array.Copy(inverseLabelMap[c], 0, flags, c * labelsetSize, labelsetSize);
        }

        return Engine.TensorGather(Engine.TensorArange<T>(0, 2), new Tensor<int>(flags, new[] { flags.Length }), 0)
            .Reshape(numClasses, labelsetSize);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The per-labelset weight matrices travel only as the flat parameter vector, which carries their values but not
    /// their shapes. A freshly constructed classifier has no matrices, so loading threw "Expected 0 parameters". Their
    /// shapes are now saved as (rows, columns) pairs and the matrices rebuilt before the values are restored.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<int[]>(
            "RAkELClassifier.LabelsetWeightShapes",
            () => _labelsetWeights.SelectMany(w => new[] { w.Rows, w.Columns }).ToArray(),
            shapes =>
            {
                if (shapes is null) return;
                if (shapes.Length % 2 != 0)
                    throw new System.IO.InvalidDataException("RAkEL labelset weight shapes must come in (rows, columns) pairs.");
                _labelsetWeights = new List<Matrix<T>>(shapes.Length / 2);
                for (int i = 0; i < shapes.Length; i += 2)
                    _labelsetWeights.Add(new Matrix<T>(shapes[i], shapes[i + 1]));
            });
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(
            "labelset-weights",
            new AiDotNet.Models.Parameters.MatrixCollectionParameterSource<T>(
                () => _labelsetWeights));
        foreach (var classifier in _labelsetClassifiers) RegisterParameterComponent(classifier);
    }

    /// <inheritdoc />
}
