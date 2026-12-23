using AiDotNet.Attributes;
using AiDotNet.Models.Options;

using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Provides a base implementation for Naive Bayes classifiers.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Naive Bayes classifiers are probabilistic classifiers based on Bayes' theorem with
/// strong (naive) independence assumptions between the features. Despite these assumptions,
/// Naive Bayes classifiers often perform very well in practice.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Naive Bayes uses probability to make predictions. It learns from training data:
/// 1. How common each class is (prior probability)
/// 2. How likely each feature value is given each class (likelihood)
///
/// Then for a new sample, it calculates: P(class|features) ∝ P(class) × P(features|class)
/// and picks the class with the highest probability.
/// </para>
/// </remarks>
public abstract partial class NaiveBayesBase<T> : ProbabilisticClassifierBase<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The log priors, which is what this surface has always exposed. PackParameters and UnpackParameters ARE the previous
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
    /// <summary>
    /// Naive Bayes models compute parameters from class statistics during training.
    /// They do not support flat parameter initialization via SetParameters.
    /// The AiModelBuilder will use the direct training path instead of the optimizer.
    /// </summary>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Gets the Naive Bayes specific options.
    /// </summary>
    protected new NaiveBayesOptions<T> Options => (NaiveBayesOptions<T>)base.Options;

    /// <summary>
    /// Stores the log prior probabilities for each class.
    /// </summary>
    [Buffer]
    protected Vector<T>? LogPriors { get; set; }

    /// <summary>
    /// Stores the count of samples per class during training.
    /// </summary>
    [Buffer]
    protected int[]? ClassCounts { get; set; }

    // What the training in progress works on; empty at any other time.
    [Scratch]
    private double[] _rowWeights = Array.Empty<double>();

    [Scratch]
    private double[] _classWeights = Array.Empty<double>();

    [Scratch]
    private int[] _rowClasses = Array.Empty<int>();

    /// <summary>The weight of every training row, during training.</summary>
    private protected double[] RowWeights => _rowWeights;

    /// <summary>The summed weight of every class, during training.</summary>
    private protected double[] ClassWeights => _classWeights;

    /// <summary>The class index of every training row, during training.</summary>
    private protected int[] RowClasses => _rowClasses;

    /// <summary>Whether <see cref="ComputeClassParameters"/> uses <see cref="RowWeights"/>.</summary>
    private protected virtual bool LearnsFromRowWeights => false;

    /// <summary>
    /// Initializes a new instance of the NaiveBayesBase class.
    /// </summary>
    /// <param name="options">Configuration options for the Naive Bayes classifier.</param>
    protected NaiveBayesBase(NaiveBayesOptions<T>? options = null)
        : base(options ?? new NaiveBayesOptions<T>(), null, new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Options that are arrays are not saved with the other options.
        state.DeclareExact("NaiveBayesBase.ClassPriors", () => Options.ClassPriors, value => Options.ClassPriors = value);
        state.DeclareExact("NaiveBayesBase.FeatureAlphas", () => Options.FeatureAlphas, value => Options.FeatureAlphas = value);
        state.Declare("NaiveBayesBase.MinCategories", () => Options.MinCategories, value => Options.MinCategories = value);
    }

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => LearnsFromRowWeights;

    /// <summary>
    /// Trains the Naive Bayes classifier on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target class labels vector.</param>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <summary>
    /// Trains the classifier with optional sample weights. A row of weight 2 counts as two rows.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target class labels vector.</param>
    /// <param name="sampleWeights">One weight per row, or null when every row weighs 1.</param>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        if (sampleWeights is not null && !SupportsSampleWeights) throw TrainingWeights.NotSupported(this);
        ValidationHelper<T>.ValidateInputData(x, y);
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Training data must have at least one row and one feature.", nameof(x));
        // The models of this library check the values while they read them.
        if (!LearnsFromRowWeights) SVM.SvmTrainingRows.RequireFinite(x, nameof(x));
        _ = SVM.SvmTrainingRows.Finite(y.AsTensor().Reshape(y.Length, 1).ToMatrix(), nameof(y));
        Options.Validate();
        if (Options.FeatureAlphas is { } alphas && alphas.Length != x.Columns)
        {
            throw new InvalidOperationException($"FeatureAlphas has {alphas.Length} entries for {x.Columns} features.");
        }

        var labels = ExtractClassLabels(y);
        if (Options.ClassPriors is { } priors && priors.Length != labels.Length)
        {
            throw new InvalidOperationException($"ClassPriors has {priors.Length} entries for {labels.Length} classes.");
        }

        var before = (NumFeatures, ClassLabels, NumClasses, TaskType, ClassCounts, LogPriors);
        NumFeatures = x.Columns;
        ClassLabels = labels;
        NumClasses = labels.Length;
        TaskType = InferTaskType(y);
        try
        {
            _rowClasses = GetClassIndexTensor(y).ToArray();
            _rowWeights = sampleWeights is null ? Enumerable.Repeat(1.0, x.Rows).ToArray() : DoubleArrays.From(sampleWeights);
            _classWeights = new double[NumClasses];
            var counts = new int[NumClasses];
            for (int i = 0; i < x.Rows; i++)
            {
                counts[_rowClasses[i]]++;
                _classWeights[_rowClasses[i]] += _rowWeights[i];
            }

            ClassCounts = counts;
            ComputeLogPriors(y.Length);
            ComputeClassParameters(x, y);
        }
        catch
        {
            // Refused data leaves an earlier fit as it was.
            (NumFeatures, ClassLabels, NumClasses, TaskType, ClassCounts, LogPriors) = before;
            throw;
        }
        finally
        {
            _rowWeights = _classWeights = Array.Empty<double>();
            _rowClasses = Array.Empty<int>();
        }
    }

    /// <summary>
    /// Computes the log prior probabilities for each class.
    /// </summary>
    /// <param name="totalSamples">The number of training rows.</param>
    /// <remarks>
    /// The priors are those of the options, or the share of each class in the weights of the training rows, or equal when
    /// the options turn that off.
    /// </remarks>
    protected virtual void ComputeLogPriors(int totalSamples)
    {
        double total = _classWeights.Sum();
        LogPriors = DoubleArrays.ToVector<T>(
            Options.ClassPriors is { } priors ? Array.ConvertAll(priors, Math.Log)
            : Options.FitPriors ? Array.ConvertAll(_classWeights, weight => Math.Log(weight / total))
            : Enumerable.Repeat(-Math.Log(NumClasses), NumClasses).ToArray());
    }

    /// <summary>
    /// Computes class-specific parameters during training.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target class labels vector.</param>
    /// <remarks>
    /// Derived classes must implement this to compute their specific parameters
    /// (e.g., mean/variance for Gaussian, feature counts for Multinomial).
    /// </remarks>
    protected abstract void ComputeClassParameters(Matrix<T> x, Vector<T> y);

    /// <summary>
    /// Predicts the logarithm of every class probability.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>One row per input row and one column per class, in the order of <c>ClassLabels</c>.</returns>
    /// <remarks>
    /// Without smoothing a row can be impossible in every class. It then gets the class priors.
    /// </remarks>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
        => DoubleArrays.ToMatrix<T>(LogProbabilities(input), input.Rows, NumClasses);

    /// <summary>
    /// Predicts class probabilities for each sample in the input.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>One row per input row and one column per class, in the order of <c>ClassLabels</c>.</returns>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
        => DoubleArrays.ToMatrix<T>(Array.ConvertAll(LogProbabilities(input), Math.Exp), input.Rows, NumClasses);

    private double[] LogProbabilities(Matrix<T> input)
    {
        if (LogPriors is null || NumFeatures == 0) throw new InvalidOperationException("Model must be trained before prediction.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException($"The input has {input.Columns} columns but the model was trained on {NumFeatures}.", nameof(input));
        }

        double[] priors = DoubleArrays.From(LogPriors);
        double[] scores = LogLikelihoodsInBlocks(input);
        for (int row = 0; row < scores.Length; row += NumClasses)
        {
            double largest = double.NegativeInfinity;
            for (int c = 0; c < NumClasses; c++) largest = Math.Max(largest, scores[row + c] += priors[c]);
            if (double.IsNegativeInfinity(largest))
            {
                priors.CopyTo(scores, row);
                largest = priors.Max();
            }

            double sum = 0.0;
            for (int c = 0; c < NumClasses; c++) sum += Math.Exp(scores[row + c] - largest);
            double norm = largest + Math.Log(sum);
            for (int c = 0; c < NumClasses; c++) scores[row + c] -= norm;
        }

        return scores;
    }

    // Blocks of rows that fit in the processor's cache, in parallel: copying the whole input first takes longer than scoring it.
    private double[] LogLikelihoodsInBlocks(Matrix<T> input)
    {
        int size = Math.Max(1, (1 << 16) / NumFeatures), blocks = (input.Rows + size - 1) / size;
        if (blocks <= 1) return ComputeLogLikelihoods(SVM.SvmTrainingRows.Finite(input, nameof(input)), input.Rows);
        var scores = new double[input.Rows * NumClasses];
        InParallel(blocks, block =>
        {
            int start = block * size, rows = Math.Min(size, input.Rows - start);
            double[] values = SVM.SvmTrainingRows.Finite(input, nameof(input), start, rows);
            ComputeLogLikelihoods(values, rows).CopyTo(scores, start * NumClasses);
        });

        return scores;
    }

    /// <summary>
    /// Computes log P(features | class) for every row and class, <c>[rows, classes]</c> row-major.
    /// </summary>
    /// <param name="values">The rows, row-major.</param>
    /// <param name="rows">Their number.</param>
    private protected virtual double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        var result = new T[rows * NumClasses];
        for (int i = 0; i < rows; i++)
        {
            var own = new double[NumFeatures];
            Array.Copy(values, i * NumFeatures, own, 0, NumFeatures);
            var sample = DoubleArrays.ToVector<T>(own);
            for (int c = 0; c < NumClasses; c++) result[i * NumClasses + c] = ComputeLogLikelihood(sample, c);
        }

        return DoubleArrays.From(new Vector<T>(result));
    }

    /// <summary>Evaluates a score for every row and class.</summary>
    private protected double[] PerRowAndClass(int rows, Func<int, int, double> score)
    {
        var result = new double[rows * NumClasses];
        for (int row = 0; row < rows; row++)
        {
            for (int c = 0; c < NumClasses; c++) result[row * NumClasses + c] = score(row, c);
        }

        return result;
    }

    /// <summary>The sum of value times weight over the features, for every row and class. A value of zero adds nothing.</summary>
    private protected double[] Products(double[] values, int rows, double[] weights)
    {
        bool finite = !weights.Any(double.IsInfinity);
        return PerRowAndClass(rows, (row, c) =>
        {
            int a = row * NumFeatures, b = c * NumFeatures, end = a + NumFeatures, width = System.Numerics.Vector<double>.Count;
            double sum = 0.0;
            if (finite)
            {
                var sums = System.Numerics.Vector<double>.Zero;
                for (; a <= end - width; a += width, b += width)
                {
                    sums += new System.Numerics.Vector<double>(values, a) * new System.Numerics.Vector<double>(weights, b);
                }

                sum = System.Numerics.Vector.Dot(sums, System.Numerics.Vector<double>.One);
            }

            for (; a < end; a++, b++)
            {
                if (values[a] != 0.0) sum += values[a] * weights[b];
            }

            return sum;
        });
    }

    /// <summary>
    /// The weighted sum of every feature in every class, <c>[classes, features]</c> row-major. The rows are read in small
    /// pieces, because a copy of the whole input takes longer than adding it up.
    /// </summary>
    /// <param name="x">The training rows.</param>
    /// <param name="prepare">Checks or changes a piece, given its values and its first row.</param>
    private protected double[] FeatureSums(Matrix<T> x, Action<double[], int> prepare)
    {
        int length = NumClasses * NumFeatures;

        // Every block has its own sums, added in order, so the result does not depend on the number of processors.
        int size = Math.Max(1, Math.Max(1 << 17, 4 * length) / NumFeatures), blocks = (x.Rows + size - 1) / size;
        int piece = Math.Max(1, (1 << 13) / NumFeatures);
        var parts = new double[blocks][];
        InParallel(blocks, block =>
        {
            var part = new double[length];
            int last = Math.Min(x.Rows, (block + 1) * size);
            for (int first = block * size; first < last; first += piece)
            {
                double[] values = SVM.SvmTrainingRows.Finite(x, nameof(x), first, Math.Min(piece, last - first));
                prepare(values, first);
                AddRows(values, first, part);
            }

            parts[block] = part;
        });
        double[] sums = parts[0];
        for (int block = 1; block < blocks; block++)
        {
            for (int k = 0; k < length; k++) sums[k] += parts[block][k];
        }

        return sums;
    }

    private void AddRows(double[] values, int firstRow, double[] sums)
    {
        int width = System.Numerics.Vector<double>.Count;
        for (int a = 0, row = firstRow; a < values.Length; row++)
        {
            int b = _rowClasses[row] * NumFeatures, end = a + NumFeatures;
            double weight = _rowWeights[row];
            var weights = new System.Numerics.Vector<double>(weight);
            for (; a <= end - width; a += width, b += width)
            {
                (new System.Numerics.Vector<double>(sums, b) + weights * new System.Numerics.Vector<double>(values, a)).CopyTo(sums, b);
            }

            for (; a < end; a++, b++) sums[b] += weight * values[a];
        }
    }

    // Runs the blocks in parallel; an exception comes out as it was thrown.
    private static void InParallel(int blocks, Action<int> action)
    {
        try
        {
            Parallel.For(0, blocks, action);
        }
        catch (AggregateException error)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error.InnerExceptions[0]).Throw();
        }
    }

    /// <summary>log(part / whole), and minus infinity when there is no part.</summary>
    private protected static double LogRatio(double part, double whole) => part > 0.0 ? Math.Log(part / whole) : double.NegativeInfinity;

    /// <summary>Returns the values when none is negative.</summary>
    /// <param name="values">Some rows, row-major.</param>
    /// <param name="name">The name of the argument they come from.</param>
    /// <param name="firstRow">The number of the first of them, for the message.</param>
    private protected double[] NonNegative(double[] values, string name, int firstRow = 0)
    {
        int at = 0, width = System.Numerics.Vector<double>.Count;
        while (at <= values.Length - width
            && System.Numerics.Vector.GreaterThanOrEqualAll(new System.Numerics.Vector<double>(values, at), System.Numerics.Vector<double>.Zero))
        {
            at += width;
        }

        while (at < values.Length && values[at] >= 0.0) at++;
        if (at == values.Length) return values;
        throw new ArgumentException(
            $"{TrainingWeights.NameOf(this)} needs values of zero or more, but row {firstRow + at / NumFeatures}, feature {at % NumFeatures} is {values[at]}.",
            name);
    }

    /// <summary>
    /// Returns the values for a prediction on counts: checked, or shifted as older versions did for a model they trained on
    /// negative values.
    /// </summary>
    private protected double[] Shifted(double[] values, Vector<T>? savedShift)
    {
        double[] shift = savedShift is null ? Array.Empty<double>() : DoubleArrays.From(savedShift);
        if (shift.All(v => v == 0.0)) return NonNegative(values, "input");
        var result = new double[values.Length];
        for (int k = 0; k < values.Length; k++) result[k] = Math.Max(0.0, values[k] + shift[k % NumFeatures]);
        return result;
    }

    /// <summary>Refuses an option that is set but means nothing to this model.</summary>
    private protected void RefuseUnused(string option, bool isSet)
    {
        if (isSet) throw new InvalidOperationException($"{TrainingWeights.NameOf(this)} has no use for {option}; leave it null.");
    }

    private protected T SingleSampleLogLikelihood(Vector<T> sample, int classIndex)
        => NumOps.FromDouble(ComputeLogLikelihoods(DoubleArrays.From(sample), 1)[classIndex]);

    /// <summary>
    /// Computes the log-likelihood of a sample given a class.
    /// </summary>
    /// <param name="sample">The feature vector for a single sample.</param>
    /// <param name="classIndex">The class index.</param>
    /// <returns>The log-likelihood log P(sample|class).</returns>
    protected abstract T ComputeLogLikelihood(Vector<T> sample, int classIndex);

    /// <summary>
    /// Computes the log-sum-exp for numerical stability.
    /// </summary>
    /// <param name="values">A vector of log values.</param>
    /// <returns>log(sum(exp(values))).</returns>
    protected T LogSumExp(Vector<T> values)
    {
        // max + log(sum(exp(x - max))) for numerical stability
        var engine = Engine;
        var tensor = values.AsTensor();
        T max = engine.TensorMaxValue(tensor);
        T sum = engine.TensorSum(engine.TensorExp(engine.TensorSubtractScalar(tensor, max)));
        return NumOps.Add(max, NumOps.Log(sum));
    }

    /// <summary>
    /// Gets the class index for a given label value.
    /// </summary>
    /// <param name="label">The label value.</param>
    /// <returns>The zero-based class index.</returns>
    protected int GetClassIndex(T label)
    {
        if (ClassLabels == null)
        {
            throw new InvalidOperationException("Model must be trained before getting class index.");
        }

        int index = GetClassIndexFromLabel(label);
        if (index < 0)
        {
            throw new ArgumentException($"Label {label} not found in class labels.");
        }

        return index;
    }

    /// <inheritdoc/>
    private Vector<T> PackParameters()
    {
        // Return log priors as the base parameters
        if (LogPriors == null)
        {
            return new Vector<T>(0);
        }
        return LogPriors;
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (NaiveBayesBase<T>)Clone();
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    private void UnpackParameters(Vector<T> parameters)
    {
        // When the model is untrained (NumClasses == 0), infer NumClasses from the
        // parameter vector. This is required for the optimizer's InitializeRandomSolution
        // which creates random parameters before the model has seen any training data.
        if (NumClasses == 0 && parameters.Length > 0)
        {
            NumClasses = parameters.Length;
        }

        if (parameters.Length != NumClasses)
        {
            throw new ArgumentException($"Expected {NumClasses} parameters, got {parameters.Length}");
        }
        LogPriors = Vector<T>.Wrap(parameters.ToArray());
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        metadata.AdditionalInfo["FitPriors"] = Options.FitPriors;
        return metadata;
    }
}
