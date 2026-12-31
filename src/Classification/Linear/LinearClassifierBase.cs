using System.Text;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.Linear;

#pragma warning disable CS8601, CS8618 // Generic T defaults use default(T) - always used with value types

/// <summary>
/// Provides a base implementation for linear classifiers.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Linear classifiers learn a linear decision function: f(x) = w * x + b
/// where w is the weight vector and b is the bias (intercept).
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Linear classifiers are one of the simplest forms of machine learning:
///
/// How they work:
/// 1. Each feature gets a weight (importance score)
/// 2. Multiply each feature by its weight and sum them up
/// 3. Add a bias term
/// 4. If the result is positive, predict one class; otherwise, the other
///
/// The training process adjusts the weights to correctly classify
/// training examples.
///
/// Advantages:
/// - Fast to train and predict
/// - Work well with many features
/// - Easy to interpret (weight = feature importance)
/// - Often surprisingly effective
/// </para>
/// </remarks>
public abstract partial class LinearClassifierBase<T> : ProbabilisticClassifierBase<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>, IGradientComputable<T, Matrix<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The weight matrix followed by the intercepts, packed exactly as before. PackParameters and UnpackParameters ARE the previous
    /// GetParameters and SetParameters, renamed rather than rewritten, so the layout is
    /// byte-for-byte unchanged. What changes is that the COUNT now folds this same
    /// component instead of ClassifierBase's NumFeatures * NumClasses formula, which
    /// described the classifier's shape rather than what it serializes.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            // One component, whichever layout the fit has: a manifest holds at most one resizable variable-length
            // component. Through the methods, not the fields: a field named in this registration is taken to be
            // persisted by the parameter registry and is left out of the model's saved state.
            () => PackAllParameters().Length,
            PackAllParameters,
            UnpackAllParameters));
    }
    /// <summary>
    /// Gets the linear classifier specific options.
    /// </summary>
    protected new LinearClassifierOptions<T> Options => (LinearClassifierOptions<T>)base.Options;

    /// <summary>
    /// The learned weight vector.
    /// </summary>
    protected Vector<T>? Weights { get; set; }

    /// <summary>
    /// The learned intercept (bias) term.
    /// </summary>
    protected T Intercept { get; set; } = default;

    /// <summary>
    /// Random number generator for shuffling.
    /// </summary>
    protected Random? Random { get; set; }

    /// <summary>
    /// Initializes a new instance of the LinearClassifierBase class.
    /// </summary>
    /// <param name="options">Configuration options for the linear classifier. The classifier keeps a copy, so changing this
    /// object afterwards does not change the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    protected LinearClassifierBase(LinearClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base((options ?? new LinearClassifierOptions<T>()).Own(), regularization, new HingeLoss<T>())
    {
        Intercept = NumOps.Zero;
    }

    /// <summary>
    /// Initializes the weights before training.
    /// </summary>
    protected virtual void InitializeWeights()
    {
        Weights = new Vector<T>(NumFeatures);
        Intercept = NumOps.Zero;
        Random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Computes the decision function value for a single sample.
    /// </summary>
    /// <param name="sample">The feature vector for a single sample.</param>
    /// <returns>The decision function value (w * x + b).</returns>
    protected T DecisionFunction(Vector<T> sample)
    {
        if (Weights is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        // Use Engine for hardware-accelerated dot product: w · x + b
        return NumOps.Add(Intercept, Engine.DotProduct(Weights, sample));
    }

    /// <summary>
    /// Computes decision function values for all samples.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A vector of decision function values.</returns>
    public Vector<T> DecisionFunctionBatch(Matrix<T> input)
    {
        if (Weights is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // w · x + b for every row in one matrix-vector product
        var products = Engine.MatrixVectorMultiply(input, Weights);
        return Engine.TensorAddScalar(products.AsTensor(), Intercept).ToVector();
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_classWeights is not null)
        {
            return PredictClasses(input);
        }

        if (ClassLabels is null || Weights is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int n = input.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // For binary classification: non-negative decision -> last class, negative -> first class
        var engine = Engine;
        var negative = engine.TensorLessThan(DecisionFunctionBatch(input).AsTensor(), NumOps.Zero);
        return engine.TensorWhere(negative, FilledVector(n, ClassLabels[0]).AsTensor(),
            FilledVector(n, ClassLabels[ClassLabels.Length - 1]).AsTensor()).ToVector();
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        // A fit on more than two classes has a decision value per class; their softmax is the probability.
        if (_classWeights is not null)
        {
            return PredictClassProbabilities(input);
        }

        // A binary fit: the sigmoid of the one decision value.
        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        // Convert decision function to probabilities using sigmoid
        var engine = Engine;
        var prob = engine.Sigmoid(DecisionFunctionBatch(input));
        var columns = new List<Vector<T>> { engine.ScalarMinusTensor(NumOps.One, prob.AsTensor()).ToVector() };
        if (NumClasses > 1)
        {
            columns.Add(prob);
        }

        return StackColumns(columns);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
    {
        var probs = PredictProbabilities(input);
        if (probs.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        // Clamp probability to avoid log(0)
        var engine = Engine;
        return engine.TensorLog(engine.TensorClampMin(Tensor<T>.FromMatrix(probs), Tolerance(1e-15))).ToMatrix();
    }

    /// <summary>
    /// Computes the sigmoid function.
    /// </summary>
    protected T Sigmoid(T x)
    {
        // sigmoid(x) = 1 / (1 + exp(-x))
        T negX = NumOps.Negate(x);
        T expNegX = NumOps.Exp(negX);
        return NumOps.Divide(NumOps.One, NumOps.Add(NumOps.One, expNegX));
    }

    /// <summary>
    /// Applies one L1 (truncated-gradient) penalty step to the weights: w = sign(w) max(0, |w| - lr alpha).
    /// </summary>
    /// <remarks>
    /// The step is clipped at zero, so a weight the penalty drives to zero stays there instead of oscillating
    /// around it. The built-in stochastic learners use the cumulative form instead (<see cref="ApplyL1PenaltyPart"/>,
    /// scikit-learn's), which also remembers how much penalty each weight has already absorbed.
    /// </remarks>
    protected void ApplyL1Gradient(T learningRate, T alpha)
    {
        if (Weights is null || Weights.Length == 0) return;

        var shrunk = Engine.TensorClampMin(
            Engine.TensorSubtractScalar(Engine.TensorAbs(Weights.AsTensor()), NumOps.Multiply(learningRate, alpha)),
            NumOps.Zero);
        Weights = Engine.TensorMultiply(Engine.Sign(Weights).AsTensor(), shrunk).ToVector();
    }

    /// <summary>
    /// Applies one L2 penalty step to the weights: w = w (1 - lr alpha), the gradient step of (alpha / 2) ||w||^2.
    /// </summary>
    /// <remarks>
    /// Call it once per sample update so the objective is scikit-learn's <c>alpha / 2 ||w||^2 + mean loss</c>.
    /// </remarks>
    protected void ApplyL2Gradient(T learningRate, T alpha)
    {
        if (Weights is null || Weights.Length == 0) return;

        T shrink = NumOps.Subtract(NumOps.One, NumOps.Multiply(learningRate, alpha));
        if (NumOps.Compare(shrink, NumOps.Zero) < 0)
        {
            shrink = NumOps.Zero;
        }

        Weights = Engine.Multiply(Weights, shrink);
    }

    /// <summary>
    /// True for a model from a file saved before the stopping rule became scikit-learn's. It keeps its own rule when it is
    /// trained again.
    /// </summary>
    private bool _keepsEarlierStopping;

    /// <summary>Whether the model stops by the rule of the release that saved it.</summary>
    private protected bool KeepsEarlierStopping => _keepsEarlierStopping;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("LinearClassifierBase._keepsEarlierStopping", () =>
        {
            _keepsEarlierStopping = true;
            Options.UseDefaults(0.01, Options.Penalty, 1e-4);
        });
    }

    private const int EpochsWithoutImprovementToStop = 5;
    private double _bestObjective;
    private int _epochsWithoutImprovement;

    /// <summary>
    /// scikit-learn's stopping rule (SGDClassifier, tol and n_iter_no_change = 5): true after five epochs in a row whose
    /// mean objective is above the best one minus <see cref="LinearClassifierOptions{T}.Tolerance"/>.
    /// </summary>
    private protected bool StopsAfter(double epochObjective, int rows)
    {
        double mean = epochObjective / rows;
        _epochsWithoutImprovement = mean > _bestObjective - Options.Tolerance ? _epochsWithoutImprovement + 1 : 0;
        _bestObjective = Math.Min(_bestObjective, mean);
        return _epochsWithoutImprovement >= EpochsWithoutImprovementToStop;
    }

    /// <summary>alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2) at the current weights.</summary>
    private protected double PenaltyTerm()
    {
        if (Weights is null || Options.Penalty == LinearPenalty.None || Options.Alpha == 0.0) return 0.0;
        double share = L1Share;
        double term = share < 1.0 ? (1.0 - share) * 0.5 * NumOps.ToDouble(Engine.DotProduct(Weights, Weights)) : 0.0;
        if (share > 0.0) term += share * NumOps.ToDouble(Engine.TensorSum(Engine.TensorAbs(Weights.AsTensor())));
        return Options.Alpha * term;
    }

    // Cumulative L1 penalty state of the current fit (Tsuruoka, Tsujii and Ananiadou 2009, as scikit-learn's SGD):
    // the total L1 penalty every weight could have received so far, and the penalty each weight actually received.
    private double _totalL1Penalty;
    private Tensor<T>? _receivedL1Penalty;
    private T[]? _receivedL1PenaltyArray;

    /// <summary>
    /// The share of <see cref="LinearClassifierOptions{T}.Alpha"/> that goes to the L1 term: 1 for L1, 0 for L2 and
    /// none, <see cref="LinearClassifierOptions{T}.L1Ratio"/> for the elastic net (scikit-learn's l1_ratio).
    /// </summary>
    private double L1Share => Options.Penalty switch
    {
        LinearPenalty.L1 => 1.0,
        LinearPenalty.ElasticNet => Options.L1Ratio,
        _ => 0.0
    };

    /// <summary>
    /// Starts a stochastic fit: validates the penalty options and clears the cumulative L1 penalty state.
    /// </summary>
    private protected void BeginPenalizedFit()
    {
        if (Options.Penalty == LinearPenalty.ElasticNet && !(Options.L1Ratio >= 0.0 && Options.L1Ratio <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(Options.L1Ratio), Options.L1Ratio,
                "L1Ratio must lie in [0, 1].");
        }

        _totalL1Penalty = 0.0;
        _receivedL1Penalty = null;
        _receivedL1PenaltyArray = null;
        _bestObjective = double.PositiveInfinity;
        _epochsWithoutImprovement = 0;
    }

    /// <summary>
    /// The L2 part of the per-sample penalty step, applied after the sample's loss gradient is computed and before
    /// the data step: w = w max(0, 1 - (1 - l1_ratio) lr alpha), as scikit-learn's SGD.
    /// </summary>
    /// <remarks>
    /// Stochastic learners (SGD, perceptron) take one data step per sample, so the penalty is applied per sample
    /// too, which makes the objective alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2) + mean loss. Applying it
    /// once per epoch made <c>Alpha</c> about n/2 times weaker than documented.
    /// </remarks>
    private protected void ApplyL2PenaltyPart(T learningRate, T alpha)
    {
        if (Options.Penalty == LinearPenalty.L2 || Options.Penalty == LinearPenalty.ElasticNet)
        {
            ApplyL2Gradient(learningRate, NumOps.Multiply(alpha, NumOps.FromDouble(1.0 - L1Share)));
        }
    }

    /// <summary>
    /// The L1 part of the per-sample penalty step, applied after the data step: scikit-learn's cumulative L1
    /// penalty. The total penalty u grows by l1_ratio lr alpha per sample, and each weight is pulled toward zero by
    /// the part of u it has not yet received, clipped at zero.
    /// </summary>
    /// <remarks>
    /// Unlike a plain truncated-gradient step, the cumulative form remembers how much penalty each weight has
    /// absorbed, so a weight that a noisy data step pushes away from zero is pulled back by the full outstanding
    /// penalty, and the weights of irrelevant features end at exactly zero.
    /// </remarks>
    private protected void ApplyL1PenaltyPart(T learningRate, T alpha)
    {
        double share = L1Share;
        if (Weights is null || Weights.Length == 0 || share <= 0.0)
        {
            return;
        }

        _totalL1Penalty += share * NumOps.ToDouble(learningRate) * NumOps.ToDouble(alpha);
        T total = NumOps.FromDouble(_totalL1Penalty);
        var engine = Engine;
        var w = Weights.AsTensor();
        var received = _receivedL1Penalty ?? new Tensor<T>(new[] { Weights.Length });

        // w > 0: max(0, w - (u + q)); w < 0: min(0, w + (u - q)); w = 0 stays.
        var shrunkPositive = engine.TensorClampMin(engine.TensorSubtract(w, engine.TensorAddScalar(received, total)), NumOps.Zero);
        var raisedNegative = engine.TensorAdd(w, engine.ScalarMinusTensor(total, received));
        var clippedNegative = engine.TensorSubtract(raisedNegative, engine.TensorClampMin(raisedNegative, NumOps.Zero));
        var updated = engine.TensorWhere(engine.TensorGreaterThan(w, NumOps.Zero), shrunkPositive,
            engine.TensorWhere(engine.TensorLessThan(w, NumOps.Zero), clippedNegative, w));

        _receivedL1Penalty = engine.TensorAdd(received, engine.TensorSubtract(updated, w));
        Weights = updated.ToVector();
    }

    /// <summary>
    /// Shuffles the training data indices.
    /// </summary>
    protected int[] ShuffleIndices(int n)
    {
        var indices = new int[n];
        for (int i = 0; i < n; i++)
        {
            indices[i] = i;
        }

        ShuffleIndicesInPlace(indices);
        return indices;
    }

    /// <summary>
    /// Fills <paramref name="indices"/> with 0..n-1 and shuffles in place when <see cref="LinearClassifierOptions{T}.Shuffle"/> is enabled.
    /// </summary>
    private protected void ShuffleIndicesInPlace(int[] indices)
    {
        int n = indices.Length;
        for (int i = 0; i < n; i++)
        {
            indices[i] = i;
        }

        if (Options.Shuffle && Random is not null)
        {
            for (int i = n - 1; i > 0; i--)
            {
                int j = Random.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }
    }

    /// <summary>
    /// Zero-allocation penalty term over a weight span.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place generic T fallback; double uses specialized fast path.")]
    private protected double PenaltyTermSpan(ReadOnlySpan<T> weights)
    {
        if (weights.Length == 0 || Options.Penalty == LinearPenalty.None || Options.Alpha == 0.0) return 0.0;
        double share = L1Share;
        double l2Sum = 0.0;
        double l1Sum = 0.0;
        for (int j = 0; j < weights.Length; j++)
        {
            double w = NumOps.ToDouble(weights[j]);
            if (share < 1.0) l2Sum += w * w;
            if (share > 0.0) l1Sum += Math.Abs(w);
        }

        double term = share < 1.0 ? (1.0 - share) * 0.5 * l2Sum : 0.0;
        if (share > 0.0) term += share * l1Sum;
        return Options.Alpha * term;
    }

    /// <summary>
    /// Zero-allocation L2 penalty step directly on the weight span.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place generic T fallback; double uses specialized fast path.")]
    private protected void ApplyL2PenaltyInPlace(Span<T> weights, T learningRate, T alpha)
    {
        if (weights.Length == 0) return;
        if (Options.Penalty != LinearPenalty.L2 && Options.Penalty != LinearPenalty.ElasticNet) return;

        T effectiveAlpha = NumOps.Multiply(alpha, NumOps.FromDouble(1.0 - L1Share));
        T shrink = NumOps.Subtract(NumOps.One, NumOps.Multiply(learningRate, effectiveAlpha));
        if (NumOps.Compare(shrink, NumOps.Zero) < 0)
        {
            shrink = NumOps.Zero;
        }

        for (int j = 0; j < weights.Length; j++)
        {
            weights[j] = NumOps.Multiply(weights[j], shrink);
        }
    }

    /// <summary>
    /// Zero-allocation cumulative L1 penalty step directly on the weight span.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place generic T fallback; double uses specialized fast path.")]
    private protected void ApplyL1PenaltyInPlace(Span<T> weights, T learningRate, T alpha)
    {
        double share = L1Share;
        if (weights.Length == 0 || share <= 0.0)
        {
            return;
        }

        _totalL1Penalty += share * NumOps.ToDouble(learningRate) * NumOps.ToDouble(alpha);
        T total = NumOps.FromDouble(_totalL1Penalty);
        T zero = NumOps.Zero;
        var received = _receivedL1PenaltyArray;
        if (received is null || received.Length != weights.Length)
        {
            received = new T[weights.Length];
            _receivedL1PenaltyArray = received;
        }

        for (int j = 0; j < weights.Length; j++)
        {
            T w = weights[j];
            int cmp = NumOps.Compare(w, zero);
            if (cmp > 0)
            {
                T updated = NumOps.Subtract(w, NumOps.Add(received[j], total));
                if (NumOps.Compare(updated, zero) < 0) updated = zero;
                received[j] = NumOps.Add(received[j], NumOps.Subtract(updated, w));
                weights[j] = updated;
            }
            else if (cmp < 0)
            {
                T updated = NumOps.Add(w, NumOps.Subtract(total, received[j]));
                if (NumOps.Compare(updated, zero) > 0) updated = zero;
                received[j] = NumOps.Add(received[j], NumOps.Subtract(updated, w));
                weights[j] = updated;
            }
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place generic T fallback; double uses specialized fast path.")]
    private protected T DotSpan(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        T sum = NumOps.Zero;
        for (int j = 0; j < a.Length; j++)
        {
            sum = NumOps.Add(sum, NumOps.Multiply(a[j], b[j]));
        }

        return sum;
    }

    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place generic T fallback; double uses specialized fast path.")]
    private protected void AddScaledInPlace(Span<T> weights, ReadOnlySpan<T> sample, T scale)
    {
        for (int j = 0; j < weights.Length; j++)
        {
            weights[j] = NumOps.Add(weights[j], NumOps.Multiply(sample[j], scale));
        }
    }

    private protected static double DotDouble(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        int n = a.Length;
        int i = 0;
        double sum = 0.0;
#if NET6_0_OR_GREATER
        int width = System.Numerics.Vector<double>.Count;
        if (n >= width)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            for (; i <= n - width; i += width)
            {
                acc += new System.Numerics.Vector<double>(a.Slice(i, width))
                     * new System.Numerics.Vector<double>(b.Slice(i, width));
            }

            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }
#endif
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    private protected static void AddScaledDouble(Span<double> weights, ReadOnlySpan<double> sample, double scale)
    {
        int n = weights.Length;
        int i = 0;
#if NET6_0_OR_GREATER
        int width = System.Numerics.Vector<double>.Count;
        if (n >= width)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            for (; i <= n - width; i += width)
            {
                var w = new System.Numerics.Vector<double>(weights.Slice(i, width));
                var s = new System.Numerics.Vector<double>(sample.Slice(i, width));
                (w + s * vScale).CopyTo(weights.Slice(i, width));
            }
        }
#endif
        for (; i < n; i++) weights[i] += sample[i] * scale;
    }

    private protected static void ScaleDouble(Span<double> weights, double scale)
    {
        int n = weights.Length;
        int i = 0;
#if NET6_0_OR_GREATER
        int width = System.Numerics.Vector<double>.Count;
        if (n >= width)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            for (; i <= n - width; i += width)
            {
                var w = new System.Numerics.Vector<double>(weights.Slice(i, width));
                (w * vScale).CopyTo(weights.Slice(i, width));
            }
        }
#endif
        for (; i < n; i++) weights[i] *= scale;
    }

    /// <inheritdoc/>
    private protected Vector<T> PackParameters()
    {
        if (Weights is null)
        {
            return new Vector<T>(0);
        }

        // Return weights + intercept
        var weights = FitToLength(Weights, NumFeatures);
        return Options.FitIntercept
            ? Vector<T>.Concatenate(weights, Vector<T>.FromArray(new[] { Intercept }))
            : weights.Clone();
    }

    /// <inheritdoc/>
    private protected void UnpackParameters(Vector<T> parameters)
    {
        // When the model is untrained (NumFeatures == 0), infer NumFeatures from the
        // parameter vector. This is required for the optimizer's InitializeRandomSolution
        // which creates random parameters before the model has seen any training data.
        if (NumFeatures == 0 && parameters.Length > 0)
        {
            NumFeatures = Options.FitIntercept ? parameters.Length - 1 : parameters.Length;
        }

        int expectedLength = Options.FitIntercept ? NumFeatures + 1 : NumFeatures;
        if (parameters.Length != expectedLength)
        {
            throw new ArgumentException($"Expected {expectedLength} parameters, got {parameters.Length}");
        }

        Weights = NumFeatures == 0 ? new Vector<T>(0) : parameters.GetSubVector(0, NumFeatures).Clone();

        if (Options.FitIntercept)
        {
            Intercept = parameters[NumFeatures];
        }
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (LinearClassifierBase<T>)Clone();
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    public Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
        => ComputeGradientsCore(input, target, lossFunction);

    // The gradient a subclass with its own parameter layout (a weight row per class) supplies in that layout.
    private protected virtual Vector<T> ComputeGradientsCore(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction)
    {
        if (_classWeights is not null)
        {
            return ComputeClassGradients(input, target);
        }

        // Compute gradients for linear classifier
        if (Weights is null || input.Rows == 0)
        {
            return new Vector<T>(NumFeatures);
        }

        // Use decision function scores (continuous) instead of discrete predictions
        // for proper gradient computation
        var scores = DecisionFunctionBatch(input);

        // Compute error vector once: error = scores - target
        var errors = Engine.Subtract(scores, target);

        // Gradient: grad[j] = mean(error · x[:,j]) = (X^T error) / n
        T invN = NumOps.FromDouble(1.0 / input.Rows);
        var gradients = Engine.Multiply(Engine.MatrixVectorMultiply(Engine.MatrixTranspose(input), errors), invN);
        return FitToLength(gradients, NumFeatures);
    }

    /// <inheritdoc/>
    public void ApplyGradients(Vector<T> gradients, T learningRate) => ApplyGradientsCore(gradients, learningRate);

    private protected virtual void ApplyGradientsCore(Vector<T> gradients, T learningRate)
    {
        if (_classWeights is not null)
        {
            ApplyClassGradients(gradients, learningRate);
            return;
        }

        if (Weights is null || Weights.Length == 0) return;

        // Only the first min(NumFeatures, gradients.Length) weights are updated
        var update = Engine.Multiply(FitToLength(FitToLength(gradients, Math.Min(NumFeatures, gradients.Length)), Weights.Length), learningRate);
        Weights = Engine.Subtract(Weights, update);
    }

    // One row of weights and one intercept per class, for more than two classes. Null for a binary fit, which
    // keeps the single weight vector of the base class.
    private protected Matrix<T>? _classWeights;
    private protected Vector<T>? _classIntercepts;

    // A binary fit is the base's weight vector and intercept; a fit on more than two classes is the per-class
    // weight rows followed by the per-class intercepts. Never both.
    private protected Vector<T> PackAllParameters() =>
        _classWeights is null || _classIntercepts is null ? PackParameters() : PackClassParameters();

    private protected void UnpackAllParameters(Vector<T> parameters)
    {
        if (NumClasses > 2)
        {
            int expected = NumClasses * (NumFeatures + 1);
            if (parameters.Length != expected)
            {
                throw new ArgumentException(
                    $"Expected {expected} parameters for {NumClasses} classes and {NumFeatures} features " +
                    $"(a weight row and an intercept per class), got {parameters.Length}.");
            }

            UnpackClassParameters(parameters);
            Weights = null;
            Intercept = NumOps.Zero;
            return;
        }

        _classWeights = null;
        _classIntercepts = null;
        UnpackParameters(parameters);
    }

    // For a fit on more than two classes the gradient is that of the mean squared error against the +1/-1 class
    // targets, laid out as the per-class parameters are: the weight rows, then the intercepts.
    private Vector<T> ComputeClassGradients(Matrix<T> input, Vector<T> target)
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            throw new InvalidOperationException("The model has no per-class weights.");
        }

        int classes = _classWeights.Rows;
        int features = _classWeights.Columns;
        if (input.Rows == 0)
        {
            return new Vector<T>(classes * (features + 1));
        }

        var engine = Engine;
        var targets = engine.TensorSubtractScalar(engine.TensorMultiplyScalar(ClassMembership(target), NumOps.FromDouble(2)), NumOps.One);
        var errors = engine.TensorSubtract(Tensor<T>.FromMatrix(ClassDecisionFunction(input)), targets);
        T scale = NumOps.FromDouble(1.0 / input.Rows);

        // [classes, features] = errors' X / n, and the mean error per class for the intercepts.
        var weightGradient = engine.TensorMultiplyScalar(
            engine.TensorMatMul(errors.Transpose([1, 0]), Tensor<T>.FromMatrix(input)), scale);
        var interceptGradient = engine.ReduceMean(errors, new[] { 0 }, false);
        return Vector<T>.Concatenate(weightGradient.Reshape(classes * features).ToVector(), interceptGradient.Reshape(classes).ToVector());
    }

    // For a fit on more than two classes the step is applied to the per-class weights and intercepts.
    private void ApplyClassGradients(Vector<T> gradients, T learningRate)
    {
        var current = PackClassParameters();
        if (gradients is null || gradients.Length != current.Length)
        {
            throw new ArgumentException(
                $"Expected {current.Length} gradients (a weight row and an intercept per class), got {gradients?.Length ?? 0}.",
                nameof(gradients));
        }

        UnpackClassParameters(Engine.Subtract(current, Engine.Multiply(gradients, learningRate)));
    }

    private protected Vector<T> PackClassParameters()
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            return new Vector<T>(0);
        }

        var weights = Tensor<T>.FromMatrix(_classWeights).Reshape(_classWeights.Rows * _classWeights.Columns).ToVector();
        return Vector<T>.Concatenate(weights, _classIntercepts);
    }

    private protected void UnpackClassParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            _classWeights = null;
            _classIntercepts = null;
            return;
        }

        int classes = NumClasses;
        if (classes < 1 || parameters.Length % classes != 0)
        {
            throw new ArgumentException(
                $"Expected a multiple of {classes} class parameters (weights and an intercept per class), got {parameters.Length}.");
        }

        int features = parameters.Length / classes - 1;
        _classWeights = new Tensor<T>(new[] { classes, features }, parameters.GetSubVector(0, classes * features)).ToMatrix();
        _classIntercepts = parameters.GetSubVector(classes * features, classes).Clone();
    }

    /// <summary>
    /// The decision value of every class for every row: <c>X · W' + b</c>, shaped <c>[rows, classes]</c>. For a
    /// binary fit there is one decision value per row; use <see cref="LinearClassifierBase{T}.DecisionFunctionBatch"/>.
    /// </summary>
    /// <param name="input">The feature matrix.</param>
    /// <exception cref="InvalidOperationException">The model was not fitted on more than two classes.</exception>
    public Matrix<T> ClassDecisionFunction(Matrix<T> input)
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            throw new InvalidOperationException(
                "Per-class decision values exist for a model fitted on more than two classes. A binary fit has one decision value per row (DecisionFunctionBatch).");
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, _classWeights.Rows);
        }

        var engine = Engine;
        var scores = engine.TensorMatMul(Tensor<T>.FromMatrix(input), Tensor<T>.FromMatrix(_classWeights).Transpose([1, 0]));
        return engine.TensorAdd(scores, _classIntercepts.AsTensor().Reshape(1, _classIntercepts.Length)).ToMatrix();
    }

    private Vector<T> PredictClasses(Matrix<T> input)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // The class with the largest decision value; the first one on a tie.
        var winners = ArgMaxRows(ClassDecisionFunction(input));
        return Engine.TensorGather(ClassLabels.AsTensor(), winners.Reshape(winners.Length), 0).AsVector();
    }

    // Ridge classification fits decision values, not probabilities. For two classes these are the sigmoid of the
    // decision value, as before; for more, the softmax of the per-class decision values. Both order the classes as
    // <see cref="Predict"/> does, and neither is calibrated.
    private Matrix<T> PredictClassProbabilities(Matrix<T> input)
    {
        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        return Engine.Softmax(Tensor<T>.FromMatrix(ClassDecisionFunction(input)), 1).ToMatrix();
    }

    /// <summary>
    /// Fits more than two classes one against the rest: <paramref name="fitBinary"/> is given the +1/-1 targets of
    /// each class in turn and must leave that machine in <see cref="Weights"/> and <see cref="Intercept"/>. The
    /// machines are kept as one weight row and one intercept per class.
    /// </summary>
    private protected void FitOneVsRest(Vector<T> y, Action<Vector<T>> fitBinary)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Class labels have not been initialized.");
        }

        int classes = NumClasses;
        int features = NumFeatures;
        T[] labels = ClassLabels.ToArray();
        T[] table = FilledVector(classes * features, NumOps.Zero).ToArray();
        var intercepts = new T[classes];
        T two = NumOps.FromDouble(2);
        T one = NumOps.One;
        var targets = y.AsTensor();
        for (int c = 0; c < classes; c++)
        {
            var signed = y.Length == 0
                ? new Vector<T>(0)
                : Engine.TensorSubtractScalar(Engine.TensorMultiplyScalar(Engine.TensorEquals(targets, labels[c]), two), one).ToVector();
            fitBinary(signed);
            if (Weights is not null)
            {
                Array.Copy(FitToLength(Weights, features).ToArray(), 0, table, c * features, features);
            }

            intercepts[c] = Intercept;
        }

        _classWeights = new Tensor<T>(new[] { classes, features }, new Vector<T>(table)).ToMatrix();
        _classIntercepts = new Vector<T>(intercepts);
        Weights = null;
        Intercept = NumOps.Zero;
    }

    /// <summary>Forgets the per-class machines of an earlier fit on more than two classes.</summary>
    private protected void ClearClassMachines()
    {
        _classWeights = null;
        _classIntercepts = null;
    }

    /// <summary>
    /// Maps labels to +1 (the last class label) and -1 (every other label).
    /// </summary>
    /// <param name="y">The label vector.</param>
    /// <returns>The +1/-1 targets.</returns>
    private protected Vector<T> SignedBinaryTargets(Vector<T> y)
    {
        if (ClassLabels is null || y.Length == 0)
        {
            return new Vector<T>(y.Length);
        }

        var engine = Engine;
        var isPositive = engine.TensorEquals(y.AsTensor(), ClassLabels[ClassLabels.Length - 1]);
        return engine.TensorSubtractScalar(engine.TensorMultiplyScalar(isPositive, NumOps.FromDouble(2)), NumOps.One).ToVector();
    }

    /// <summary>
    /// The first <see cref="ClassifierBase{T}.NumFeatures"/> values of row <paramref name="row"/>.
    /// </summary>
    private protected Vector<T> GetSample(Matrix<T> x, int row)
    {
        return x.Columns == NumFeatures ? x.GetRow(row) : x.GetRowSegment(row, 0, NumFeatures);
    }

    /// <summary>
    /// w = w + scale * sample.
    /// </summary>
    private protected void AddScaledSample(Vector<T> sample, T scale)
    {
        if (Weights is null) return;
        Weights = Engine.Add(Weights, Engine.Multiply(sample, scale));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["LearningRate"] = Options.LearningRate;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Penalty"] = Options.Penalty.ToString();
        metadata.AdditionalInfo["Loss"] = Options.Loss.ToString();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        return metadata;
    }
}
