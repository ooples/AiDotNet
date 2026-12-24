using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability;
using AiDotNet.Tensors.Engines;
using AiDotNet.Interpretability.Explainers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Validation;

using AiDotNet.Models.Parameters;

namespace AiDotNet.Models;

/// <summary>
/// Represents a linear model that uses a vector of coefficients to make predictions.
/// </summary>
/// <remarks>
/// <para>
/// This class implements a simple linear model where predictions are made by computing the dot product of the input 
/// features and a vector of coefficients. It provides methods for training the model using linear regression, 
/// evaluating predictions, and genetic algorithm operations like mutation and crossover. This model is useful for 
/// linear regression problems and can serve as a building block for more complex models.
/// </para>
/// <para><b>For Beginners:</b> This is a simple linear model that makes predictions by multiplying each input by a weight and adding them up.
/// 
/// When using this model:
/// - Each input feature has a corresponding coefficient (weight)
/// - Predictions are made by multiplying each input by its coefficient and summing the results
/// - The model can be trained using linear regression on example data
/// - It supports genetic algorithm operations for optimization
/// 
/// For example, if predicting house prices, the model might learn that:
/// price = 50,000 * bedrooms + 100 * square_feet + 20,000 * bathrooms
///
/// This is one of the simplest and most interpretable machine learning models,
/// making it a good starting point for many problems.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // bedrooms, square feet, bathrooms
/// var features = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 3, 1500, 2 }, { 4, 2100, 3 }, { 2, 900, 1 }, { 5, 3000, 3 }
/// });
/// var prices = new Vector&lt;double&gt;(new double[] { 320000, 415000, 210000, 560000 });
///
/// // A linear model is one coefficient per feature; the builder fits them.
/// var coefficients = new Vector&lt;double&gt;(new double[] { 50000, 100, 20000 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new VectorModel&lt;double&gt;(coefficients))
///     .Build(features, prices);
///
/// // Predict the price of a 3-bed, 1500 sqft, 2-bath house
/// var input = new Matrix&lt;double&gt;(1, 3);
/// input[0, 0] = 3; input[0, 1] = 1500; input[0, 2] = 2;
/// Vector&lt;double&gt; prediction = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Pattern Recognition and Machine Learning", "https://www.springer.com/gp/book/9780387310732")]
public partial class VectorModel<T> : ModelBase<T, Matrix<T>, Vector<T>>, IInterpretableModel<T>
{

    /// <inheritdoc />
    /// <remarks>
    /// The flat parameter vector is <c>[coefficients..., intercept]</c> (scikit-learn's <c>coef_</c> then
    /// <c>intercept_</c>), the same layout <see cref="WithParameters"/>, <see cref="ComputeGradients"/> and
    /// <see cref="ApplyGradients"/> use, so <c>GetParameters() - lr * ComputeGradients(...)</c> is a valid step.
    /// Coefficients and intercept are registered as ONE component: registered separately, the registry moves
    /// the variable-length coefficient vector behind the intercept and the flat order became
    /// <c>[intercept, coefficients...]</c>. The getter copies so callers cannot mutate the model through the
    /// returned vector.
    /// </remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new CoefficientsAndInterceptSource(this));
    }

    // Layout of the flat parameter vector in a checkpoint. Version 1 is [coefficients..., intercept]. Checkpoints
    // written before the layout was recorded (no entry, version 0) stored [intercept, coefficients...], because the
    // registry then placed the fixed-size intercept ahead of the variable-length coefficients.
    private const int ParameterLayoutVersion = 1;
    private const string ParameterLayoutStateName = "VectorModel.$parameterLayout";

    /// <inheritdoc />
    /// <remarks>Records the parameter layout version so a later load maps an older layout instead of swapping the
    /// intercept with a coefficient, and refuses a newer, unknown layout with an <see cref="InvalidDataException"/>.
    /// </remarks>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion(ParameterLayoutStateName, ParameterLayoutVersion, MigrateParameterLayout);

        // An older file does not say whether its model was trained; it was saved to be used, so take it as trained.
        state.DeclareLayoutVersion("VectorModel.$fitState", 1, saved => _isFitted |= saved == 0);
    }

    // Runs after the flat parameter vector has been restored. Layout 0 (a checkpoint saved before the layout was
    // versioned) stored [intercept, coefficients...], which the current source has just read as
    // [coefficients..., intercept]; put each value back where it belongs.
    private void MigrateParameterLayout(int savedLayout)
    {
        if (savedLayout == ParameterLayoutVersion)
        {
            return;
        }

        var legacy = GetParameters();
        int featureCount = legacy.Length - 1;
        var coefficients = new Vector<T>(featureCount);
        legacy.AsSpan().Slice(1, featureCount).CopyTo(coefficients.AsWritableSpan());
        Coefficients = coefficients;
        Intercept = legacy[0];
        _cachedFeatureImportance = null;
    }

    /// <summary>
    /// The single parameter component of a <see cref="VectorModel{T}"/>: <c>[coefficients..., intercept]</c>.
    /// </summary>
    /// <remarks>
    /// Variable-length like the coefficient vector it wraps: an unfitted (empty) model learns its width from the
    /// next restore, after which the width is an exact contract. Reads copy, so callers cannot mutate the model
    /// through the returned vector.
    /// </remarks>
    private sealed class CoefficientsAndInterceptSource : IVariableLengthParameterSource<T>, IParameterLayoutSource
    {
        private readonly VectorModel<T> _model;

        public CoefficientsAndInterceptSource(VectorModel<T> model) => _model = model;

        public long ParameterCount => _model.Coefficients.Length + 1L;

        public bool CanResizeOnRestore => _model.Coefficients.Length == 0;

        public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
        {
            int count = _model.Coefficients.Length + 1;
            return new[]
            {
                new ParameterSlotDescriptor(
                    "$", ParameterSlotRole.Trainable, ParameterReadiness.Materialized, count,
                    shape: new[] { count }, elementType: typeof(T).FullName)
            };
        }

        public Vector<T> GetParameters()
        {
            var coefficients = _model.Coefficients;
            var flat = new Vector<T>(coefficients.Length + 1);
            coefficients.AsSpan().CopyTo(flat.AsWritableSpan());
            flat[coefficients.Length] = _model.Intercept;
            return flat;
        }

        public void SetParameters(Vector<T> parameters)
        {
            if (parameters is null) throw new ArgumentNullException(nameof(parameters));
            int featureCount = _model.Coefficients.Length;
            if (parameters.Length < 1 || (featureCount > 0 && parameters.Length != featureCount + 1))
                throw new ArgumentException(
                    (featureCount > 0 ? $"Expected {featureCount + 1} parameters" : "Expected at least 1 parameter") +
                    $" (coefficients followed by the intercept), got {parameters.Length}.",
                    nameof(parameters));

            var coefficients = new Vector<T>(parameters.Length - 1);
            parameters.AsSpan().Slice(0, parameters.Length - 1).CopyTo(coefficients.AsWritableSpan());
            _model.Coefficients = coefficients;
            _model.Intercept = parameters[parameters.Length - 1];
            _model._cachedFeatureImportance = null;

            // Even an all-zero vector is an explicit replacement model.
            _model._fitDiscarded = false;
        }
    }
    // The columns in use, in the order given, or null for all. The coefficients of the others are zero, and their columns
    // are never read.
    private int[]? _activeFeatures;

    // Whether the coefficients come from training rather than from the caller, and whether a new selection has discarded
    // such a fit, after which the model needs training or new parameters.
    private bool _isFitted;
    private bool _fitDiscarded;

    /// <inheritdoc/>
    private protected override void RestoreCheckpointParameters(Vector<T> parameters)
    {
        bool discarded = _fitDiscarded;
        base.RestoreCheckpointParameters(parameters);
        _fitDiscarded = discarded;
    }

    private void EnsureFitIsCurrent()
    {
        if (_fitDiscarded)
        {
            throw new InvalidOperationException(
                "The model was not trained since its features were selected. Train it before using it.");
        }
    }

    private void MarkFitted()
    {
        _isFitted = true;
        _fitDiscarded = false;
    }

    /// <summary>The coefficients of the columns in use.</summary>
    private Vector<T> ActiveCoefficients => _activeFeatures is { } active ? Coefficients.GetElements(active) : Coefficients;

    /// <summary>The columns in use of <paramref name="data"/>, which has all columns or already just those.</summary>
    private Matrix<T> SelectInput(Matrix<T> data) => InputFeatureSelection.Cut(data, _activeFeatures, FeatureCount);

    /// <summary>One value per feature, zero for a feature left out, from one value per column in use.</summary>
    private Vector<T> PerFeature(Vector<T> values) => _activeFeatures is { } active
        ? new Vector<T>(InputFeatureSelection.Spread(values.ToArray(), active, FeatureCount))
        : values;

    /// <summary>
    /// Relative singular-value tolerance used by the rank-revealing SVD fallback.
    /// </summary>
    /// <remarks>
    /// The fixed multiplier is a deliberate double-precision policy: combined with
    /// <c>max(rows, columns) * sigmaMax</c>, it rejects numerically meaningless singular directions
    /// while preserving useful rank for the small and moderately conditioned systems targeted here.
    /// It is floored at the machine epsilon of <typeparamref name="T"/>, the LAPACK/numpy default
    /// (<c>rcond = max(rows, columns) * eps</c>), because float and Half cannot resolve singular values
    /// below their own precision (and 1e-12 rounds to 0 in Half).
    /// </remarks>
    private const double PseudoInverseTolerance = 1e-12;

    /// <summary>
    /// Gets the vector of coefficients used by the model.
    /// </summary>
    /// <value>A Vector&lt;T&gt; containing the model's coefficients.</value>
    /// <remarks>
    /// <para>
    /// This property contains the vector of coefficients that the model uses to make predictions. Each coefficient 
    /// corresponds to a feature in the input data and represents the weight or importance of that feature in the model's 
    /// predictions. The coefficients are learned during training and are used to compute the dot product with input 
    /// features when making predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This contains the weights that the model applies to each input feature.
    /// 
    /// The coefficients:
    /// - Are the numbers that multiply each input feature
    /// - Determine how much each feature contributes to the prediction
    /// - Are learned during training to minimize prediction error
    /// 
    /// For example, in a house price prediction model:
    /// - A coefficient of 50,000 for bedrooms means each bedroom adds $50,000 to the predicted price
    /// - A coefficient of 100 for square feet means each square foot adds $100 to the predicted price
    /// 
    /// These coefficients make the model interpretable - you can see exactly how each feature affects the prediction.
    /// </para>
    /// </remarks>
    public Vector<T> Coefficients { get; private set; }

    /// <summary>Gets the fitted constant term of the linear regression model.</summary>
    public T Intercept { get; private set; }

    /// <summary>
    /// Cached feature importance to avoid recreating on every GetModelMetadata() call.
    /// </summary>
    private Dictionary<string, T>? _cachedFeatureImportance;

    /// <summary>
    /// The default loss function used by this model for gradient computation.
    /// </summary>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Initializes a new instance of the VectorModel class with the specified coefficients.
    /// </summary>
    /// <param name="coefficients">The vector of coefficients for the model.</param>
    /// <param name="lossFunction">Optional loss function to use for training. If null, uses Mean Squared Error (MSE) for regression.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new VectorModel instance with the specified coefficients. The coefficients vector
    /// determines the number of features the model expects and how it weights each feature when making predictions.
    /// This constructor is useful when creating a model with predetermined coefficients or when creating a new model
    /// as part of genetic algorithm operations.
    /// </para>
    /// <para><b>For Beginners:</b> This constructor creates a new linear model with the specified weights.
    ///
    /// When creating a VectorModel:
    /// - You provide a vector of coefficients (weights)
    /// - The length of this vector determines how many input features the model expects
    /// - The values determine how each feature affects the prediction
    ///
    /// This constructor is used when:
    /// - Creating a model with specific, known coefficients
    /// - Creating a model as part of a genetic algorithm
    /// - Copying or modifying an existing model
    ///
    /// For example: new VectorModel&lt;double>(new Vector&lt;double>([2.5, -1.3, 0.7]))
    /// creates a model that expects 3 features with the specified weights.
    /// </para>
    /// </remarks>
    public VectorModel(Vector<T> coefficients, ILossFunction<T>? lossFunction = null)
    {
        Guard.NotNull(coefficients);
        Coefficients = coefficients;
        Intercept = NumOps.Zero;
        _defaultLossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
    }

    /// <summary>
    /// Gets the default loss function used by this model for gradient computation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For VectorModel (linear regression), the default loss function is Mean Squared Error (MSE),
    /// which is the standard loss function for regression problems.
    /// </para>
    /// </remarks>
    public override ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <summary>
    /// Gets the number of features used by the model.
    /// </summary>
    /// <value>An integer representing the number of input features.</value>
    /// <remarks>
    /// <para>
    /// This property returns the number of features that the model uses, which is determined by the length of the 
    /// coefficients vector. Each coefficient corresponds to a feature in the input data, so the number of coefficients 
    /// equals the number of features the model expects when making predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you how many input variables the model uses.
    /// 
    /// The feature count:
    /// - Is equal to the length of the coefficients vector
    /// - Tells you how many input values the model expects
    /// - Must match the number of features in your input data
    /// 
    /// For example, if FeatureCount is 3, the model expects three input values
    /// for each prediction (like bedrooms, bathrooms, and square footage).
    /// 
    /// This property is useful when:
    /// - Checking if your input data has the right number of features
    /// - Understanding the complexity of the model
    /// - Preparing data for prediction
    /// </para>
    /// </remarks>
    public int FeatureCount => Coefficients.Length;

    /// <summary>
    /// Gets the complexity of the model.
    /// </summary>
    /// <value>An integer representing the model's complexity.</value>
    /// <remarks>
    /// <para>
    /// This property returns the number of non-zero coefficients in the model, which provides a simple
    /// measure of the model's complexity. Lower complexity can indicate a more generalizable model that's
    /// less likely to overfit.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you how complex the model is.
    /// 
    /// The complexity:
    /// - Is measured by counting how many non-zero coefficients the model uses
    /// - Lower complexity often means better generalization to new data
    /// - Higher complexity might mean the model is overfitting to training data
    /// 
    /// For example, if a model has coefficients [0.5, 0, 0, 2.0, 0.3], its complexity would be 3,
    /// since only three coefficients are non-zero and actually contribute to predictions.
    /// 
    /// This is useful for comparing different models and for regularization approaches
    /// that aim to reduce model complexity.
    /// </para>
    /// </remarks>
    public int Complexity => Engine.TensorCountNonzero(Tensor<T>.FromVector(Coefficients));

    /// <summary>
    /// Determines whether a specific feature is used by the model.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to check.</param>
    /// <returns>True if the feature has a non-zero coefficient, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// This method determines whether a specific feature is used by the model by checking if its corresponding coefficient 
    /// is non-zero. A zero coefficient means that the feature has no impact on the model's predictions, effectively 
    /// removing it from the model. This method is useful for feature selection and for understanding which features 
    /// the model considers important.
    /// </para>
    /// <para><b>For Beginners:</b> This method checks if a particular input variable actually affects the model's predictions.
    /// 
    /// The IsFeatureUsed method:
    /// - Checks if the coefficient for a specific feature is non-zero
    /// - Returns true if the feature affects predictions, false if it doesn't
    /// - Helps identify which features are actually important to the model
    /// 
    /// For example, if the coefficient for square footage is 0, then
    /// IsFeatureUsed(2) would return false (assuming square footage is the third feature).
    /// 
    /// This method is useful when:
    /// - Analyzing which features matter to the model
    /// - Simplifying the model by removing unused features
    /// - Understanding the model's behavior
    /// </para>
    /// </remarks>
    public override bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= FeatureCount)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex),
                $"Feature index must be between 0 and {FeatureCount - 1}");
        }

        return (_activeFeatures is null || Array.IndexOf(_activeFeatures, featureIndex) >= 0)
            && !NumOps.Equals(Coefficients[featureIndex], NumOps.Zero);
    }

    /// <summary>
    /// Computes gradients of the loss function with respect to model parameters WITHOUT updating parameters.
    /// </summary>
    /// <param name="input">The input data matrix.</param>
    /// <param name="target">The target/expected output vector.</param>
    /// <param name="lossFunction">The loss function to use. If null, uses the model's default loss function.</param>
    /// <returns>A vector containing gradients with respect to all model parameters (coefficients).</returns>
    /// <exception cref="ArgumentNullException">If input or target is null.</exception>
    /// <exception cref="ArgumentException">If input and target dimensions don't match.</exception>
    /// <remarks>
    /// <para>
    /// This method computes the gradient of the loss function with respect to the model's coefficients.
    /// For a linear model: y_pred = coefficients · x
    /// The gradient is computed as: ∂L/∂coefficients = X^T * ∂L/∂y_pred and ∂L/∂intercept = sum(∂L/∂y_pred),
    /// where ∂L/∂y_pred comes from the loss function and already carries its own 1/n averaging, so the result is
    /// the gradient of exactly the loss the loss function reports. The vector is ordered [coefficients..., intercept].
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This calculates how to adjust each coefficient to reduce the prediction error,
    /// but it doesn't actually change the coefficients. This is useful for:
    /// - Distributed training: average gradients from multiple machines before updating
    /// - Custom optimization: use advanced optimizers like Adam or RMSprop
    /// - Analysis: understand which coefficients need the most adjustment
    /// </para>
    /// </remarks>
    public override Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        if (target == null)
            throw new ArgumentNullException(nameof(target));
        if (input.Rows != target.Length)
            throw new ArgumentException($"Input rows ({input.Rows}) must match target length ({target.Length})");
        input = SelectInput(input);
        if (_activeFeatures is null && input.Columns != Coefficients.Length)
            throw new ArgumentException($"Input columns ({input.Columns}) must match coefficient count ({Coefficients.Length})");

        var loss = lossFunction ?? DefaultLossFunction;

        // Forward pass: compute predictions
        var predictions = PredictInternal(input);

        // Compute loss gradient w.r.t. predictions: ∂L/∂y_pred
        var predictionGradient = Tensor<T>.FromVector(loss.ComputeGradient(predictions, target));

        // ∂L/∂coefficients = X^T * ∂L/∂y_pred and ∂L/∂intercept = sum(∂L/∂y_pred). The loss gradient already
        // includes the loss's own 1/n (MeanSquaredErrorLoss returns 2 r / n), so dividing by input.Rows again
        // returned a gradient n times too small (issue #2976).
        //
        // For a type narrower than double (Half, float) the reduction runs in double and only the finished
        // gradient is converted back to T. Accumulating in T overflows Half partial sums (64 rows of 1024 * 0.625
        // already exceed 65504) and any rescaling by the row count needs n itself in T, which is +inf in Half from
        // 65,536 rows on (0 * inf = NaN). In double every per-row product of two finite T values and every partial
        // sum is exact enough and far inside the range, so only a gradient that is itself out of T's range
        // overflows, and small per-row gradients (2^-15) are never flushed to zero by an intermediate division.
        if (typeof(T) == typeof(Half) || typeof(T) == typeof(float))
        {
            var gradientWide = predictionGradient.Cast<double>();
            var inputWide = Tensor<T>.FromMatrix(input).Cast<double>();
            var weightWide = Engine.Reshape(
                Engine.TensorMatMul(
                    Engine.TensorTranspose(inputWide),
                    Engine.Reshape(gradientWide, new[] { input.Rows, 1 })),
                new[] { input.Columns });
            var interceptWide = new Tensor<double>(new[] { 1 });
            Engine.TensorFill(interceptWide, Engine.TensorSum(gradientWide));
            return GradientPerFeature(Engine.TensorConcatenate(new[] { weightWide, interceptWide }, 0).Cast<T>().ToVector());
        }

        var weightGradient = Engine.Reshape(
            Engine.TensorMatMul(
                Engine.TensorTranspose(Tensor<T>.FromMatrix(input)),
                Engine.Reshape(predictionGradient, new[] { input.Rows, 1 })),
            new[] { input.Columns });
        var interceptGradient = new Tensor<T>(new[] { 1 });
        Engine.TensorFill(interceptGradient, Engine.TensorSum(predictionGradient));
        return GradientPerFeature(Engine.TensorConcatenate(new[] { weightGradient, interceptGradient }, 0).ToVector());
    }

    /// <summary>
    /// The gradient in the layout of the parameters: a feature left out has gradient zero, so a step leaves it alone.
    /// </summary>
    private Vector<T> GradientPerFeature(Vector<T> gradient) => _activeFeatures is { } active
        ? Vector<T>.Concatenate(
            PerFeature(gradient.GetSubVector(0, active.Length)), gradient.GetSubVector(active.Length, 1))
        : gradient;

    /// <summary>
    /// Applies pre-computed gradients to update the model parameters (coefficients).
    /// </summary>
    /// <param name="gradients">The gradient vector to apply.</param>
    /// <param name="learningRate">The learning rate for the update.</param>
    /// <exception cref="ArgumentNullException">If gradients is null.</exception>
    /// <exception cref="ArgumentException">If gradient vector length doesn't match coefficient count.</exception>
    /// <remarks>
    /// <para>
    /// Updates coefficients using: coefficients = coefficients - learningRate * gradients
    /// </para>
    /// <para><b>For Beginners:</b>
    /// After computing gradients (seeing which direction to adjust each coefficient),
    /// this method actually adjusts them. The learning rate controls how big of an adjustment to make.
    ///
    /// In distributed training, this applies the averaged gradients from multiple machines
    /// to ensure all machines keep their models synchronized.
    /// </para>
    /// </remarks>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (gradients == null)
            throw new ArgumentNullException(nameof(gradients));
        if (gradients.Length != Coefficients.Length + 1)
        {
            throw new ArgumentException(
                $"Gradient vector length ({gradients.Length}) must match coefficient count plus intercept ({Coefficients.Length + 1})",
                nameof(gradients));
        }

        // Apply gradient descent: coefficients = coefficients - learningRate * gradients. The coefficient vector is
        // updated in place because the model (and any caller holding it) owns that instance.
        var gradientTensor = Tensor<T>.FromVector(gradients);
        var weightGradient = Engine.TensorSlice(gradientTensor, new[] { 0 }, new[] { Coefficients.Length });
        var updated = Engine.TensorSubtract(
            Tensor<T>.FromVector(Coefficients), Engine.TensorMultiplyScalar(weightGradient, learningRate));
        updated.ToVector().AsSpan().CopyTo(Coefficients.AsWritableSpan());
        Intercept = NumOps.Subtract(
            Intercept, NumOps.Multiply(learningRate, gradients[Coefficients.Length]));
        MarkFitted();

        // Invalidate cached feature importance since coefficients changed
        _cachedFeatureImportance = null;
    }

    /// <summary>
    /// Evaluates the model for a given input vector.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>The model's prediction for the input.</returns>
    /// <exception cref="ArgumentException">Thrown when the input vector length doesn't match the coefficients length.</exception>
    /// <remarks>
    /// <para>
    /// This method evaluates the model for a given input vector by computing the dot product of the input and the 
    /// coefficients. This is the core prediction function of the linear model, where each feature value is multiplied 
    /// by its corresponding coefficient and the results are summed to produce the final prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates the model's prediction for a single input.
    /// 
    /// The Evaluate method:
    /// - Takes a vector of input values
    /// - Multiplies each input by its corresponding coefficient
    /// - Adds up all these products to get the final prediction
    /// - Throws an error if the input has the wrong number of features
    /// 
    /// This is the core of how a linear model works - it's just a weighted sum:
    /// prediction = (input1 × coefficient1) + (input2 × coefficient2) + ...
    ///
    /// For example, with coefficients [50000, 100, 20000] and input [3, 1500, 2],
    /// the prediction would be: 3×50000 + 1500×100 + 2×20000 = 350,000
    /// </para>
    /// </remarks>
    public T Evaluate(Vector<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        EnsureFitIsCurrent();
        input = InputFeatureSelection.Cut(input, _activeFeatures, FeatureCount);
        if (_activeFeatures is null && input.Length != Coefficients.Length)
        {
            throw new ArgumentException($"Input vector length ({input.Length}) must match coefficients length ({Coefficients.Length}).", nameof(input));
        }

        return NumOps.Add(Engine.DotProduct(ActiveCoefficients, input), Intercept);
    }

    /// <summary>
    /// Trains the model on the provided data using linear regression.
    /// </summary>
    /// <param name="X">The feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <exception cref="ArgumentNullException">Thrown when X or y is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the dimensions of X and y don't match or when X has the wrong number of columns.</exception>
    /// <remarks>
    /// <para>
    /// This method trains the model on the provided data using linear regression with the normal equation: 
    /// (X^T * X)^-1 * X^T * y. This approach finds the coefficients that minimize the sum of squared errors between the 
    /// model's predictions and the actual target values. The method updates the model's coefficients in place. Note that 
    /// this implementation requires that X^T * X is invertible, which may not be the case if there are linearly dependent 
    /// features or if there are more features than data points.
    /// </para>
    /// <para><b>For Beginners:</b> This method learns the best coefficients from your training data.
    /// 
    /// The Train method:
    /// - Takes a matrix of input features (X) and a vector of target values (y)
    /// - Uses linear regression to find the best coefficients
    /// - Updates the model's coefficients to minimize prediction error
    /// 
    /// It uses the "normal equation" approach to linear regression:
    /// - Calculates (X^T * X)^-1 * X^T * y to find optimal coefficients
    /// - This minimizes the sum of squared errors between predictions and actual values
    /// 
    /// For example, given house features (size, bedrooms, etc.) and prices,
    /// it would find the coefficients that best predict price from features.
    /// 
    /// Note: This approach requires that X^T * X is invertible, which may not be
    /// the case if features are linearly dependent or if there are more features
    /// than data points.
    /// </para>
    /// </remarks>
    private void TrainInternal(Matrix<T> X, Vector<T> y)
    {
        if (X == null)
        {
            throw new ArgumentNullException(nameof(X));
        }

        if (y == null)
        {
            throw new ArgumentNullException(nameof(y));
        }

        if (X.Rows != y.Length)
        {
            throw new ArgumentException($"Number of rows in X ({X.Rows}) must match the length of y ({y.Length}).");
        }

        X = SelectInput(X);
        if (_activeFeatures is null && X.Columns != FeatureCount)
        {
            throw new ArgumentException($"Number of columns in X ({X.Columns}) must match the FeatureCount ({FeatureCount}).");
        }

        try
        {
            // Bishop's linear-regression model includes a constant basis function. Solve the slopes on
            // centered data, then recover the intercept from the feature and target means. Besides being
            // algebraically equivalent to augmenting X with a column of ones, centering keeps a uniform
            // target translation entirely in the intercept and improves the normal equation's conditioning.
            var shape = new[] { X.Rows, X.Columns };
            var features = Tensor<T>.FromMatrix(X);
            var targets = Tensor<T>.FromVector(y);
            // Means divide by the count before summing, so the sums cannot overflow in low precision (65504 in Half).
            T sampleCount = NumOps.FromDouble(X.Rows);
            var featureMeans = Engine.ReduceSum(Engine.TensorDivideScalar(features, sampleCount), new[] { 0 }, true);
            T targetMean = Engine.TensorSum(Engine.TensorDivideScalar(targets, sampleCount));

            var centeredX = Engine.TensorSubtract(features, Engine.TensorBroadcastTo(featureMeans, shape)).ToMatrix();
            var centeredY = Engine.TensorSubtractScalar(targets, targetMean).ToVector();

            Matrix<T> XTranspose = centeredX.Transpose();
            Matrix<T> XTX = XTranspose * centeredX;

            // Normal equations are fast for a full-rank system. When rank deficient, use a
            // scale-aware truncated SVD of X itself. Unlike an absolute ridge on X^T·X, this is
            // invariant to feature scale and returns the actual Moore-Penrose minimum-norm fit.
            Vector<T> newCoefficients;
            if (XTX.IsInvertible())
            {
                Matrix<T> XTXInverse = XTX.Inverse();
                Matrix<T> XTY = XTranspose * Matrix<T>.FromVector(centeredY);
                newCoefficients = (XTXInverse * XTY).GetColumn(0);
            }
            else
            {
                newCoefficients = SolveMinimumNorm(centeredX, centeredY);
            }

            // Update the coefficients in place, then intercept = mean(y) - mean(X) · coefficients.
            PerFeature(newCoefficients).AsSpan().Slice(0, FeatureCount).CopyTo(Coefficients.AsWritableSpan());
            var means = Engine.Reshape(featureMeans, new[] { X.Columns });
            var slopes = Engine.TensorSlice(Tensor<T>.FromVector(newCoefficients), new[] { 0 }, new[] { X.Columns });
            Intercept = NumOps.Subtract(targetMean, Engine.TensorSum(Engine.TensorMultiply(means, slopes)));

            // Invalidate cached feature importance
            _cachedFeatureImportance = null;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException("Failed to train the model using linear regression. Consider adding regularization or using a different training method.", ex);
        }
    }

    private Vector<T> SolveMinimumNorm(Matrix<T> matrix, Vector<T> target)
    {
        var svd = new SvdDecomposition<T>(matrix);
        var singular = Tensor<T>.FromVector(svd.S);
        int rank = svd.S.Length;
        if (rank == 0)
        {
            return new Vector<T>(matrix.Columns);
        }

        T sigmaMax = NumOps.Zero;
        T largest = Engine.TensorMaxValue(singular);
        if (NumOps.GreaterThan(largest, sigmaMax))
        {
            sigmaMax = largest;
        }

        double relativeTolerance = Math.Max(PseudoInverseTolerance, MatrixExtensions.MachineEpsilon<T>());
        T tolerance = NumOps.Multiply(
            NumOps.FromDouble(Math.Max(matrix.Rows, matrix.Columns) * relativeTolerance),
            sigmaMax);

        // x = sum over kept singular triplets of (u_i · y / s_i) v_i, i.e. V_k diag(1 / s_k) U_k^T y, where a
        // singular value is kept only when it exceeds the tolerance.
        var u = Engine.TensorSlice(Tensor<T>.FromMatrix(svd.U), new[] { 0, 0 }, new[] { svd.U.Rows, rank });
        var vt = Engine.TensorSlice(Tensor<T>.FromMatrix(svd.Vt), new[] { 0, 0 }, new[] { rank, svd.Vt.Columns });
        var projections = Engine.Reshape(
            Engine.TensorMatMul(Engine.TensorTranspose(u), Engine.Reshape(Tensor<T>.FromVector(target), new[] { target.Length, 1 })),
            new[] { rank });
        var kept = Engine.TensorGreaterThan(singular, tolerance);
        var safeSingular = Engine.TensorWhere(kept, singular, Engine.TensorOnesLike(singular));
        var components = Engine.TensorWhere(kept, Engine.TensorDivide(projections, safeSingular), Engine.TensorZerosLike(singular));
        var solution = Engine.TensorMatMul(Engine.Reshape(components, new[] { 1, rank }), vt);
        return Engine.Reshape(solution, new[] { svd.Vt.Columns }).ToVector();
    }

    /// <summary>
    /// Predicts the outputs for multiple input rows in a matrix.
    /// </summary>
    /// <param name="input">The input matrix.</param>
    /// <returns>A vector of predictions, one for each row in the input matrix.</returns>
    /// <exception cref="ArgumentNullException">Thrown when input is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the input matrix has the wrong number of columns.</exception>
    /// <remarks>
    /// <para>
    /// This method predicts the outputs for multiple input rows in a matrix by evaluating the model for each row. It returns 
    /// a vector of predictions, one for each row in the input matrix. This is more efficient than calling Evaluate separately 
    /// for each input row, especially for large numbers of predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes predictions for multiple inputs at once.
    /// 
    /// The Predict method:
    /// - Takes a matrix where each row is a set of input features
    /// - Returns a vector with one prediction for each row
    /// - Calls Evaluate for each row internally
    /// 
    /// This is more efficient than calling Evaluate separately for each input,
    /// especially when making many predictions.
    /// 
    /// For example, if predicting house prices, you could pass a matrix with
    /// 100 houses (rows) and get back a vector with 100 price predictions.
    /// 
    /// This method throws an error if the input has the wrong number of features.
    /// </para>
    /// </remarks>
    private Vector<T> PredictInternal(Matrix<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        input = SelectInput(input);
        if (_activeFeatures is null && input.Columns != FeatureCount)
        {
            throw new ArgumentException($"Input matrix has {input.Columns} columns, but the model expects {FeatureCount} features.", nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // prediction = X · coefficients + intercept, for every row at once.
        var weights = Engine.Reshape(Tensor<T>.FromVector(ActiveCoefficients), new[] { input.Columns, 1 });
        var predictions = Engine.Reshape(Engine.TensorMatMul(Tensor<T>.FromMatrix(input), weights), new[] { input.Rows });
        return Engine.TensorAddScalar(predictions, Intercept).ToVector();
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, feature count, complexity, and additional 
    /// information about the coefficients. The metadata includes the model type (Vector), the number of features, the 
    /// complexity (which for a vector model is the number of features), a description, and additional information such as 
    /// the norm of the coefficients, the number of non-zero coefficients, and the mean, maximum, and minimum coefficient 
    /// values. This metadata is useful for model selection, analysis, and visualization.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns detailed information about the model.
    /// 
    /// The GetModelMetadata method:
    /// - Creates a ModelMetadata object with information about the model
    /// - Includes basic properties like model type, feature count, and complexity
    /// - Adds additional statistics about the coefficients
    /// 
    /// The additional information includes:
    /// - CoefficientNorm: A measure of the magnitude of all coefficients
    /// - NonZeroCoefficients: How many features are actually used (have non-zero weights)
    /// - MeanCoefficient: The average coefficient value
    /// - MaxCoefficient: The largest coefficient value
    /// - MinCoefficient: The smallest coefficient value
    /// 
    /// This information is useful for:
    /// - Analyzing the model's characteristics
    /// - Comparing different models
    /// - Visualizing or reporting on the model
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        if (Coefficients.Length == 0)
        {
            throw new InvalidOperationException(
                "Cannot compute model metadata: Coefficients vector is empty.");
        }

        T norm = Coefficients.Norm();
        T mean = Coefficients.Mean();
        T max = Coefficients.Max();
        T min = Coefficients.Min();

        int nonZeroCount = Engine.TensorCountNonzero(Tensor<T>.FromVector(Coefficients));

        return new ModelMetadata<T>
        {
            FeatureCount = FeatureCount,
            Complexity = nonZeroCount,
            Description = $"Vector model with {FeatureCount} features ({nonZeroCount} active)",
            FeatureImportance = GetFeatureImportance(),
            AdditionalInfo = new Dictionary<string, object>
            {
                { "CoefficientNorm", (object?)norm ?? (object)0.0 },
                { "NonZeroCoefficients", nonZeroCount },
                { "MeanCoefficient", (object?)mean ?? (object)0.0 },
                { "MaxCoefficient", (object?)max ?? (object)0.0 },
                { "MinCoefficient", (object?)min ?? (object)0.0 }
            }
        };
    }

    /// <summary>
    /// Saves the model to a file.
    /// </summary>
    /// <param name="filePath">The path where the model will be saved.</param>
    /// <exception cref="ArgumentNullException">Thrown when filePath is null.</exception>
    /// <remarks>
    /// <para>
    /// This method saves the model to a file by serializing it to a byte array and writing it to disk.
    /// The model can later be loaded using the LoadModel method.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves the model to a file so you can use it later.
    ///
    /// To use this method:
    /// - Provide a file path where the model should be saved
    /// - The model will be serialized and written to disk
    /// - You can load it later with LoadModel
    ///
    /// For example: model.SaveModel("my_model.bin");
    /// </para>
    /// </remarks>
    public override void SaveModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeSave();

        if (filePath == null)
        {
            throw new ArgumentNullException(nameof(filePath));
        }

        try
        {
            File.WriteAllBytes(filePath, Serialize());
        }
        catch (UnauthorizedAccessException ex)
        {
            throw new InvalidOperationException($"Access denied when saving model to '{filePath}'. Check file permissions.", ex);
        }
        catch (DirectoryNotFoundException ex)
        {
            throw new InvalidOperationException($"Directory not found when saving model to '{filePath}'. Ensure the directory exists.", ex);
        }
        catch (IOException ex)
        {
            throw new InvalidOperationException($"IO error occurred while saving model to '{filePath}'. The file may be in use or the disk may be full.", ex);
        }
        catch (Exception ex) when (!(ex is ArgumentNullException || ex is InvalidOperationException))
        {
            throw new InvalidOperationException($"Unexpected error saving model to '{filePath}'.", ex);
        }
    }

    /// <summary>
    /// Loads a model from a file into the current instance.
    /// </summary>
    /// <param name="filePath">The path of the file containing the serialized model.</param>
    /// <exception cref="ArgumentNullException">Thrown when filePath is null.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <remarks>
    /// <para>
    /// This method loads a model from a file by reading the byte array and deserializing it.
    /// The model must have been saved using the SaveModel method.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a saved model from a file.
    ///
    /// To use this method:
    /// - Provide the file path where the model was saved
    /// - The model will be loaded and replace the current model's coefficients
    /// - The file must have been created with SaveModel
    ///
    /// For example: model.LoadModel("my_model.bin");
    /// </para>
    /// </remarks>
    public override void LoadModel(string filePath)
    {
        Helpers.ModelPersistenceGuard.EnforceBeforeLoad();

        if (filePath == null)
        {
            throw new ArgumentNullException(nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);
        }

        try
        {
            byte[] data = File.ReadAllBytes(filePath);
            Deserialize(data);
        }
        catch (UnauthorizedAccessException ex)
        {
            throw new InvalidOperationException($"Access denied when loading model from '{filePath}'. Check file permissions.", ex);
        }
        catch (IOException ex)
        {
            throw new InvalidOperationException($"IO error occurred while loading model from '{filePath}'. The file may be in use or corrupted.", ex);
        }
        catch (ArgumentException ex)
        {
            throw new InvalidOperationException($"Invalid model file format at '{filePath}'. The file may be corrupted or not a valid VectorModel.", ex);
        }
        catch (Exception ex) when (!(ex is ArgumentNullException || ex is FileNotFoundException || ex is InvalidOperationException))
        {
            throw new InvalidOperationException($"Unexpected error loading model from '{filePath}'.", ex);
        }
    }

    /// <summary>
    /// Trains the model on the provided generic input and expected output.
    /// </summary>
    /// <param name="input">The input data, which must be a Matrix of type T.</param>
    /// <param name="expectedOutput">The expected output, which must be a Vector of type T.</param>
    /// <exception cref="ArgumentNullException">Thrown when input or expectedOutput is null.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the input or output types are incompatible with the model.</exception>
    /// <remarks>
    /// <para>
    /// This method implements the IModel interface's Train method by delegating to the internal Train method.
    /// It validates the input and output types before proceeding with training.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model using your data.
    /// 
    /// When using this method:
    /// - You provide a matrix of input features and a vector of expected outputs
    /// - The model learns to predict the outputs from the inputs
    /// - It finds the weights (coefficients) that work best for your data
    /// 
    /// This is the main method you'll use to train the model on your dataset.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (expectedOutput == null)
        {
            throw new ArgumentNullException(nameof(expectedOutput));
        }

        TrainInternal(input, expectedOutput);
        MarkFitted();
    }

    /// <summary>
    /// Predicts outputs for the provided input.
    /// </summary>
    /// <param name="input">The input data to make predictions for.</param>
    /// <returns>A vector of predictions.</returns>
    /// <exception cref="ArgumentNullException">Thrown when input is null.</exception>
    /// <exception cref="ArgumentException">Thrown when input has the wrong number of columns.</exception>
    /// <remarks>
    /// <para>
    /// This method implements the IModel interface's Predict method by delegating to the internal Predict method.
    /// It accepts a matrix where each row is a separate data point and returns a vector of predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes predictions using your input data.
    /// 
    /// When using this method:
    /// - You provide a matrix where each row is a separate data point
    /// - Each row has the same features you trained the model with
    /// - The model returns one prediction for each row
    /// 
    /// This is the main method you'll use to make predictions once your model is trained.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        EnsureFitIsCurrent();
        return PredictInternal(input);
    }

    /// <summary>
    /// Updates the model with new parameter values.
    /// </summary>
    /// <param name="parameters">The new parameter values to use.</param>
    /// <returns>A new model with the updated parameters.</returns>
    /// <exception cref="ArgumentNullException">Thrown when parameters is null.</exception>
    /// <exception cref="ArgumentException">Thrown when parameters has a different length than the model's coefficients.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a new model with the provided parameter values. For a vector model, the parameters are
    /// simply the coefficients, so this creates a new model with new coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a new model with different weights.
    /// 
    /// The WithParameters method:
    /// - Takes a vector of new weights (parameters)
    /// - Creates a new model using these weights
    /// - Returns the new model without modifying the original
    /// 
    /// This is useful for:
    /// - Testing different sets of weights
    /// - Implementing optimization algorithms
    /// - Creating variations of a model
    /// 
    /// For example, you might try different weight values to see which ones
    /// give the best predictions or modify weights to simplify the model.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        if (parameters == null)
        {
            throw new ArgumentNullException(nameof(parameters));
        }

        // The registered parameter vector is [coefficients..., intercept]. Preserve the historical
        // coefficients-only form for callers that deliberately resize a genetic candidate.
        if (parameters.Length == FeatureCount + 1)
        {
            var coefficients = new Vector<T>(FeatureCount);
            parameters.AsSpan().Slice(0, FeatureCount).CopyTo(coefficients.AsWritableSpan());

            return new VectorModel<T>(coefficients)
            {
                Intercept = parameters[FeatureCount],
                _activeFeatures = (int[]?)_activeFeatures?.Clone(),
                _isFitted = _isFitted
            };
        }

        return new VectorModel<T>(parameters)
        {
            _activeFeatures = parameters.Length == FeatureCount ? (int[]?)_activeFeatures?.Clone() : null
        };
    }

    /// <summary>
    /// Gets the indices of all features used by this model.
    /// </summary>
    /// <returns>A collection of feature indices for features with non-zero coefficients.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the indices of all features that have non-zero coefficients. These are the features
    /// that actually contribute to the model's predictions. Features with zero coefficients have no effect on
    /// the output.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you which input features actually matter to the model.
    /// 
    /// It returns:
    /// - The positions (indices) of all features with non-zero weights
    /// - Only the features that actually affect the prediction
    /// 
    /// For example, if your model has coefficients [0.5, 0, 0, 2.0, 0.3],
    /// this method would return [0, 3, 4], since only those positions have non-zero values.
    /// 
    /// This is useful for:
    /// - Understanding which features the model considers important
    /// - Feature selection (identifying which features to keep)
    /// - Simplifying the model by focusing only on important features
    /// </para>
    /// </remarks>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        // Evaluated on enumeration, like the former iterator, so it reflects the coefficients at that moment.
        foreach (int index in NonZeroCoefficientIndices())
        {
            yield return index;
        }
    }

    /// <summary>Indices of the non-zero coefficients, in ascending order.</summary>
    private int[] NonZeroCoefficientIndices()
    {
        if (Coefficients.Length == 0)
        {
            return Array.Empty<int>();
        }

        int[] nonZero = Engine.TensorNonzero(Tensor<T>.FromVector(Coefficients)).ToArray();
        return _activeFeatures is { } active ? nonZero.Where(feature => Array.IndexOf(active, feature) >= 0).ToArray() : nonZero;
    }

    /// <summary>
    /// Restricts the model to some of its features: training and prediction then ignore the other columns.
    /// </summary>
    /// <param name="featureIndices">Column numbers, starting at 0: at least one, and none twice.</param>
    /// <remarks>
    /// <para>
    /// <see cref="Coefficients"/> keeps one value per feature, and those of the features left out are 0. A different
    /// selection discards the fit of a trained model, so train it again before predicting. Coefficients that you gave to a
    /// model that was never trained are kept for the selected features. Methods accept data with all columns, or with just
    /// the selected ones in this order. Full-width selections require the original order. The selection is saved
    /// and copied with the model.
    /// </para>
    /// </remarks>
    public override void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
        => SelectFeatures(featureIndices, retainParameters: false);

    // A parameter-search optimizer owns the current candidate and skips fitting during evaluation.
    internal void SelectFeatures(IEnumerable<int> featureIndices, bool retainParameters)
    {
        int[] selection = InputFeatureSelection.Validate(featureIndices, FeatureCount);
        if (InputFeatureSelection.IsCurrent(selection, _activeFeatures, FeatureCount)) return;
        _activeFeatures = FeatureCount > 0 && selection.Length == FeatureCount ? null : selection;

        if (_isFitted && !retainParameters)
        {
            // The coefficients were fitted together, so the rest would predict wrongly without the dropped ones.
            Coefficients = new Vector<T>(FeatureCount);
            Intercept = NumOps.Zero;
            _isFitted = false;
            _fitDiscarded = true;
        }
        else if (FeatureCount > 0)
        {
            var kept = new Vector<T>(InputFeatureSelection.Spread(
                Coefficients.GetElements(selection).ToArray(), selection, FeatureCount));
            kept.AsSpan().CopyTo(Coefficients.AsWritableSpan());
        }

        // Invalidate cached feature importance
        _cachedFeatureImportance = null;
    }

    /// <summary>
    /// Gets the feature importance scores.
    /// </summary>
    /// <returns>A dictionary mapping feature names to importance scores.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the feature importance scores for the model. For a VectorModel,
    /// the importance is based on the absolute value of each coefficient, as larger absolute
    /// values have a greater impact on predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method shows which features matter most to the model.
    ///
    /// For a linear model:
    /// - Features with larger coefficients (positive or negative) are more important
    /// - The importance is the absolute value of each coefficient
    /// - Features are named "Feature_0", "Feature_1", etc.
    ///
    /// This is useful for:
    /// - Understanding which features drive predictions
    /// - Feature selection (identifying which features to keep)
    /// - Model interpretation and explanation
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        if (_cachedFeatureImportance != null)
        {
            return new Dictionary<string, T>(_cachedFeatureImportance);
        }

        // Importance of a linear model's feature is the magnitude of its coefficient.
        T[] magnitudes = Coefficients.Length == 0
            ? Array.Empty<T>()
            : Engine.TensorAbs(Tensor<T>.FromVector(Coefficients)).ToArray();
        var importance = magnitudes
            .Select((magnitude, i) => new KeyValuePair<string, T>($"Feature_{i}", magnitude))
            .ToDictionary(pair => pair.Key, pair => pair.Value);
        _cachedFeatureImportance = importance;
        return new Dictionary<string, T>(importance);
    }

    #region IInterpretableModel Implementation

    // Suppress CS0618 (obsolete) warnings for legacy interface implementations that call deprecated helper overloads.
    // The interface methods maintain backwards compatibility while the helper exposes new overloads with required background data.
#pragma warning disable CS0618

    protected readonly HashSet<InterpretationMethod> _enabledMethods = new();
    [AiDotNet.Attributes.TrainableParameter]
    protected Vector<int>? _sensitiveFeatures;
    protected readonly List<FairnessMetric> _fairnessMetrics = new();
    [ExternalState]
    protected IFullModel<T, Matrix<T>, Vector<T>>? _baseModel;

    /// <summary>
    /// Gets the global feature importance across all predictions.
    /// </summary>
    public virtual async Task<Dictionary<int, T>> GetGlobalFeatureImportanceAsync()
    {
        return await InterpretableModelHelper.GetGlobalFeatureImportanceAsync(this, _enabledMethods).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets the local feature importance for a specific input.
    /// </summary>
    public virtual async Task<Dictionary<int, T>> GetLocalFeatureImportanceAsync(Matrix<T> input)
    {
        return await InterpretableModelHelper.GetLocalFeatureImportanceAsync(this, _enabledMethods, ConversionsHelper.ConvertToTensor<T>(input)).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets SHAP values for the given inputs.
    /// </summary>
    public virtual async Task<Matrix<T>> GetShapValuesAsync(Matrix<T> inputs)
    {
        return await InterpretableModelHelper.GetShapValuesAsync(this, _enabledMethods, ConversionsHelper.ConvertToTensor<T>(inputs)).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets LIME explanation for a specific input.
    /// </summary>
    public virtual async Task<LimeExplanation<T>> GetLimeExplanationAsync(Matrix<T> input, int numFeatures = 10)
    {
        return await InterpretableModelHelper.GetLimeExplanationAsync(this, _enabledMethods, ConversionsHelper.ConvertToTensor<T>(input), numFeatures).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets partial dependence data for specified features.
    /// </summary>
    public virtual async Task<PartialDependenceData<T>> GetPartialDependenceAsync(Vector<int> featureIndices, int gridResolution = 20)
    {
        await Task.CompletedTask.ConfigureAwait(false); // Satisfy async method signature

        if (featureIndices == null)
        {
            throw new ArgumentNullException(nameof(featureIndices));
        }

        if (featureIndices.Length == 0)
        {
            throw new ArgumentException("Feature indices cannot be empty.", nameof(featureIndices));
        }

        if (gridResolution <= 0)
        {
            throw new ArgumentException("Grid resolution must be greater than zero.", nameof(gridResolution));
        }

        // Validate feature indices
        int[] features = featureIndices.ToArray();
        foreach (int feature in features)
        {
            if (feature < 0 || feature >= FeatureCount)
            {
                throw new ArgumentOutOfRangeException(nameof(featureIndices),
                    $"Feature index {feature} is out of range. Must be between 0 and {FeatureCount - 1}.");
            }
        }

        // For a linear model (VectorModel), partial dependence is simply the coefficient
        // times the grid values for each feature, since the model is additive.
        // PD(x_j) = coefficient_j * x_j (for a linear model with no intercept)
        //
        // Each feature's grid spans [-1, 1] (no training data is retained); a one-point grid is its start, -1.
        // The engine's linspace needs at least two points, so the one-point grid is built directly.
        Tensor<T> grid;
        if (gridResolution == 1)
        {
            grid = new Tensor<T>(new[] { 1 });
            Engine.TensorFill(grid, NumOps.FromDouble(-1.0));
        }
        else
        {
            grid = Engine.TensorLinspace(NumOps.FromDouble(-1.0), NumOps.FromDouble(1.0), gridResolution);
        }
        var gridValues = new Dictionary<int, Vector<T>>();
        foreach (int feature in features)
        {
            gridValues[feature] = grid.ToVector();
        }

        // Every combination of grid points, the last feature varying fastest; the PD value of a combination is
        // sum_i coefficient_{feature_i} * x_i.
        var featureTensor = new Tensor<int>(features, new[] { features.Length });
        var coefficients = Engine.TensorTake(Tensor<T>.FromVector(Coefficients), featureTensor);
        var combinations = features.Length == 1
            ? Engine.Reshape(grid, new[] { gridResolution, 1 })
            : Engine.TensorCartesianProd(Enumerable.Repeat(grid, features.Length).ToArray());
        int totalPoints = combinations.Shape[0];
        var pdValues = Engine.TensorMatMul(combinations, Engine.Reshape(coefficients, new[] { features.Length, 1 }));

        // Create the result matrix: a single row of PD values.
        Matrix<T> pdMatrix = Engine.Reshape(pdValues, new[] { 1, totalPoints }).ToMatrix();

        return new PartialDependenceData<T>
        {
            FeatureIndices = featureIndices,
            GridValues = gridValues,
            PartialDependenceValues = pdMatrix,
            GridResolution = gridResolution,
            IceCurves = new List<Matrix<T>>()
        };
    }

    /// <summary>
    /// Gets counterfactual explanation for a given input and desired output.
    /// </summary>
    public virtual async Task<CounterfactualExplanation<T>> GetCounterfactualAsync(Matrix<T> input, Vector<T> desiredOutput, int maxChanges = 5)
    {
        return await InterpretableModelHelper.GetCounterfactualAsync(this, _enabledMethods, ConversionsHelper.ConvertToTensor<T>(input), ConversionsHelper.ConvertToTensor<T>(desiredOutput), maxChanges).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets model-specific interpretability information.
    /// </summary>
    public virtual async Task<Dictionary<string, object>> GetModelSpecificInterpretabilityAsync()
    {
        return await InterpretableModelHelper.GetModelSpecificInterpretabilityAsync(this).ConfigureAwait(false);
    }

    /// <summary>
    /// Generates a text explanation for a prediction.
    /// </summary>
    public virtual async Task<string> GenerateTextExplanationAsync(Matrix<T> input, Vector<T> prediction)
    {
        return await InterpretableModelHelper.GenerateTextExplanationAsync(this, ConversionsHelper.ConvertToTensor<T>(input), ConversionsHelper.ConvertToTensor<T>(prediction)).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets feature interaction effects between two features.
    /// </summary>
    public virtual async Task<T> GetFeatureInteractionAsync(int feature1Index, int feature2Index)
    {
        return await InterpretableModelHelper.GetFeatureInteractionAsync(this, _enabledMethods, feature1Index, feature2Index).ConfigureAwait(false);
    }

    /// <summary>
    /// Validates fairness metrics for the given inputs.
    /// </summary>
    public virtual async Task<FairnessMetrics<T>> ValidateFairnessAsync(Matrix<T> inputs, int sensitiveFeatureIndex)
    {
        return await InterpretableModelHelper.ValidateFairnessAsync(this, ConversionsHelper.ConvertToTensor<T>(inputs), sensitiveFeatureIndex, _fairnessMetrics).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets anchor explanation for a given input.
    /// </summary>
    public virtual async Task<AnchorExplanation<T>> GetAnchorExplanationAsync(Matrix<T> input, T threshold)
    {
        return await InterpretableModelHelper.GetAnchorExplanationAsync(this, _enabledMethods, ConversionsHelper.ConvertToTensor<T>(input), threshold).ConfigureAwait(false);
    }

    // IInterpretableModel<T> interface implementations with Tensor<T> parameters

    /// <summary>
    /// Gets the local feature importance for a specific input (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<Dictionary<int, T>> GetLocalFeatureImportanceAsync(Tensor<T> input)
    {
        return InterpretableModelHelper.GetLocalFeatureImportanceAsync<T>(this, _enabledMethods, input);
    }

    /// <summary>
    /// Gets SHAP values for the given inputs (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<Matrix<T>> GetShapValuesAsync(Tensor<T> inputs)
    {
        return InterpretableModelHelper.GetShapValuesAsync(this, _enabledMethods, inputs);
    }

    /// <summary>
    /// Gets LIME explanation for a specific input (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<LimeExplanation<T>> GetLimeExplanationAsync(Tensor<T> input, int numFeatures = 10)
    {
        return InterpretableModelHelper.GetLimeExplanationAsync<T>(this, _enabledMethods, input, numFeatures);
    }

    /// <summary>
    /// Gets counterfactual explanation for a given input and desired output (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<CounterfactualExplanation<T>> GetCounterfactualAsync(Tensor<T> input, Tensor<T> desiredOutput, int maxChanges = 5)
    {
        return InterpretableModelHelper.GetCounterfactualAsync<T>(this, _enabledMethods, input, desiredOutput, maxChanges);
    }

    /// <summary>
    /// Generates a text explanation for a prediction (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<string> GenerateTextExplanationAsync(Tensor<T> input, Tensor<T> prediction)
    {
        return InterpretableModelHelper.GenerateTextExplanationAsync<T>(this, input, prediction);
    }

    /// <summary>
    /// Validates fairness metrics for the given inputs (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<FairnessMetrics<T>> ValidateFairnessAsync(Tensor<T> inputs, int sensitiveFeatureIndex)
    {
        return InterpretableModelHelper.ValidateFairnessAsync<T>(this, inputs, sensitiveFeatureIndex, _fairnessMetrics);
    }

    /// <summary>
    /// Gets anchor explanation for a given input (IInterpretableModel implementation).
    /// </summary>
    public virtual Task<AnchorExplanation<T>> GetAnchorExplanationAsync(Tensor<T> input, T threshold)
    {
        return InterpretableModelHelper.GetAnchorExplanationAsync(this, _enabledMethods, input, threshold);
    }

    /// <summary>
    /// Sets the base model for interpretability analysis (IInterpretableModel implementation).
    /// </summary>
    public virtual void SetBaseModel<TInput, TOutput>(IFullModel<T, TInput, TOutput> model)
    {
        _baseModel = model as IFullModel<T, Matrix<T>, Vector<T>> ?? throw new ArgumentException("Base model must be compatible with Matrix<T> input and Vector<T> output.", nameof(model));
    }

    /// <summary>
    /// Sets the base model for interpretability analysis.
    /// </summary>
    public virtual void SetBaseModel(IFullModel<T, Matrix<T>, Vector<T>> model)
    {
        Guard.NotNull(model);
        _baseModel = model;
    }

    /// <summary>
    /// Enables specific interpretation methods.
    /// </summary>
    public virtual void EnableMethod(params InterpretationMethod[] methods)
    {
        foreach (var method in methods)
        {
            _enabledMethods.Add(method);
        }
    }

    /// <summary>
    /// Configures fairness evaluation settings.
    /// </summary>
    public virtual void ConfigureFairness(Vector<int> sensitiveFeatures, params FairnessMetric[] fairnessMetrics)
    {
        Guard.NotNull(sensitiveFeatures);
        _sensitiveFeatures = sensitiveFeatures;
        _fairnessMetrics.Clear();
        _fairnessMetrics.AddRange(fairnessMetrics);
    }

    /// <summary>
    /// Gets Integrated Gradients attributions for a prediction.
    /// </summary>
    /// <param name="input">The input tensor to explain.</param>
    /// <param name="baseline">The baseline input (defaults to zeros if null).</param>
    /// <param name="numSteps">Number of integration steps (default: 50).</param>
    /// <returns>Integrated Gradients explanation with feature attributions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Integrated Gradients is primarily designed for neural networks.
    /// For linear models like VectorModel, it provides similar results to SHAP but with
    /// a different theoretical foundation.
    /// </para>
    /// </remarks>
    public virtual Task<IntegratedGradientsExplanation<T>> GetIntegratedGradientsAsync(
        Tensor<T> input,
        Tensor<T>? baseline = null,
        int numSteps = 50)
    {
        return InterpretableModelHelper.GetIntegratedGradientsAsync(this, _enabledMethods, input, baseline, numSteps);
    }

    /// <summary>
    /// Gets DeepLIFT attributions for a prediction.
    /// </summary>
    /// <param name="input">The input tensor to explain.</param>
    /// <param name="baseline">The baseline input (defaults to zeros if null).</param>
    /// <param name="useRevealCancel">Use RevealCancel rule instead of Rescale.</param>
    /// <returns>DeepLIFT explanation with feature attributions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> DeepLIFT is primarily designed for neural networks.
    /// For linear models, the Rescale rule gives results similar to coefficient-based attribution.
    /// </para>
    /// </remarks>
    public virtual Task<DeepLIFTExplanation<T>> GetDeepLIFTAsync(
        Tensor<T> input,
        Tensor<T>? baseline = null,
        bool useRevealCancel = false)
    {
        var rule = useRevealCancel ? DeepLIFTRule.RevealCancel : DeepLIFTRule.Rescale;
        return InterpretableModelHelper.GetDeepLIFTAsync(this, _enabledMethods, input, baseline, rule);
    }

    /// <summary>
    /// Gets GradCAM visual explanation for a prediction.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="targetClass">Target class to explain (-1 for predicted class).</param>
    /// <returns>GradCAM explanation with heatmap.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> GradCAM is designed for CNNs and image data.
    /// For VectorModel, this method provides a basic implementation but is not
    /// the recommended explanation method. Use SHAP or LIME instead.
    /// </para>
    /// </remarks>
    public virtual Task<GradCAMExplanation<T>> GetGradCAMAsync(
        Tensor<T> input,
        int targetClass = -1)
    {
        int[] inputShape = input._shape;
        int[] featureMapShape = new[] { inputShape[0], 1, 1, 1 };
        return InterpretableModelHelper.GetGradCAMAsync(
            this, _enabledMethods, input, inputShape, featureMapShape, targetClass);
    }

#pragma warning restore CS0618

    #endregion

    /// <summary>
    /// Saves the model's current state (parameters and configuration) to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the model state to.</param>
    /// <remarks>
    /// <para>
    /// This method serializes all the information needed to recreate the model's current state,
    /// including the model's coefficients. It uses the existing Serialize method and writes
    /// the data to the provided stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a snapshot of your trained linear model.
    ///
    /// When you call SaveState:
    /// - All the learned coefficients (weights) are written to the stream
    /// - The model's configuration is preserved
    ///
    /// This is particularly useful for:
    /// - Checkpointing during long training sessions
    /// - Knowledge distillation (saving teacher/student models)
    /// - Resuming interrupted training
    /// - Creating model ensembles
    ///
    /// You can later use LoadState to restore the model to this exact state.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error writing to the stream.</exception>
    public override void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            var data = this.Serialize();
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to save model state to stream: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while saving model state: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the model's state (parameters and configuration) from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the model state from.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes model state that was previously saved with SaveState,
    /// restoring all coefficients and configuration to recreate the saved model.
    /// It uses the existing Deserialize method after reading data from the stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like loading a saved snapshot of your linear model.
    ///
    /// When you call LoadState:
    /// - All the coefficients are read from the stream
    /// - The model is configured to match the saved state
    /// - The model becomes identical to when SaveState was called
    ///
    /// After loading, the model can:
    /// - Make predictions using the restored coefficients
    /// - Continue training from where it left off
    /// - Be used as a teacher model in knowledge distillation
    ///
    /// This is essential for:
    /// - Resuming interrupted training sessions
    /// - Loading the best checkpoint after training
    /// - Deploying trained models to production
    /// - Knowledge distillation workflows
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error reading from the stream.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the stream contains invalid or incompatible data.</exception>
    public override void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            var data = ms.ToArray();

            if (data.Length == 0)
                throw new InvalidOperationException("Stream contains no data.");

            this.Deserialize(data);
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to read model state from stream: {ex.Message}", ex);
        }
        catch (InvalidOperationException)
        {
            // Re-throw InvalidOperationException from Deserialize
            throw;
        }
        catch (ArgumentException)
        {
            // Re-throw ArgumentException from Deserialize
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize model state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
        }
    }

}
