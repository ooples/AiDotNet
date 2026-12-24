using AiDotNet.Enums;
using AiDotNet.Onnx;

namespace AiDotNet.Regression;

// How each classical regressor writes its fitted prediction as ONNX operators (IOnnxExportableModel). Each
// ConvertToOnnx mirrors that model's Predict line for line; a change to one needs the same change in the other.

public abstract partial class RegressionBase<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public virtual int OnnxInputFeatureCount => Coefficients is null ? 0 : Coefficients.Length;

    /// <summary>
    /// Writes <c>x · coefficients + intercept</c>, the prediction of every model that predicts through this base
    /// class (linear, ridge, lasso, elastic net and the other linear fits).
    /// </summary>
    /// <param name="builder">The graph being built.</param>
    /// <param name="inputs">The <c>[batch, features]</c> input.</param>
    /// <returns>The <c>[batch, 1]</c> prediction.</returns>
    /// <exception cref="OnnxExportUnsupportedException">
    /// The model replaces <see cref="Predict"/> with its own computation and has not said how that maps to ONNX.
    /// </exception>
    public virtual OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        // A subclass with its own Predict (a link function, a basis expansion, a local fit) is not the affine map
        // below; exporting that map for it would give a file that loads and predicts something else.
        Func<Matrix<T>, Vector<T>> predict = Predict;
        var declaring = predict.Method.DeclaringType;
        if (declaring is null || !declaring.IsGenericType || declaring.GetGenericTypeDefinition() != typeof(RegressionBase<>))
        {
            throw new OnnxExportUnsupportedException(
                GetType().Name,
                "This model computes its prediction with its own Predict, which has no ONNX form yet. Models that predict " +
                "as coefficients · x + intercept export.");
        }

        float intercept = Options.UseIntercept ? (float)NumOps.ToDouble(Intercept) : 0f;
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.Affine(
            builder, inputs.Primary, OnnxClassicalModelWriter.ToFloats(Coefficients), intercept));
    }
}

public partial class DecisionTreeRegression<T> : IOnnxExportableModel
{
    /// <summary>The fitted tree's root, for the ensembles that export their member trees.</summary>
    internal DecisionTreeNode<T>? RootNode => Root;

    /// <inheritdoc/>
    public int OnnxInputFeatureCount => Root is null ? 0 : FeatureImportances.Length;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        var trees = new OnnxTreeEnsemble();
        trees.Add(Root, 1.0);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.TreeEnsemble(builder, inputs.Primary, OnnxInputFeatureCount, trees, 0.0));
    }
}

public partial class RandomForestRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount => _trees.Count == 0 ? 0 : FeatureImportances.Length;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        // The forest predicts the mean of its trees: each leaf carries its share of that mean.
        var trees = new OnnxTreeEnsemble();
        foreach (var tree in _trees) trees.Add(tree.RootNode, 1.0 / _trees.Count);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.TreeEnsemble(builder, inputs.Primary, OnnxInputFeatureCount, trees, 0.0));
    }
}

public partial class ExtremelyRandomizedTreesRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount => _trees.Count == 0 ? 0 : FeatureImportances.Length;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        var trees = new OnnxTreeEnsemble();
        foreach (var tree in _trees) trees.Add(tree.RootNode, 1.0 / _trees.Count);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.TreeEnsemble(builder, inputs.Primary, OnnxInputFeatureCount, trees, 0.0));
    }
}

public partial class GradientBoostingRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount => _trees.Count == 0 ? 0 : FeatureImportances.Length;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        // initial prediction + learning rate × Σ tree(x)
        var trees = new OnnxTreeEnsemble();
        foreach (var tree in _trees) trees.Add(tree.RootNode, _options.LearningRate);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.TreeEnsemble(
            builder, inputs.Primary, OnnxInputFeatureCount, trees, NumOps.ToDouble(_initialPrediction)));
    }
}

public partial class SupportVectorRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount => SupportVectors.Columns;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        float bias = (float)NumOps.ToDouble(B);
        int count = SupportVectors.Rows;
        if (count == 0)
        {
            // Without support vectors the prediction is constant; a precomputed kernel is weighted column by column.
            var weights = new float[SupportVectors.Columns];
            float[] alphas = OnnxClassicalModelWriter.ToFloats(Alphas);
            for (int s = 0; s < _supportRows.Length; s++) weights[_supportRows[s]] = alphas[s];
            return new OnnxLayerOutputs(OnnxClassicalModelWriter.Affine(builder, inputs.Primary, weights, bias));
        }

        // K(x, support vectors) · alphas + b, with the gamma the fit resolved.
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.KernelExpansion(
            builder, inputs.Primary, OnnxClassicalModelWriter.ToFloats(SupportVectors), count, SupportVectors.Columns,
            OnnxClassicalModelWriter.ToFloats(Alphas), bias, (KernelType)_fitKernel,
            (float)_fitGamma, (float)_fitCoef0, _fitDegree, GetType().Name));
    }
}

public partial class NeuralNetworkRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount =>
        _useOLS && _olsCoefficients is not null ? _olsCoefficients.Length : _weights.Count == 0 ? 0 : _weights[0].Columns;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (_useOLS && _olsCoefficients is not null)
        {
            return new OnnxLayerOutputs(OnnxClassicalModelWriter.Affine(
                builder, inputs.Primary, OnnxClassicalModelWriter.ToFloats(_olsCoefficients), (float)NumOps.ToDouble(_olsIntercept)));
        }

        string current = inputs.Primary;
        for (int i = 0; i < _weights.Count; i++)
        {
            bool last = i == _weights.Count - 1;
            current = OnnxClassicalModelWriter.Dense(
                builder, current, OnnxClassicalModelWriter.ToFloats(_weights[i]), OnnxClassicalModelWriter.ToFloats(_biases[i]),
                _weights[i].Rows, _weights[i].Columns);
            current = OnnxClassicalModelWriter.Activation(
                builder, current,
                last ? _options.OutputActivationFunction : _options.HiddenActivationFunction,
                last ? _options.OutputVectorActivation : _options.HiddenVectorActivation,
                GetType().Name);
        }

        // The first output, mapped back from the standardized target the network is trained on.
        current = OnnxClassicalModelWriter.LeadingColumns(builder, current, 1);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.ScaleAndShift(
            builder, current, (float)NumOps.ToDouble(_targetScale), (float)NumOps.ToDouble(_targetMean)));
    }
}

public partial class MultilayerPerceptronRegression<T> : IOnnxExportableModel
{
    /// <inheritdoc/>
    public int OnnxInputFeatureCount =>
        _useOLS && _olsCoefficients is not null ? _olsCoefficients.Length : _weights.Count == 0 ? 0 : _weights[0].Columns;

    /// <inheritdoc/>
    public OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (_useOLS && _olsCoefficients is not null)
        {
            return new OnnxLayerOutputs(OnnxClassicalModelWriter.Affine(
                builder, inputs.Primary, OnnxClassicalModelWriter.ToFloats(_olsCoefficients), (float)NumOps.ToDouble(_olsIntercept)));
        }

        string current = inputs.Primary;
        int features = _weights[0].Columns;

        // (x - mean) / scale, when the fit standardized this many features.
        if (_featureMean.Length == features && _featureScale.Length == features)
        {
            var mean = builder.AddFloatInitializer("feature_mean", OnnxClassicalModelWriter.ToFloats(_featureMean), new[] { 1, features });
            var centred = builder.NextTensorName("centred");
            builder.AddOp("Sub", new[] { current, mean }, new[] { centred });
            var scale = builder.AddFloatInitializer("feature_scale", OnnxClassicalModelWriter.ToFloats(_featureScale), new[] { 1, features });
            current = builder.NextTensorName("standardized");
            builder.AddOp("Div", new[] { centred, scale }, new[] { current });
        }

        for (int i = 0; i < _weights.Count; i++)
        {
            bool last = i == _weights.Count - 1;
            current = OnnxClassicalModelWriter.Dense(
                builder, current, OnnxClassicalModelWriter.ToFloats(_weights[i]), OnnxClassicalModelWriter.ToFloats(_biases[i]),
                _weights[i].Rows, _weights[i].Columns);
            current = OnnxClassicalModelWriter.Activation(
                builder, current,
                last ? _options.OutputActivation : _options.HiddenActivation,
                last ? _options.OutputVectorActivation : _options.HiddenVectorActivation,
                GetType().Name);
        }

        current = OnnxClassicalModelWriter.LeadingColumns(builder, current, 1);
        return new OnnxLayerOutputs(OnnxClassicalModelWriter.ScaleAndShift(
            builder, current, (float)NumOps.ToDouble(_targetScale), (float)NumOps.ToDouble(_targetMean)));
    }
}
