using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;

internal enum TabularFamily
{
    FTTransformer,
    AutoInt,
    Gandalf,
    TabTransformer,
    Saint,
    TabNet,
    Node,
}

/// <summary>
/// The "ft-transformer", "autoint", "gandalf", "tab-transformer", "saint", "tabnet" and "node" rows: the shipped tabular networks at their papers' settings on a table
/// shaped like the Adult data set, six numeric columns and then eight categorical ones, two classes. pytorch/tabular.py
/// holds the twins, which test_tabular_twins.py checks against the reference values the networks' own tests use.
/// </summary>
/// <remarks>
/// As in every row, both sides train with AdamW (lr 1e-3, decay 0.01 on all weights) and clip the gradient norm at 1, so
/// the networks' own optimizer settings don't apply. Both sides return probabilities from inference.
/// </remarks>
internal sealed class AiDotNetTabularModel(int seed, TabularFamily family) : AiDotNetBenchmarkModel(seed)
{
    private const int Numeric = 6;
    private const int Classes = 2;
    private static readonly int[] Categories = [9, 16, 7, 15, 6, 5, 2, 42];

    protected override int[] InputShapePerSample => [Numeric + Categories.Length];
    protected override int OutputClasses => Classes;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => [];
    public override bool HasStep1Twin => false;

    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        var architecture = new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: Numeric + Categories.Length, outputSize: Classes);
        // Without column indexes, the last columns of the table are the categorical ones.
        return family switch
        {
            TabularFamily.FTTransformer => new FTTransformerNetwork<float>(architecture,
                new FTTransformerOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.AutoInt => new AutoIntNetwork<float>(architecture,
                new AutoIntOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.Gandalf => new GANDALFNetwork<float>(architecture,
                new GANDALFOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.TabTransformer => new TabTransformerNetwork<float>(architecture,
                new TabTransformerOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.Saint => new SAINTNetwork<float>(architecture,
                new SAINTOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.TabNet => new TabNetNetwork<float>(architecture,
                new TabNetOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0 }),
            TabularFamily.Node => new NODENetwork<float>(architecture,
                new NODEOptions<float> { CategoricalCardinalities = Categories, MaxGradNorm = 1.0, CheckpointInterval = 0 }),
            _ => throw new ArgumentOutOfRangeException(nameof(family), family, null),
        };
    }

    /// <summary>
    /// Standard-normal numbers and uniform categories; the class is the sign of the first two columns' sum (tabular.py's
    /// make_batch).
    /// </summary>
    public override void LoadSyntheticBatch(int batchSize)
    {
        int columns = Numeric + Categories.Length;
        var table = new float[batchSize * columns];
        var labels = new float[batchSize * Classes];
        for (var row = 0; row < batchSize; row++)
        {
            var values = table.AsSpan(row * columns, columns);
            for (var c = 0; c < Numeric; c++)
            {
                double u1 = 1.0 - Random.NextDouble(), u2 = Random.NextDouble();
                values[c] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
            }
            for (var c = 0; c < Categories.Length; c++) values[Numeric + c] = Random.Next(Categories[c]);
            labels[row * Classes + (values[0] + values[1] > 0 ? 1 : 0)] = 1f;
        }
        Input = new Tensor<float>(table, [batchSize, columns]);
        Label = new Tensor<float>(labels, [batchSize, Classes]);
    }
}
