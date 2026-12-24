// Writes released_supervised.json: regression and ordinal models as the referenced AiDotNet release saves them, with
// that release's predictions. Run: dotnet run -c Release -- <output file>
using AiDotNet.Classification.Ordinal;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

const int rows = 40;

// The features lie far from zero, so a model that is read with the wrong centre or basis predicts something else.
static double Feature(int i, int j) => 4 + 3 * j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
static double Count(int i) => Math.Round(6 + 3 * Math.Sin(0.37 * i) + 0.05 * i + i % 3);
static double Share(int i) => 0.1 + 0.8 * (0.5 + 0.45 * Math.Sin(0.37 * i));
static double Label(int i) => new double[] { 2, 5, 9 }[i * 3 / rows];

JObject Saved<T>(IFullModel<T, Matrix<T>, Vector<T>> model, Func<int, double> target, int features = 2,
    Func<Matrix<T>, Vector<T>>? predict = null)
{
    var x = new Matrix<T>(rows, features);
    var y = new Vector<T>(rows);
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < features; j++) x[i, j] = (T)Convert.ChangeType(Feature(i, j), typeof(T));
        y[i] = (T)Convert.ChangeType(target(i), typeof(T));
    }

    model.Train(x, y);
    return new JObject
    {
        ["features"] = features,
        ["predictions"] = new JArray((predict ?? model.Predict)(x).ToArray().Select(v => Convert.ToDouble(v))),
        ["file"] = Convert.ToBase64String(model.Serialize()),
    };
}

// That release's Predict(x) gave the rows made-up groups by their position. A loaded file predicts the population part.
var mixed = new MixedEffectsModel<double>();
var output = new JObject
{
    ["release"] = "0.236.1",
    ["models"] = new JObject
    {
        ["GammaRegression"] = Saved(new GammaRegression<double>(), i => Count(i) + 1),
        ["InverseGaussianRegression"] = Saved(new InverseGaussianRegression<double>(), i => Count(i) + 1),
        ["PoissonRegression"] = Saved(new PoissonRegression<double>(), Count),
        ["TweedieRegression"] = Saved(new TweedieRegression<double>(), Count),
        ["NegativeBinomialRegression"] = Saved(new NegativeBinomialRegression<double>(), Count),
        ["GeneralizedAdditiveModel"] = Saved(new GeneralizedAdditiveModel<double>(), Count),
        ["BayesianRegression"] = Saved(new BayesianRegression<double>(), Count),
        ["IsotonicRegression"] = Saved(new IsotonicRegression<double>(), Count, features: 1),
        ["BetaRegression"] = Saved(new BetaRegression<double>(), Share),
        ["RidgeRegression"] = Saved(new RidgeRegression<double>(), Count),
        ["LassoRegression"] = Saved(new LassoRegression<double>(), Count),
        ["ElasticNetRegression"] = Saved(new ElasticNetRegression<double>(), Count),
        ["PolynomialRegression"] = Saved(new PolynomialRegression<double>(), Count),
        ["RobustRegression"] = Saved(new RobustRegression<double>(), Count),
        ["MixedEffectsModel"] = Saved(mixed, Count, predict: x => mixed.Predict(x, null)),
        ["LocallyWeightedRegression"] = Saved(new LocallyWeightedRegression<double>(), Count),
        ["GeneticAlgorithmRegression"] = Saved(new GeneticAlgorithmRegression<double>(), Count),
        ["SymbolicRegression"] = Saved(new SymbolicRegression<double>(), Count),
        ["OrdinalLogisticRegression"] = Saved(new OrdinalLogisticRegression<double>(seed: 7), Label),
    },
    ["single"] = new JObject { ["OrdinalLogisticRegression"] = Saved(new OrdinalLogisticRegression<float>(seed: 7), Label) },
};
File.WriteAllText(args[0], output.ToString(Formatting.Indented) + "\n");
