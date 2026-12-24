using System.Globalization;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ScikitLearnParity;

/// <summary>
/// Held-out scores of models built with default options on real datasets, compared with
/// scikit-learn 1.9.1 defaults trained on the identical rows (issues #2765 and #2758).
/// </summary>
/// <remarks>
/// <para>
/// ReferenceData/iris.csv is sklearn.datasets.load_iris() with a stored split column from
/// train_test_split(test_size=0.2, random_state=42, stratify=y): 120 train rows, 30 test rows, 3 classes.
/// ReferenceData/diabetes.csv is sklearn.datasets.load_diabetes() with a stored split column from
/// train_test_split(test_size=0.2, random_state=42): 353 train rows, 89 test rows.
/// </para>
/// <para>
/// The reference scores were produced by scikit-learn 1.9.1 with SVC(), GradientBoostingClassifier(random_state=0)
/// and GradientBoostingRegressor(random_state=0). A model passes when it scores no worse than the reference minus 0.05.
/// </para>
/// </remarks>
[Trait("Category", "Integration")]
public class ScikitLearnDefaultsParityTests
{
    private const double ScoreTolerance = 0.05;

    // scikit-learn 1.9.1 held-out references (see remarks).
    private const double SvcIrisAccuracy = 0.9667;
    private const double GradientBoostingClassifierIrisAccuracy = 0.9667;
    private const double GradientBoostingRegressorDiabetesR2 = 0.4505;

    // interpret 0.7.8: ExplainableBoostingRegressor(random_state=0).fit(train).predict(test), r2_score = 0.4998
    // (0.4975 to 0.5092 over random_state 0-4). Its defaults: outer_bags=14, validation_size=0.15,
    // early_stopping_rounds=100.
    private const double ExplainableBoostingRegressorDiabetesR2 = 0.4998;

    private readonly ITestOutputHelper _output;

    public ScikitLearnDefaultsParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact(Timeout = 120000)]
    public async Task SupportVectorClassifier_Defaults_MatchScikitLearnOnThreeClassIris()
    {
        await Task.Yield();
        var data = ReferenceDataset.Load("iris.csv");
        var model = new SupportVectorClassifier<double>();
        model.Train(data.TrainX, data.TrainY);

        var predictions = model.Predict(data.TestX);
        double accuracy = Accuracy(data.TestY, predictions);
        _output.WriteLine($"SupportVectorClassifier Iris accuracy {accuracy:F4} (scikit-learn SVC {SvcIrisAccuracy:F4})");

        Assert.Equal(3, CountDistinct(predictions));
        Assert.True(accuracy >= SvcIrisAccuracy - ScoreTolerance,
            $"Accuracy {accuracy:F4} is below the scikit-learn reference {SvcIrisAccuracy:F4} minus {ScoreTolerance}.");
    }

    [Fact(Timeout = 120000)]
    public async Task SupportVectorClassifier_ThreeClass_ProbabilitiesCoverEveryClass()
    {
        await Task.Yield();
        var data = ReferenceDataset.Load("iris.csv");
        var model = new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 1 });
        model.Train(data.TrainX, data.TrainY);

        var probabilities = model.PredictProbabilities(data.TestX);
        var decisions = model.DecisionFunction(data.TestX);

        Assert.Equal(3, probabilities.Columns);
        Assert.Equal(3, decisions.Columns);
        for (int i = 0; i < probabilities.Rows; i++)
        {
            double sum = 0;
            for (int c = 0; c < probabilities.Columns; c++)
            {
                Assert.InRange(probabilities[i, c], 0.0, 1.0);
                sum += probabilities[i, c];
            }

            Assert.Equal(1.0, sum, 6);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoostingClassifier_Defaults_MatchScikitLearnOnThreeClassIris()
    {
        await Task.Yield();
        var data = ReferenceDataset.Load("iris.csv");
        var model = new GradientBoostingClassifier<double>();
        model.Train(data.TrainX, data.TrainY);

        var predictions = model.Predict(data.TestX);
        double accuracy = Accuracy(data.TestY, predictions);
        _output.WriteLine($"GradientBoostingClassifier Iris accuracy {accuracy:F4} (scikit-learn {GradientBoostingClassifierIrisAccuracy:F4})");

        Assert.Equal(3, CountDistinct(predictions));
        Assert.True(accuracy >= GradientBoostingClassifierIrisAccuracy - ScoreTolerance,
            $"Accuracy {accuracy:F4} is below the scikit-learn reference {GradientBoostingClassifierIrisAccuracy:F4} minus {ScoreTolerance}.");

        var probabilities = model.PredictProbabilities(data.TestX);
        Assert.Equal(3, probabilities.Columns);
        for (int i = 0; i < probabilities.Rows; i++)
        {
            Assert.Equal(1.0, probabilities[i, 0] + probabilities[i, 1] + probabilities[i, 2], 6);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoostingRegression_Defaults_MatchScikitLearnOnDiabetes()
    {
        await Task.Yield();
        var data = ReferenceDataset.Load("diabetes.csv");
        var model = new GradientBoostingRegression<double>();
        model.Train(data.TrainX, data.TrainY);

        double r2 = RSquared(data.TestY, model.Predict(data.TestX));
        _output.WriteLine($"GradientBoostingRegression Diabetes R2 {r2:F4} (scikit-learn {GradientBoostingRegressorDiabetesR2:F4})");

        Assert.True(r2 >= GradientBoostingRegressorDiabetesR2 - ScoreTolerance,
            $"R2 {r2:F4} is below the scikit-learn reference {GradientBoostingRegressorDiabetesR2:F4} minus {ScoreTolerance}.");
    }

    /// <summary>
    /// Issue #2970: with no early stopping and a single boosting run by default, the shape functions kept fitting the
    /// training rows for all 5000 rounds (held-out R2 -0.07). Built with only a seed, the model must score as well as
    /// InterpretML's ExplainableBoostingRegressor with its defaults.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task ExplainableBoostingMachineRegression_Defaults_MatchInterpretOnDiabetes()
    {
        await Task.Yield();
        var data = ReferenceDataset.Load("diabetes.csv");
        var model = new ExplainableBoostingMachineRegression<double>(new AiDotNet.Models.Options.ExplainableBoostingMachineOptions { Seed = 1 });
        model.Train(data.TrainX, data.TrainY);

        double r2 = RSquared(data.TestY, model.Predict(data.TestX));
        _output.WriteLine($"ExplainableBoostingMachineRegression Diabetes R2 {r2:F4} (interpret {ExplainableBoostingRegressorDiabetesR2:F4})");

        Assert.True(r2 >= ExplainableBoostingRegressorDiabetesR2 - ScoreTolerance,
            $"R2 {r2:F4} is below the interpret reference {ExplainableBoostingRegressorDiabetesR2:F4} minus {ScoreTolerance}.");
    }

    private static double Accuracy(Vector<double> expected, Vector<double> predicted)
    {
        int correct = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            if (Math.Abs(expected[i] - predicted[i]) < 1e-9)
            {
                correct++;
            }
        }

        return (double)correct / expected.Length;
    }

    private static double RSquared(Vector<double> expected, Vector<double> predicted)
    {
        double mean = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            mean += expected[i];
        }

        mean /= expected.Length;
        double residual = 0;
        double total = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            residual += (expected[i] - predicted[i]) * (expected[i] - predicted[i]);
            total += (expected[i] - mean) * (expected[i] - mean);
        }

        return 1.0 - residual / total;
    }

    private static int CountDistinct(Vector<double> values)
    {
        var seen = new HashSet<double>();
        for (int i = 0; i < values.Length; i++)
        {
            seen.Add(values[i]);
        }

        return seen.Count;
    }

    /// <summary>
    /// A CSV whose last two columns are the target and a train/test split marker.
    /// </summary>
    internal sealed class ReferenceDataset
    {
        private ReferenceDataset(Matrix<double> trainX, Vector<double> trainY, Matrix<double> testX, Vector<double> testY)
        {
            TrainX = trainX;
            TrainY = trainY;
            TestX = testX;
            TestY = testY;
        }

        public Matrix<double> TrainX { get; }

        public Vector<double> TrainY { get; }

        public Matrix<double> TestX { get; }

        public Vector<double> TestY { get; }

        public static ReferenceDataset Load(string fileName)
        {
            var lines = File.ReadAllLines(ResolvePath(fileName));
            var train = new List<double[]>();
            var test = new List<double[]>();
            for (int i = 1; i < lines.Length; i++)
            {
                if (string.IsNullOrWhiteSpace(lines[i]))
                {
                    continue;
                }

                var cells = lines[i].Split(',');
                var values = new double[cells.Length - 1];
                for (int c = 0; c < values.Length; c++)
                {
                    values[c] = double.Parse(cells[c], NumberStyles.Float, CultureInfo.InvariantCulture);
                }

                (cells[cells.Length - 1].Trim() == "train" ? train : test).Add(values);
            }

            var (trainX, trainY) = ToMatrix(train);
            var (testX, testY) = ToMatrix(test);
            return new ReferenceDataset(trainX, trainY, testX, testY);
        }

        private static (Matrix<double> X, Vector<double> Y) ToMatrix(List<double[]> rows)
        {
            int features = rows.Count == 0 ? 0 : rows[0].Length - 1;
            var x = new Matrix<double>(rows.Count, features);
            var y = new Vector<double>(rows.Count);
            for (int r = 0; r < rows.Count; r++)
            {
                for (int c = 0; c < features; c++)
                {
                    x[r, c] = rows[r][c];
                }

                y[r] = rows[r][features];
            }

            return (x, y);
        }

        private static string ResolvePath(string fileName)
        {
            string baseDir = AppContext.BaseDirectory;
            string outputPath = Path.Combine(baseDir, "IntegrationTests", "ScikitLearnParity", "ReferenceData", fileName);
            if (File.Exists(outputPath))
            {
                return outputPath;
            }

            for (var dir = new DirectoryInfo(baseDir); dir is not null; dir = dir.Parent)
            {
                string sourcePath = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "IntegrationTests", "ScikitLearnParity", "ReferenceData", fileName);
                if (File.Exists(sourcePath))
                {
                    return sourcePath;
                }
            }

            throw new FileNotFoundException($"Unable to locate {fileName} from {baseDir}.");
        }
    }
}
