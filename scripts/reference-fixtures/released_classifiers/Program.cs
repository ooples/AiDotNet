// Saves classifiers and a survival forest with a released AiDotNet package, as that release writes them, with their
// answers before saving and after training the same model again on other rows. OlderClassifierFilesTests reads the result.
// In this folder: dotnet run -c Release -p:ReleasedVersion=<version> -- <output.json>
using System.IO.Compression;
using System.Text.Json;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Online;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;

const int Rows = 60;
var saved = new SortedDictionary<string, object>(StringComparer.Ordinal);

// Deterministic rows; shift 1 gives the rows of the second training.
Matrix<double> Inputs(int shift)
{
    var x = new Matrix<double>(Rows, 5);
    for (int i = 0; i < Rows; i++)
    {
        int r = i + shift * 31;
        x[i, 0] = r % 13 * 0.5;
        x[i, 1] = r * 7 % 17;
        x[i, 2] = r * 5 % 11 * 0.1;
        x[i, 3] = r * 3 % 7;
        x[i, 4] = (r * r) % 19 * 0.25;
    }

    return x;
}

Vector<double> Labels(Matrix<double> x, int classes)
{
    var y = new Vector<double>(Rows);
    for (int i = 0; i < Rows; i++)
    {
        double score = x[i, 0] + 0.3 * x[i, 1] - x[i, 3] * 0.4 + i % 3;
        y[i] = classes == 2 ? (score > 5.5 ? 1 : 0) : score > 7 ? 2 : score > 4.5 ? 1 : 0;
    }

    return y;
}

string Pack(byte[] bytes)
{
    using var packed = new MemoryStream();
    using (var zip = new GZipStream(packed, CompressionLevel.SmallestSize, leaveOpen: true)) zip.Write(bytes);
    return Convert.ToBase64String(packed.ToArray());
}

object Answers(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x) => new
{
    predicted = model.Predict(x).ToArray().Select(v => v.ToString("R")).ToArray(),
    probabilities = model is IProbabilisticClassifier<double> p ? p.PredictProbabilities(x).ToRowVector().ToArray() : null,
};

void Add(string name, int classes, IFullModel<double, Matrix<double>, Vector<double>> model)
{
    try
    {
        var x = Inputs(0);
        model.Train(x, Labels(x, classes));
        var before = Answers(model, x);
        string file = Pack(model.Serialize());
        var other = Inputs(1);
        model.Train(other, Labels(other, classes));
        saved[name] = new { file, classes, before, again = Answers(model, x) };
        Console.WriteLine($"{name} {file.Length}");
    }
    catch (Exception error)
    {
        Console.WriteLine($"{name} FAILED: {error.GetType().Name}: {error.Message}");
    }
}

Add("GaussianNaiveBayes", 3, new GaussianNaiveBayes<double>());
Add("ComplementNaiveBayes", 3, new ComplementNaiveBayes<double>());
Add("LinearDiscriminantAnalysis", 3, new LinearDiscriminantAnalysis<double>());
Add("QuadraticDiscriminantAnalysis", 3, new QuadraticDiscriminantAnalysis<double>());
Add("LabelPropagation", 3, new LabelPropagation<double>());
Add("LabelSpreading", 3, new LabelSpreading<double>());
Add("NGBoostClassifier", 3, new NGBoostClassifier<double>(new NGBoostClassifierOptions<double> { NumberOfIterations = 5, Seed = 1 }));
Add("HoeffdingTreeClassifier", 3, new HoeffdingTreeClassifier<double>());
Add("BalancedRandomForestClassifier", 3, new BalancedRandomForestClassifier<double>(nEstimators: 5, seed: 1));
foreach (int classes in new[] { 2, 3 })
{
    LinearClassifierOptions<double> Linear() => new() { Seed = 1, MaxIterations = 40 };
    Add($"SGDClassifier/{classes}", classes, new SGDClassifier<double>(Linear()));
    Add($"PerceptronClassifier/{classes}", classes, new PerceptronClassifier<double>(Linear()));
    Add($"PassiveAggressiveClassifier/{classes}", classes, new PassiveAggressiveClassifier<double>(new PassiveAggressiveOptions<double> { Seed = 1, MaxIterations = 40 }));
}

try
{
    (Vector<double> Times, Vector<int> Events) Outcomes(Matrix<double> x)
    {
        var times = new Vector<double>(Rows);
        var events = new Vector<int>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            times[i] = 1 + x[i, 0] * 2 + x[i, 1] + i % 5;
            events[i] = i % 4 == 0 ? 0 : 1;
        }

        return (times, events);
    }

    var x = Inputs(0);
    var asked = new Vector<double>(new[] { 3.0, 8, 12, 20 });
    object Curves(RandomSurvivalForest<double> f) => new
    {
        survival = f.PredictSurvivalProbability(x, asked).ToRowVector().ToArray(),
        hazard = f.PredictHazardRatio(x).ToArray(),
        baseline = f.GetBaselineSurvival(asked).ToArray(),
    };

    var forest = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 5, Seed = 1 });
    var (times, events) = Outcomes(x);
    forest.FitSurvival(x, times, events);
    var before = Curves(forest);
    string file = Pack(forest.Serialize());
    var other = Inputs(1);
    (times, events) = Outcomes(other);
    forest.FitSurvival(other, times, events);
    saved["RandomSurvivalForest"] = new { file, before, again = Curves(forest) };
    Console.WriteLine($"RandomSurvivalForest {file.Length}");
}
catch (Exception error)
{
    Console.WriteLine($"RandomSurvivalForest FAILED: {error.GetType().Name}: {error.Message}");
}

File.WriteAllText(args[0], JsonSerializer.Serialize(saved) + "\n");
