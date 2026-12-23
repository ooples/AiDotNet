// Writes released_scalers.json: each scaler as the referenced AiDotNet release saves it, with that release's output.
// Run: dotnet run -c Release -- <output file>
using System.Reflection;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

var settings = new JsonSerializerSettings
{
    TypeNameHandling = TypeNameHandling.Auto,
    SerializationBinder = new SafeSerializationBinder(),
    Converters = JsonConverterRegistry.GetAllConverters(),
};
double[][] rows = [[1.0, -2.0, 0.5], [4.0, 0.25, 0.75], [-3.0, 8.0, 0.125], [2.0, 5.0, 1.0], [6.0, -1.0, 0.375]];
Type[] types =
[
    typeof(SimpleImputer<double>), typeof(DecimalScaler<double>), typeof(GlobalContrastScaler<double>),
    typeof(LogMeanVarianceScaler<double>), typeof(LogScaler<double>), typeof(LpNormScaler<double>),
    typeof(MaxAbsScaler<double>), typeof(MinMaxScaler<double>), typeof(Normalizer<double>), typeof(RobustScaler<double>),
    typeof(StandardScaler<double>),
];

var cases = new JArray();
foreach (var type in types)
{
    string name = type.Name.Split('`')[0];
    var input = new Matrix<double>(rows.Length, rows[0].Length);
    for (int i = 0; i < input.Rows; i++)
    {
        // The logarithmic scalers take positive values.
        for (int j = 0; j < input.Columns; j++) input[i, j] = name.StartsWith("Log") ? Math.Abs(rows[i][j]) : rows[i][j];
    }

    var constructor = type.GetConstructors().First(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional));
    var scaler = (TransformerBase<double, Matrix<double>, Matrix<double>>)constructor.Invoke(
        BindingFlags.OptionalParamBinding | BindingFlags.InvokeMethod | BindingFlags.CreateInstance, null,
        constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
    scaler.Fit(input);
    cases.Add(new JObject
    {
        ["name"] = name,
        ["input"] = ToRows(input),
        ["output"] = ToRows(scaler.Transform(input)),
        ["saved"] = new JRaw(JsonConvert.SerializeObject(
            scaler, typeof(TransformerBase<double, Matrix<double>, Matrix<double>>), settings)),
    });
}

File.WriteAllText(args[0], new JObject { ["release"] = "0.236.1", ["cases"] = cases }.ToString(Formatting.None));

static JArray ToRows(Matrix<double> matrix) => new(Enumerable.Range(0, matrix.Rows)
    .Select(i => new JArray(Enumerable.Range(0, matrix.Columns).Select(j => (object)matrix[i, j]))));
