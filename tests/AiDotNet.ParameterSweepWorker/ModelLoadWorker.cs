using System.Text.Json;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ParameterSweepWorker;

/// <summary>Loads a saved model in a process that has never seen it, and prints its answers.</summary>
internal static class ModelLoadWorker
{
    /// <param name="args">The file, "builder" or "result", "matrix" or "tensor", and the input rows as JSON.</param>
    internal static int Run(string[] args)
    {
        var rows = JsonSerializer.Deserialize<double[][]>(args[3]) ?? throw new ArgumentException("No input rows.");
        bool throughBuilder = args[1] == "builder";
        double[] answers;
        if (args[2] == "tensor")
        {
            var input = new Tensor<double>(new[] { rows.Length, rows[0].Length });
            for (int i = 0; i < rows.Length; i++)
                for (int j = 0; j < rows[i].Length; j++) input[i, j] = rows[i][j];
            answers = Load<Tensor<double>, Tensor<double>>(args[0], throughBuilder).Predict(input).ToArray();
        }
        else
        {
            var input = new Matrix<double>(rows.Length, rows[0].Length);
            for (int i = 0; i < rows.Length; i++)
                for (int j = 0; j < rows[i].Length; j++) input[i, j] = rows[i][j];
            answers = Load<Matrix<double>, Vector<double>>(args[0], throughBuilder).Predict(input).ToArray();
        }

        Console.WriteLine(JsonSerializer.Serialize(answers));
        return 0;
    }

    private static AiModelResult<double, TInput, TOutput> Load<TInput, TOutput>(string path, bool throughBuilder)
    {
        if (throughBuilder) return new AiModelBuilder<double, TInput, TOutput>().LoadModel(path);
        var result = new AiModelResult<double, TInput, TOutput>();
        result.LoadFromFile(path);
        return result;
    }
}
